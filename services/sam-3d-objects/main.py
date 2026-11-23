#!/usr/bin/env python3
"""
SAM 3D Objects FastAPI Server - Single Image to 3D Reconstruction Service

A FastAPI-based server that wraps Meta's SAM 3D Objects model for single-image
3D object reconstruction, producing Gaussian splat PLY and textured GLB files.
"""

import argparse
import base64
import functools
import io
import logging
import os
import sys
import time
from typing import Any

# Reduce CUDA allocator fragmentation: return freed blocks to the pool so
# stage-to-stage transitions don't strand GBs in unusable gaps. Must be set
# before the first CUDA allocation.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from fastapi import HTTPException
from PIL import Image as PILImage
from pydantic import BaseModel, ConfigDict, Field, field_validator

os.environ["LIDRA_SKIP_INIT"] = "true"

from omegaconf import OmegaConf
from hydra.utils import instantiate

import sam3d_objects  # noqa: F401 — registers modules needed by hydra instantiate
from glb_postprocessing import build_textured_glb
from sam3d_objects.pipeline.inference_pipeline_pointmap import InferencePipelinePointMap

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import (
    BaseFastAPIServer,
    DEFAULT_IDLE_CHECK_INTERVAL,
    DEFAULT_IDLE_TIMEOUT,
    ModelEngine,
    select_free_gpu,
)

logger = logging.getLogger(__name__)


# ===========================================================================
# ModelEngine
# ===========================================================================
DEFAULT_CONFIG_PATH = "checkpoints/pipeline.yaml"


def _patch_render_multiview_gsplat() -> None:
    from sam3d_objects.model.backbone.tdfy_dit.utils import (
        postprocessing_utils,
        render_utils,
    )

    patched_render_multiview = getattr(
        render_utils, "_model_haven_gsplat_render_multiview", None
    )
    if patched_render_multiview is None:
        render_utils._model_haven_original_render_multiview = (
            render_utils.render_multiview
        )

        def patched_render_multiview(sample, resolution=512, nviews=30):
            r = 2
            fov = 40
            cams = [
                render_utils.sphere_hammersley_sequence(i, nviews)
                for i in range(nviews)
            ]
            yaws = [cam[0] for cam in cams]
            pitchs = [cam[1] for cam in cams]
            extrinsics, intrinsics = (
                render_utils.yaw_pitch_r_fov_to_extrinsics_intrinsics(
                    yaws, pitchs, r, fov
                )
            )
            res = render_utils.render_frames(
                sample,
                extrinsics,
                intrinsics,
                {
                    "resolution": resolution,
                    "bg_color": (0, 0, 0),
                    "backend": "gsplat",
                },
            )
            return res["color"], extrinsics, intrinsics

        render_utils._model_haven_gsplat_render_multiview = patched_render_multiview
        render_utils.render_multiview = patched_render_multiview
        logger.info("Patched SAM 3D Objects render_multiview to use gsplat backend")

    postprocessing_utils.render_multiview = patched_render_multiview


def _patch_pipeline_component_loading() -> None:
    """Cast and park each pipeline component on CPU during construction.

    Instantiating the hydra pipeline would otherwise keep every fp32 model on
    GPU simultaneously (~13GB). Patching ``instantiate_and_load_from_pretrained``
    makes each component touch GPU only briefly: load -> park on CPU -> cast
    fp16 when the component only ever runs under autocast. Peak GPU usage during
    loading becomes the largest single fp32 component (~4GB) instead of all of
    them at once.
    """
    from sam3d_objects.pipeline.inference_pipeline import InferencePipeline

    if getattr(
        InferencePipeline.instantiate_and_load_from_pretrained,
        "_model_haven_vram_lean",
        False,
    ):
        return

    # Components that ONLY ever run under torch.autocast(dtype=float16). Casting
    # their weights to fp16 changes nothing numerically (autocast already fed fp16
    # weight copies to every matmul) while halving their resident footprint.
    # Everything else — slat_decoder_gs / slat_decoder_mesh — runs OUTSIDE autocast
    # and feeds the nvdiffrast/gsplat texture-baking path, so it stays fp32.
    _VRAM_LEAN_FP16_TARGET_SUFFIXES = (
        "generator.shortcut.model.ShortCut",  # ss_generator backbone
        "generator.flow_matching.model.FlowMatching",  # slat_generator backbone
        "embedder_fuser.EmbedderFuser",  # both condition embedders
        "sparse_structure_vae.SparseStructureDecoderTdfyWrapper",  # ss_decoder
    )

    original_loader = InferencePipeline.instantiate_and_load_from_pretrained

    @functools.wraps(original_loader)
    def parked_load(self, config, ckpt_path, *args, **kwargs):
        model = original_loader(self, config, ckpt_path, *args, **kwargs)
        target = str(config.get("_target_", ""))
        model.to("cpu")
        if target.endswith(_VRAM_LEAN_FP16_TARGET_SUFFIXES):
            model.to(torch.float16)
        torch.cuda.empty_cache()
        return model

    parked_load._model_haven_vram_lean = True
    InferencePipeline.instantiate_and_load_from_pretrained = parked_load
    logger.info("Patched SAM3D component loading for VRAM-lean CPU parking")


def _configure_vram_lean_pipeline(
    pipeline: InferencePipelinePointMap, gpu_id: int
) -> None:
    """Keep only the active stage's models on GPU; park everything else on CPU.

    Loading already parked components and cast the autocast-only ones to fp16
    (see _patch_pipeline_component_loading). This step handles the depth model,
    verifies the parked state, and installs the stage wrappers that restore a
    component to GPU just before its pipeline stage and park it back after.
    Steady-state GPU usage between stages drops to ~zero.
    """
    device = torch.device("cuda", gpu_id)

    # -- 1) Park + fp16 the depth model (created before the patched loader ran).
    if pipeline.depth_model is not None:
        pipeline.depth_model.model.to("cpu")
        pipeline.depth_model.model.to(torch.float16)

    # -- 2) Safety sweep: make sure every component is parked on CPU.
    def _park_all() -> None:
        for module in pipeline.models.values():
            if module is not None:
                module.to("cpu")
        for embedder in pipeline.condition_embedders.values():
            if embedder is not None:
                embedder.to("cpu")
        if pipeline.depth_model is not None:
            pipeline.depth_model.model.to("cpu")
        torch.cuda.empty_cache()

    _park_all()

    # -- 3) Wrap each stage: restore its components -> run -> park -> empty_cache.
    def _resolve(container: str, key):
        if container == "depth":
            return (
                pipeline.depth_model.model if pipeline.depth_model is not None else None
            )
        holder = getattr(pipeline, container)
        # nn.ModuleDict has no .get(); use containment + indexing.
        return holder[key] if key in holder else None

    stage_plan = {
        "compute_pointmap": [("depth", None)],  # MoGe
        "sample_sparse_structure": [
            ("models", "ss_generator"),
            ("models", "ss_decoder"),
            ("condition_embedders", "ss_condition_embedder"),
        ],
        "sample_slat": [
            ("models", "slat_generator"),
            ("condition_embedders", "slat_condition_embedder"),
        ],
        "decode_slat": [
            ("models", "slat_decoder_mesh"),
            ("models", "slat_decoder_gs"),
            # Unused today (decode_formats=["mesh","gaussian"]) but kept ready
            # so a future "gaussian_4" request works without device mismatch.
            ("models", "slat_decoder_gs_4"),
        ],
    }

    for method_name, refs in stage_plan.items():
        original = getattr(pipeline, method_name)

        @functools.wraps(original)
        def wrapped(*args, _orig=original, _refs=refs, _name=method_name, **kwargs):
            modules = [m for m in (_resolve(*ref) for ref in _refs) if m is not None]
            for module in modules:
                module.to(device)
            logger.info(
                f"[vram] {_name}: restored {len(modules)} module(s), "
                f"gpu={torch.cuda.memory_allocated(gpu_id) / 2**30:.2f}GB"
            )
            try:
                return _orig(*args, **kwargs)
            finally:
                for module in modules:
                    module.to("cpu")
                torch.cuda.empty_cache()
                logger.info(
                    f"[vram] {_name}: parked, "
                    f"gpu={torch.cuda.memory_allocated(gpu_id) / 2**30:.2f}GB"
                )

        setattr(pipeline, method_name, wrapped)
    logger.info(
        "VRAM-lean pipeline configured: fp16 autocast components + stage-wise CPU parking"
    )


class SAM3DObjectsEngine(ModelEngine):
    def __init__(self, config_path: str = DEFAULT_CONFIG_PATH):
        super().__init__("model")
        self._config_path = config_path
        self.pipeline: InferencePipelinePointMap | None = None

    def _load_impl(self) -> None:
        """Load the SAM3D pipeline in a VRAM-lean configuration.

        Components that only ever run under torch.autocast(float16) (the two
        generators, both condition embedders, ss_decoder, and the MoGe depth
        model) are permanently cast to fp16 — numerically identical to the
        previous autocast-from-fp32 behavior. The gs/mesh decoders stay fp32 to
        keep the gsplat observation patch and nvdiffrast texture optimizer on
        their fp32 path. Every component parks on CPU while idle and rides to
        GPU only while its pipeline stage runs (see
        _configure_vram_lean_pipeline).

        Raises:
            RuntimeError: If no usable CUDA device or model checkpoint exists.

        Note:
            This method selects and activates a process-local CUDA device.
        """
        self.gpu_id = select_free_gpu()
        torch.cuda.set_device(self.gpu_id)
        _patch_render_multiview_gsplat()
        _patch_pipeline_component_loading()

        abs_config = os.path.abspath(
            os.path.join(os.path.dirname(__file__), self._config_path)
        )
        config = OmegaConf.load(abs_config)
        config.compile_model = False
        config.rendering_engine = "nvdiffrast"
        config.workspace_dir = os.path.dirname(abs_config)

        self.pipeline = instantiate(config)
        _configure_vram_lean_pipeline(self.pipeline, self.gpu_id)

    def _unload_impl(self) -> None:
        if self.pipeline is not None:
            del self.pipeline
            self.pipeline = None

    def _run_inference_impl(
        self,
        image: PILImage.Image,
        mask: PILImage.Image,
        seed: int | None,
    ) -> dict[str, Any]:
        """Reconstruct one object and serialize its Gaussian and textured mesh.

        Args:
            image: Client-prepared RGB image. Cropping and margin selection are
                intentionally owned by the caller.
            mask: Grayscale object mask with the same width and height as
                ``image``.
            seed: Optional SAM3D sampling seed.

        Returns:
            Service result containing base64 PLY and GLB payloads plus pose,
            scale, timing, and file-size metadata. Inference failures are
            returned as an error result instead of being raised.

        Note:
            The method activates the engine's CUDA device and performs GPU
            inference and texture optimization synchronously.
        """
        torch.cuda.set_device(self.gpu_id)

        logger.info(
            f"Starting 3D reconstruction (image size={image.size}, seed={seed})"
        )
        start_time = time.time()

        try:
            output = self.pipeline.run(
                image,
                mask,
                seed,
                with_mesh_postprocess=False,
                with_texture_baking=False,
                with_layout_postprocess=True,
                use_vertex_color=True,
                decode_formats=["mesh", "gaussian"],
            )
            textured_glb = build_textured_glb(output)

            ply_buffer = io.BytesIO()
            output["gs"].save_ply(ply_buffer)
            ply_bytes = ply_buffer.getvalue()

            glb_buffer = io.BytesIO()
            textured_glb.export(glb_buffer, file_type="glb")
            glb_bytes = glb_buffer.getvalue()
            generation_time = time.time() - start_time

            rotation = output["rotation"].cpu().numpy().tolist()
            translation = output["translation"].cpu().numpy().tolist()
            scale = output["scale"].cpu().numpy().tolist()

            logger.info(
                f"3D reconstruction complete in {generation_time:.2f}s "
                f"(PLY: {len(ply_bytes)} bytes, GLB: {len(glb_bytes) if glb_bytes else 0} bytes)"
            )

            return {
                "status": "success",
                "ply_data": base64.b64encode(ply_bytes).decode("utf-8"),
                "glb_data": base64.b64encode(glb_bytes).decode("utf-8"),
                "metadata": {
                    "generation_time": round(generation_time, 2),
                    "rotation": rotation,
                    "translation": translation,
                    "scale": scale,
                    "ply_file_size": len(ply_bytes),
                    "glb_file_size": len(glb_bytes) if glb_bytes else 0,
                },
            }

        except Exception as e:
            logger.error(f"3D reconstruction failed: {e}")
            return {"status": "error", "error": str(e), "error_type": type(e).__name__}


# ===========================================================================
# FastAPI Server and Pydantic models
# ===========================================================================
class GenerateRequest(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    image: PILImage.Image = Field(
        ...,
        description="Base64-encoded RGB image prepared by the client",
    )
    mask: PILImage.Image = Field(
        ...,
        description="Base64-encoded mask image string and will be decoded to PILImage.Image",
    )
    seed: int | None = Field(default=42, description="Random seed")

    @field_validator("image", mode="before", json_schema_input_type=str)
    @classmethod
    def parse_image(cls, v: str) -> PILImage.Image:
        if not isinstance(v, str):
            raise ValueError("Image must be a base64-encoded string")
        if "," in v:
            v = v.split(",", 1)[1]
        try:
            raw = base64.b64decode(v, validate=True)
        except Exception as e:
            raise ValueError(f"Image must be valid base64-encoded data: {e}")
        try:
            return PILImage.open(io.BytesIO(raw)).convert("RGB")
        except Exception as e:
            raise ValueError(f"Image data is not a valid image format: {e}")

    @field_validator("mask", mode="before", json_schema_input_type=str)
    @classmethod
    def parse_mask(cls, v: str) -> PILImage.Image:
        if not isinstance(v, str):
            raise ValueError("Mask must be a base64-encoded string")
        if "," in v:
            v = v.split(",", 1)[1]
        try:
            raw = base64.b64decode(v, validate=True)
        except Exception as e:
            raise ValueError(f"Mask must be valid base64-encoded data: {e}")
        try:
            return PILImage.open(io.BytesIO(raw)).convert("L")
        except Exception as e:
            raise ValueError(f"Mask data is not a valid image format: {e}")


class GenerateResponse(BaseModel):
    status: str
    ply_data: str | None = None
    glb_data: str | None = None
    metadata: dict[str, Any] | None = None
    error: str | None = None
    error_type: str | None = None


class SAM3DObjectsServer(BaseFastAPIServer):
    def __init__(self, config_path: str = DEFAULT_CONFIG_PATH, **kwargs):
        self._engine = SAM3DObjectsEngine(config_path)
        super().__init__(engines=[self._engine], **kwargs)

    def _register_routes(self) -> None:
        @self._app.post("/generate", response_model=GenerateResponse)
        async def generate(request: GenerateRequest):
            image = request.image
            mask = request.mask

            if image.size != mask.size:
                raise HTTPException(
                    status_code=400,
                    detail=f"Image size {image.size} does not match mask size {mask.size}",
                )

            result = await self._engine.run_inference(
                image=image, mask=mask, seed=request.seed
            )
            if result["status"] == "error":
                raise HTTPException(
                    status_code=result.get("http_status", 500), detail=result
                )
            return result


DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8005


def main():
    parser = argparse.ArgumentParser(
        description="SAM 3D Objects FastAPI Server - Single Image 3D Reconstruction",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--host", type=str, default=DEFAULT_HOST, help="Host to bind to"
    )
    parser.add_argument(
        "--port", type=int, default=DEFAULT_PORT, help="Port to listen on"
    )
    parser.add_argument(
        "--config-path",
        type=str,
        default=DEFAULT_CONFIG_PATH,
        help="Path to pipeline config YAML",
    )
    parser.add_argument(
        "--idle-timeout",
        type=int,
        default=DEFAULT_IDLE_TIMEOUT,
        help="Seconds of inactivity before unloading model",
    )
    parser.add_argument(
        "--idle-check-interval",
        type=int,
        default=DEFAULT_IDLE_CHECK_INTERVAL,
        help="Seconds between idle checks",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging level",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(
                os.path.join(os.path.dirname(__file__), "sam3d_objects_server.log")
            ),
        ],
    )
    log = logging.getLogger(__name__)
    log.setLevel(getattr(logging, args.log_level))

    log.info("=" * 60)
    log.info("SAM 3D Objects Server Configuration")
    log.info("=" * 60)
    log.info(f"Host: {args.host}")
    log.info(f"Port: {args.port}")
    log.info(f"Config Path: {args.config_path}")
    log.info(f"Log Level: {args.log_level}")
    log.info(f"Idle Timeout: {args.idle_timeout}s")
    log.info(f"Idle Check Interval: {args.idle_check_interval}s")
    log.info("=" * 60)

    server = SAM3DObjectsServer(
        config_path=args.config_path,
        host=args.host,
        port=args.port,
        idle_timeout=args.idle_timeout,
        idle_check_interval=args.idle_check_interval,
    )

    try:
        server.start()
    except KeyboardInterrupt:
        log.info("Server interrupted by user")
    except Exception as e:
        log.error(f"Server error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
