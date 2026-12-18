"""Refine fixed-scale CAD root poses in an OpenCV camera frame."""

from __future__ import annotations

import argparse
import base64
import logging
import os
import sys
from io import BytesIO
from pathlib import Path
from typing import Any, Self

import numpy as np
import torch
import trimesh
from fastapi import HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from PIL import Image
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (
    DEFAULT_IDLE_CHECK_INTERVAL,
    DEFAULT_IDLE_TIMEOUT,
    BaseFastAPIServer,
    ModelEngine,
    select_free_gpu,
)
from serialization import NDArrayData

logger = logging.getLogger(__name__)
DEFAULT_PORT = 8011


class RefineRequest(BaseModel):
    """One RGB-D observation and fixed-scale CAD roots in camera coordinates."""

    model_config = ConfigDict(
        arbitrary_types_allowed=True, extra="forbid", allow_inf_nan=False
    )

    image: Image.Image = Field(description="Base64-encoded PNG or JPEG")
    depth: np.ndarray = Field(
        description="Float32 camera Z in metres (H, W), zero for missing pixels"
    )
    intrinsics: np.ndarray = Field(description="Pinhole camera matrix (3, 3)")
    glb_data: dict[str, bytes | None] = Field(description="Base64 metric GLB per UID")
    initial_poses: dict[str, np.ndarray] = Field(
        description="Asset-to-camera matrix (4, 4) per UID"
    )
    iterations: int = Field(default=2, ge=1, le=10)

    @field_validator("image", mode="before", json_schema_input_type=str)
    @classmethod
    def parse_image(cls, value: str) -> Image.Image:
        """Decode an RGB observation before field validation.

        Args:
            value: Base64 PNG or JPEG, optionally prefixed by a data URL.

        Returns:
            RGB image independent of the input stream.

        Raises:
            ValueError: If the payload is not a supported Base64 image.
        """
        if not isinstance(value, str):
            raise ValueError("Expected a Base64 image")  # noqa: TRY004 - Pydantic converts ValueError into HTTP 422.
        try:
            raw = base64.b64decode(value.split(",", 1)[-1], validate=True)
            with Image.open(BytesIO(raw), formats=["PNG", "JPEG"]) as image:
                return image.convert("RGB")
        except (ValueError, OSError, Image.DecompressionBombError) as error:
            raise ValueError("Invalid Base64 image") from error

    @field_validator("depth", mode="before", json_schema_input_type=NDArrayData)
    @classmethod
    def parse_depth(cls, value: dict[str, Any] | NDArrayData) -> np.ndarray:
        """Decode the metric depth map and check its valid pixels.

        Args:
            value: Encoded camera Z in metres, with zero for missing depth.

        Returns:
            Writable float32 array of shape (H, W).

        Raises:
            ValueError: If depth is malformed, negative, nonfinite or entirely missing.
        """
        payload = NDArrayData.model_validate(value)
        if payload.dtype != "float32" or len(payload.shape) != 2 or 0 in payload.shape:
            raise ValueError("Expected float32 depth (H, W)")
        depth = payload.to_array(copy=True)
        if not np.isfinite(depth).all() or depth.min() < 0 or depth.max() == 0:
            raise ValueError("Expected nonnegative finite depth with valid pixels")
        return depth

    @field_validator("intrinsics", mode="before", json_schema_input_type=NDArrayData)
    @classmethod
    def parse_intrinsics(cls, value: dict[str, Any] | NDArrayData) -> np.ndarray:
        """Decode a pinhole camera matrix for the refiner.

        Args:
            value: Encoded camera intrinsics in pixels.

        Returns:
            Float32 matrix of shape (3, 3).

        Raises:
            ValueError: If the matrix is malformed or incompatible with the camera model.
        """
        payload = NDArrayData.model_validate(value)
        if payload.shape != [3, 3] or payload.dtype not in ("float32", "float64"):
            raise ValueError("Expected floating-point intrinsics (3, 3)")
        intrinsics = payload.to_array().astype(np.float32)
        if (
            not np.isfinite(intrinsics).all()
            or intrinsics[0, 0] <= 0
            or intrinsics[1, 1] <= 0
            or not np.allclose(intrinsics[2], [0, 0, 1])
            or not np.allclose([intrinsics[0, 1], intrinsics[1, 0]], 0)
        ):
            raise ValueError("Expected pinhole intrinsics without skew")
        return intrinsics

    @field_validator("glb_data", mode="before", json_schema_input_type=dict[str, str])
    @classmethod
    def parse_glb_data(cls, value: dict[str, str]) -> dict[str, bytes | None]:
        """Decode GLB bytes while isolating malformed assets by UID.

        Args:
            value: Base64 GLB files indexed by UID.

        Returns:
            Raw files with None for individual Base64 decoding failures.

        Raises:
            ValueError: If the input is not a nonempty mapping of strings.
        """
        if not isinstance(value, dict) or not value:
            raise ValueError("Expected a nonempty GLB mapping")
        files = {}
        for uid, encoded in value.items():
            if not isinstance(encoded, str):
                raise ValueError(f"Expected a Base64 string for {uid}")  # noqa: TRY004 - Pydantic converts ValueError into HTTP 422.
            try:
                files[uid] = base64.b64decode(encoded, validate=True)
            except ValueError:
                files[uid] = None
        return files

    @field_validator(
        "initial_poses", mode="before", json_schema_input_type=dict[str, NDArrayData]
    )
    @classmethod
    def parse_initial_poses(
        cls, value: dict[str, dict[str, Any] | NDArrayData]
    ) -> dict[str, np.ndarray]:
        """Decode and validate rigid CAD root transforms.

        Args:
            value: Encoded asset-to-camera matrices indexed by UID.

        Returns:
            Rigid (4, 4) transforms in the original precision, with translations in metres.

        Raises:
            ValueError: If any input is malformed or contains a nonrigid transform.
        """
        if not isinstance(value, dict):
            raise ValueError("Expected poses indexed by UID")  # noqa: TRY004 - Pydantic converts ValueError into HTTP 422.
        poses = {}
        for uid, encoded in value.items():
            payload = NDArrayData.model_validate(encoded)
            if payload.shape != [4, 4] or payload.dtype not in ("float32", "float64"):
                raise ValueError(f"Expected a floating-point pose (4, 4) for {uid}")
            pose = payload.to_array()
            rotation = pose[:3, :3]
            if (
                not np.isfinite(pose).all()
                or not np.allclose(pose[3], [0, 0, 0, 1])
                or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4)
                or np.linalg.det(rotation) <= 0
            ):
                raise ValueError(f"Invalid rigid pose for {uid}")
            poses[uid] = pose
        return poses

    @model_validator(mode="after")
    def validate_scene(self) -> Self:
        """Check alignment across the decoded scene fields.

        Returns:
            This request ready for refinement.

        Raises:
            ValueError: If RGB and depth dimensions or object UID sets disagree.
        """
        if self.depth.shape != self.image.size[::-1]:
            raise ValueError("Expected depth matching the image")
        uids = self.glb_data.keys()
        if "" in uids or uids != self.initial_poses.keys():
            raise ValueError(
                "Expected identical nonempty UIDs in glb_data and initial_poses"
            )
        return self


class RefineResponse(BaseModel):
    """Return camera-frame poses for successful UIDs and report all failures."""

    status: str
    poses: dict[str, NDArrayData]
    failed_uids: list[str]


class FoundationPoseEngine(ModelEngine):
    """Reuse one pose refiner and CUDA rasterizer across serialized scenes."""

    def __init__(self) -> None:
        """Initialize an unloaded engine without importing FoundationPose."""
        super().__init__("model")
        self.refiner = None
        self.context = None

    def _load_impl(self) -> None:
        """Load only the refinement network and its CUDA rasterizer.

        Raises:
            ImportError: If the configured checkout or dependencies are missing.
            OSError: If the refinement configuration or checkpoint is missing.
            RuntimeError: If CUDA or network initialization fails.

        Note:
            Sets the worker's CUDA device and imports the upstream checkout.
        """
        root = (
            Path(
                os.environ.get(
                    "FOUNDATIONPOSE_ROOT",
                    Path(__file__).resolve().parents[2] / "deps" / "FoundationPose",
                )
            )
            .expanduser()
            .resolve()
        )
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))

        self.gpu_id = select_free_gpu()
        torch.cuda.set_device(self.gpu_id)
        import nvdiffrast.torch as dr
        from learning.training.predict_pose_refine import PoseRefinePredictor

        self.refiner = PoseRefinePredictor()
        self.context = dr.RasterizeCudaContext()

    def _unload_impl(self) -> None:
        """Release model and rasterizer references before shared cache cleanup.

        Note:
            The next inference request reloads both resources.
        """
        self.refiner = None
        self.context = None

    def _run_inference_impl(
        self,
        image: Image.Image,
        depth: np.ndarray,
        intrinsics: np.ndarray,
        glb_data: dict[str, bytes | None],
        initial_poses: dict[str, np.ndarray],
        iterations: int,
    ) -> dict[str, Any]:
        """Refine all supplied roots using one shared camera observation.

        Args:
            image: RGB observation aligned with the depth map.
            depth: Camera Z in metres, float32 (H, W), zero for missing pixels.
            intrinsics: OpenCV camera matrix of shape (3, 3).
            glb_data: Metric GLB bytes per UID, or None for invalid Base64.
            initial_poses: Uncentered asset-to-camera transforms (4, 4) in metres.
            iterations: Refinement steps per object.

        Returns:
            Serialized camera-frame poses and failed UIDs.

        Raises:
            RuntimeError: If model initialization or inference fails.

        Note:
            Restores the CPU tensor default after each upstream prediction.
        """
        from Utils import depth2xyzmap

        if self.refiner is None or self.context is None or self.gpu_id is None:
            raise RuntimeError("FoundationPose is not loaded")
        torch.cuda.set_device(self.gpu_id)
        rgb = np.array(image)
        xyz_map = depth2xyzmap(depth, intrinsics)
        refined = {}
        failed = []

        for uid, pose in initial_poses.items():
            raw = glb_data[uid]
            if raw is None:
                failed.append(uid)
                continue

            # Load one mesh at a time to keep textures and node transforms.
            try:
                mesh = trimesh.load_scene(BytesIO(raw), file_type="glb").to_geometry()
                if not isinstance(mesh, trimesh.Trimesh) or mesh.is_empty:
                    raise ValueError("No triangles")
                center = mesh.bounds.mean(axis=0)
                mesh.apply_translation(-center)
                diameter = float(np.linalg.norm(mesh.extents))
                if not 0 < diameter < np.inf:
                    raise ValueError("Invalid mesh extent")
                if mesh.visual.kind == "texture" and hasattr(
                    mesh.visual.material, "to_simple"
                ):
                    mesh.visual.material = mesh.visual.material.to_simple()
            except Exception as error:  # noqa: BLE001 - Isolate third-party GLB decoder errors per asset.
                logger.warning("Skipping invalid GLB %s: %s", uid, error)
                failed.append(uid)
                continue

            # Center the metric mesh without changing its camera-space vertices.
            seed = pose.astype(np.float32)
            seed[:3, 3] = pose[:3, 3] + seed[:3, :3] @ center
            try:
                poses, _ = self.refiner.predict(
                    rgb=rgb,
                    depth=depth,
                    K=intrinsics,
                    ob_in_cams=seed[None],
                    xyz_map=xyz_map,
                    mesh=mesh,
                    mesh_diameter=diameter,
                    glctx=self.context,
                    iteration=iterations,
                )
            finally:
                torch.set_default_tensor_type(torch.FloatTensor)

            # Restore the original CAD root using the refined rotation.
            fitted = poses[0].detach().cpu().numpy().astype(np.float64)
            fitted[:3, 3] -= fitted[:3, :3] @ center
            if not np.isfinite(fitted).all():
                failed.append(uid)
                continue
            refined[uid] = NDArrayData.from_array(fitted)

        return {"status": "success", "poses": refined, "failed_uids": failed}


class FoundationPoseServer(BaseFastAPIServer):
    """Expose one scene-level refinement route alongside health and unload."""

    def __init__(self, **kwargs: Any) -> None:
        """Register a single lazily loaded engine.

        Args:
            **kwargs: Host, port and idle policy of the shared FastAPI server.

        Note:
            Registers inference and lifecycle routes.
        """
        self._engine = FoundationPoseEngine()
        super().__init__(engines=[self._engine], **kwargs)

    def _register_routes(self) -> None:
        """Register the JSON refinement endpoint.

        Note:
            Registers POST /refine and compact validation errors on this server.
        """

        @self._app.exception_handler(RequestValidationError)
        async def validation_error(
            _request: Request, error: RequestValidationError
        ) -> JSONResponse:
            """Report validation failures without echoing the Base64 scene.

            Args:
                _request: Incoming HTTP request.
                error: Field or scene validation failures.

            Returns:
                HTTP 422 with the location, message and type of each error.
            """
            detail = [
                {key: item[key] for key in ("loc", "msg", "type")}
                for item in error.errors()
            ]
            return JSONResponse(status_code=422, content={"detail": detail})

        @self._app.post("/refine", response_model=RefineResponse)
        async def refine(request: RefineRequest) -> dict[str, Any]:
            """Refine a validated scene using the shared engine.

            Args:
                request: Scene image, depth, calibration and per-UID CAD inputs.

            Returns:
                Refined camera-frame poses and failed UIDs.

            Raises:
                HTTPException: For model loading or inference failures.

            Note:
                Queues a single scene on the shared GPU engine.
            """
            result = await self._engine.run_inference(
                image=request.image,
                depth=request.depth,
                intrinsics=request.intrinsics,
                glb_data=request.glb_data,
                initial_poses=request.initial_poses,
                iterations=request.iterations,
            )
            if result["status"] == "error":
                raise HTTPException(
                    status_code=result.get("http_status", 500), detail=result
                )
            return result


def main() -> None:
    """Start the service with Model Haven's idle and port conventions.

    Raises:
        OSError: If the socket cannot be bound.

    Note:
        Parses command-line arguments and runs the server until shutdown.
    """
    parser = argparse.ArgumentParser(description="FoundationPose Refine")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--idle-timeout", type=int, default=DEFAULT_IDLE_TIMEOUT)
    parser.add_argument(
        "--idle-check-interval", type=int, default=DEFAULT_IDLE_CHECK_INTERVAL
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    FoundationPoseServer(**vars(args)).start()


if __name__ == "__main__":
    main()
