"""Send a Base64 JSON scene and print the decoded camera-frame root poses."""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serialization import NDArrayData


def build_request(scene: Path) -> dict[str, Any]:
    """Encode the image, depth and CAD inputs for one scene.

    Args:
        scene: Directory with rgb.png, depth.npy, metadata.json and UID-named metric GLBs.

    Returns:
        JSON-compatible payload using Model Haven's array representation.

    Raises:
        OSError: If a required file cannot be read.
        KeyError: If required metadata is missing.
        ValueError: If the scene metadata or an object UID is invalid.
    """
    metadata = json.loads((scene / "metadata.json").read_text())
    depth = np.load(scene / "depth.npy", allow_pickle=False).astype(np.float32)
    intrinsics = np.asarray(metadata["intrinsics"], dtype=np.float64)

    glb_data, initial_poses = {}, {}
    for obj in metadata["objects"]:
        uid = obj["uid"]
        if not uid or Path(uid).name != uid or uid in glb_data:
            raise ValueError(f"Invalid or duplicate UID: {uid}")
        glb_data[uid] = base64.b64encode((scene / f"{uid}.glb").read_bytes()).decode(
            "ascii"
        )
        pose = np.asarray(obj["pose"], dtype=np.float64)
        initial_poses[uid] = NDArrayData.from_array(pose).model_dump()

    return {
        "image": base64.b64encode((scene / "rgb.png").read_bytes()).decode("ascii"),
        "depth": NDArrayData.from_array(depth).model_dump(),
        "intrinsics": NDArrayData.from_array(intrinsics).model_dump(),
        "glb_data": glb_data,
        "initial_poses": initial_poses,
        "iterations": metadata.get("iterations", 2),
    }


def main() -> None:
    """Submit a scene and display the returned matrices and skipped UIDs.

    Raises:
        OSError: If an input file cannot be read.
        KeyError: If a required input or result field is missing.
        ValueError: If scene metadata or an encoded array is invalid.
        requests.RequestException: If the HTTP request fails.

    Note:
        Sends one JSON request and writes human-readable results to stdout.
    """
    parser = argparse.ArgumentParser(description="Refine one RGB-D scene")
    parser.add_argument("scene", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8011")
    args = parser.parse_args()

    response = requests.post(
        f"{args.url.rstrip('/')}/refine", json=build_request(args.scene), timeout=600
    )
    response.raise_for_status()
    result = response.json()
    result["poses"] = {
        uid: NDArrayData.model_validate(payload).to_array().tolist()
        for uid, payload in result["poses"].items()
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
