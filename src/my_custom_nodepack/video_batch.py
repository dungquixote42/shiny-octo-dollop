"""ComfyUI node for loading video batch parameters and images from a JSON file."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps


def _resolve_image_path(json_file: Path, image_path: str) -> Path:
    """Resolve an image path, preferring paths relative to the JSON file when not absolute."""
    p = Path(str(image_path).strip()).expanduser()
    if p.is_absolute():
        return p
    rel = json_file.parent / p
    if rel.exists() or not p.exists():
        return rel
    return p


def _load_image_tensor(image_path: Path) -> torch.Tensor:
    """Load an image file into a ComfyUI IMAGE tensor [1, H, W, 3] float32 in [0, 1]."""
    with Image.open(image_path) as img:
        transposed = ImageOps.exif_transpose(img)
        rgb = transposed.convert("RGB")
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


class VideoBatchJsonLoader:
    """Load fps, init_image, end_image, and video_frames from a batch JSON file."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "json_path": ("STRING", {"default": "", "multiline": False}),
                "batch_index": ("INT", {"default": 0, "min": 0, "max": 0x7FFFFFFF, "step": 1}),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "INT", "INT", "INT")
    RETURN_NAMES = ("init_image", "end_image", "video_frames", "fps", "batch_size")
    FUNCTION = "load"
    CATEGORY = "utils"

    @classmethod
    def IS_CHANGED(cls, json_path: str, batch_index: int) -> str | float:
        try:
            json_file = Path(json_path.strip()).expanduser()
            raw_json = json_file.read_bytes()
            data = json.loads(raw_json.decode("utf-8"))
            item = data["batch"][batch_index]
            init_path = _resolve_image_path(json_file, item["init_image"])
            end_path = _resolve_image_path(json_file, item["end_image"])

            hasher = hashlib.sha256()
            hasher.update(str(batch_index).encode("utf-8"))
            hasher.update(raw_json)
            hasher.update(init_path.read_bytes())
            hasher.update(end_path.read_bytes())
            return hasher.hexdigest()
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            return float("nan")

    def load(
        self,
        json_path: str,
        batch_index: int,
    ) -> tuple[int, torch.Tensor, torch.Tensor, int]:
        json_file = Path(json_path.strip()).expanduser()
        data = json.loads(json_file.read_text(encoding="utf-8"))

        item = data["batch"][batch_index]
        init_image_path = _resolve_image_path(json_file, item["init_image"])
        end_image_path = _resolve_image_path(json_file, item["end_image"])
        video_frames = int(item["video_frames"])
        fps = int(data["fps"])
        batch_size = len(data["batch"])

        return (
            _load_image_tensor(init_image_path),
            _load_image_tensor(end_image_path),
            video_frames,
            fps,
            batch_size
        )


VIDEO_BATCH_NODE_CLASS_MAPPINGS = {
    "VideoBatchJsonLoader": VideoBatchJsonLoader,
}

VIDEO_BATCH_NODE_DISPLAY_NAME_MAPPINGS = {
    "VideoBatchJsonLoader": "Video Batch JSON Loader",
}
