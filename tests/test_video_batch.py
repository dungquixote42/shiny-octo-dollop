"""Tests for VideoBatchJsonLoader node."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.my_custom_nodepack.nodes import (
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
)
from src.my_custom_nodepack.video_batch import VideoBatchJsonLoader


def _write_solid_png(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (16, 12)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, format="PNG")


class TestVideoBatchJsonLoader(unittest.TestCase):
    def test_registration_and_metadata(self) -> None:
        self.assertIn("VideoBatchJsonLoader", NODE_CLASS_MAPPINGS)
        self.assertIn("VideoBatchJsonLoader", NODE_DISPLAY_NAME_MAPPINGS)
        self.assertIs(NODE_CLASS_MAPPINGS["VideoBatchJsonLoader"], VideoBatchJsonLoader)
        self.assertEqual(VideoBatchJsonLoader.RETURN_TYPES, ("INT", "IMAGE", "IMAGE", "INT"))
        self.assertEqual(
            VideoBatchJsonLoader.RETURN_NAMES,
            ("fps", "init_image", "end_image", "video_frames"),
        )

    def test_load_multiple_batch_entries_relative_and_absolute(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            init0 = root / "frames" / "init0.png"
            end0 = root / "frames" / "end0.png"
            init1 = root / "abs" / "init1.png"
            end1 = root / "abs" / "end1.png"

            _write_solid_png(init0, (255, 0, 0), size=(12, 8))
            _write_solid_png(end0, (0, 255, 0), size=(12, 8))
            _write_solid_png(init1, (0, 0, 255), size=(10, 6))
            _write_solid_png(end1, (255, 255, 0), size=(10, 6))

            json_path = root / "batch.json"
            payload = {
                "fps": 16,
                "batch": [
                    {
                        "init_image": "frames/init0.png",
                        "end_image": "frames/end0.png",
                        "video_frames": 33,
                    },
                    {
                        "init_image": str(init1),
                        "end_image": str(end1),
                        "video_frames": 49,
                    },
                ],
            }
            json_path.write_text(json.dumps(payload), encoding="utf-8")

            node = VideoBatchJsonLoader()

            fps0, t_init0, t_end0, frames0 = node.load(str(json_path), 0)
            self.assertIsInstance(fps0, int)
            self.assertEqual(fps0, 16)
            self.assertIsInstance(frames0, int)
            self.assertEqual(frames0, 33)
            self.assertEqual(t_init0.shape, (1, 8, 12, 3))
            self.assertEqual(t_end0.shape, (1, 8, 12, 3))
            self.assertEqual(t_init0.dtype, torch.float32)
            self.assertAlmostEqual(float(t_init0[0, 0, 0, 0]), 1.0, places=3)
            self.assertAlmostEqual(float(t_init0[0, 0, 0, 1]), 0.0, places=3)
            self.assertAlmostEqual(float(t_end0[0, 0, 0, 1]), 1.0, places=3)

            fps1, t_init1, t_end1, frames1 = node.load(str(json_path), 1)
            self.assertEqual(fps1, 16)
            self.assertEqual(frames1, 49)
            self.assertEqual(t_init1.shape, (1, 6, 10, 3))
            self.assertEqual(t_end1.shape, (1, 6, 10, 3))
            self.assertAlmostEqual(float(t_init1[0, 0, 0, 2]), 1.0, places=3)
            self.assertAlmostEqual(float(t_end1[0, 0, 0, 0]), 1.0, places=3)
            self.assertAlmostEqual(float(t_end1[0, 0, 0, 1]), 1.0, places=3)

    def test_exif_orientation_transpose(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            # Create a 4x2 image (width=4, height=2) with EXIF Orientation=6 (Rotate 90 CW -> 2x4)
            arr = np.zeros((2, 4, 3), dtype=np.uint8)
            arr[:, :2] = (255, 0, 0)
            arr[:, 2:] = (0, 0, 255)
            img = Image.fromarray(arr, mode="RGB")
            exif = img.getexif()
            exif[0x0112] = 6  # Orientation: Rotate 90 CW

            init_path = root / "rotated.png"
            end_path = root / "plain.png"
            img.save(init_path, format="PNG", exif=exif)
            _write_solid_png(end_path, (0, 255, 0), size=(2, 4))

            json_path = root / "batch.json"
            json_path.write_text(
                json.dumps(
                    {
                        "fps": 24,
                        "batch": [
                            {
                                "init_image": "rotated.png",
                                "end_image": "plain.png",
                                "video_frames": 17,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            node = VideoBatchJsonLoader()
            _, t_init, _, _ = node.load(str(json_path), 0)
            # After 90 CW rotation, width=2, height=4 -> tensor shape [1, 4, 2, 3]
            self.assertEqual(t_init.shape, (1, 4, 2, 3))
            # Top half was left half (red), bottom half was right half (blue)
            self.assertAlmostEqual(float(t_init[0, 0, 0, 0]), 1.0, places=3)
            self.assertAlmostEqual(float(t_init[0, 3, 0, 2]), 1.0, places=3)

    def test_missing_keys_and_bad_index_raise(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            init_path = root / "init.png"
            end_path = root / "end.png"
            _write_solid_png(init_path, (10, 20, 30))
            _write_solid_png(end_path, (40, 50, 60))

            node = VideoBatchJsonLoader()
            json_path = root / "batch.json"

            # Missing top-level 'fps'
            json_path.write_text(
                json.dumps(
                    {
                        "batch": [
                            {
                                "init_image": "init.png",
                                "end_image": "end.png",
                                "video_frames": 33,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(KeyError):
                node.load(str(json_path), 0)

            # Missing top-level 'batch'
            json_path.write_text(json.dumps({"fps": 16}), encoding="utf-8")
            with self.assertRaises(KeyError):
                node.load(str(json_path), 0)

            # Missing item keys
            for missing_key in ("init_image", "end_image", "video_frames"):
                item = {
                    "init_image": "init.png",
                    "end_image": "end.png",
                    "video_frames": 33,
                }
                del item[missing_key]
                json_path.write_text(
                    json.dumps({"fps": 16, "batch": [item]}),
                    encoding="utf-8",
                )
                with self.assertRaises(KeyError):
                    node.load(str(json_path), 0)

            # Out-of-range batch_index
            json_path.write_text(
                json.dumps(
                    {
                        "fps": 16,
                        "batch": [
                            {
                                "init_image": "init.png",
                                "end_image": "end.png",
                                "video_frames": 33,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(IndexError):
                node.load(str(json_path), 1)

    def test_is_changed(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            init_path = root / "init.png"
            end_path = root / "end.png"
            _write_solid_png(init_path, (1, 2, 3))
            _write_solid_png(end_path, (4, 5, 6))

            json_path = root / "batch.json"
            json_path.write_text(
                json.dumps(
                    {
                        "fps": 16,
                        "batch": [
                            {
                                "init_image": "init.png",
                                "end_image": "end.png",
                                "video_frames": 33,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            h1 = VideoBatchJsonLoader.IS_CHANGED(str(json_path), 0)
            h2 = VideoBatchJsonLoader.IS_CHANGED(str(json_path), 0)
            self.assertIsInstance(h1, str)
            self.assertEqual(h1, h2)

            # Updating the image changes the hash
            _write_solid_png(init_path, (200, 100, 50))
            h3 = VideoBatchJsonLoader.IS_CHANGED(str(json_path), 0)
            self.assertNotEqual(h1, h3)

            # Updating the JSON changes the hash
            json_path.write_text(
                json.dumps(
                    {
                        "fps": 24,
                        "batch": [
                            {
                                "init_image": "init.png",
                                "end_image": "end.png",
                                "video_frames": 33,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            h4 = VideoBatchJsonLoader.IS_CHANGED(str(json_path), 0)
            self.assertNotEqual(h3, h4)

            # Missing file or bad index returns NaN
            nan_missing = VideoBatchJsonLoader.IS_CHANGED(str(root / "missing.json"), 0)
            self.assertIsInstance(nan_missing, float)
            self.assertTrue(math.isnan(nan_missing))

            nan_oob = VideoBatchJsonLoader.IS_CHANGED(str(json_path), 5)
            self.assertIsInstance(nan_oob, float)
            self.assertTrue(math.isnan(nan_oob))


if __name__ == "__main__":
    unittest.main()
