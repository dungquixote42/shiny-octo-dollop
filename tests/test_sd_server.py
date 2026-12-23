"""Tests for SDServerImageGen and SDServerVideoGen nodes."""

from __future__ import annotations

import base64
import io
import json
import math
import threading
import unittest
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from unittest import mock

import av
import numpy as np
import torch
from PIL import Image

from src.my_custom_nodepack import sd_server
from src.my_custom_nodepack.sd_server import (
    SDServerImageGen,
    SDServerVideoGen,
    _decode_video_b64,
)


def _make_png_b64(color: tuple[int, int, int], size: tuple[int, int] = (16, 16)) -> str:
    img = Image.new("RGB", size, color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _make_animated_webp_b64(colors: list[tuple[int, int, int]], size: tuple[int, int] = (16, 16)) -> str:
    frames = [Image.new("RGB", size, c) for c in colors]
    buf = io.BytesIO()
    frames[0].save(
        buf,
        format="WEBP",
        save_all=True,
        append_images=frames[1:],
        duration=60,
        loop=0,
    )
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _make_mp4_b64(
    colors: list[tuple[int, int, int]],
    size: tuple[int, int] = (16, 16),
    include_audio: bool = False,
    audio_sample_rate: int = 32000,
) -> str:
    buf = io.BytesIO()
    with av.open(
        buf,
        mode="w",
        format="mp4",
        options={"movflags": "frag_keyframe+empty_moov"},
    ) as container:
        stream = container.add_stream("mpeg4", rate=16)
        stream.width = size[0]
        stream.height = size[1]
        stream.pix_fmt = "yuv420p"
        audio_stream = container.add_stream("aac", rate=audio_sample_rate) if include_audio else None
        for color in colors:
            arr = np.empty((size[1], size[0], 3), dtype=np.uint8)
            arr[:, :] = color
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        if audio_stream is not None:
            t = np.linspace(0.0, 0.25, audio_sample_rate // 4, endpoint=False, dtype=np.float32)
            tone = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)
            stereo = np.stack([tone, -tone], axis=0)
            aframe = av.AudioFrame.from_ndarray(stereo, format="fltp", layout="stereo")
            aframe.sample_rate = audio_sample_rate
            for packet in audio_stream.encode(aframe):
                container.mux(packet)
            for packet in audio_stream.encode():
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class _MockServerState:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.poll_sequence: list[dict[str, Any]] = []
        self.submit_status: int = 202
        self.submit_response: dict[str, Any] = {}
        self.cancelled_jobs: list[str] = []


def _start_mock_server(state: _MockServerState) -> tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length).decode("utf-8") if length else ""
            parsed_body = json.loads(raw_body) if raw_body else None
            state.requests.append(
                {
                    "method": "POST",
                    "path": self.path,
                    "auth": self.headers.get("Authorization"),
                    "body": parsed_body,
                }
            )
            if self.path.endswith("/cancel"):
                job_id = self.path.split("/")[-2]
                state.cancelled_jobs.append(job_id)
                self._send_json(200, {"id": job_id, "status": "cancelled"})
                return
            self._send_json(state.submit_status, state.submit_response)

        def do_GET(self) -> None:  # noqa: N802
            state.requests.append(
                {
                    "method": "GET",
                    "path": self.path,
                    "auth": self.headers.get("Authorization"),
                    "body": None,
                }
            )
            if state.poll_sequence:
                payload = state.poll_sequence.pop(0)
            else:
                payload = {"id": "job_default", "status": "completed", "result": {}}
            self._send_json(200, payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    return server, f"http://{host}:{port}"


class TestSDServerNodes(unittest.TestCase):
    def test_img_gen_end_to_end(self) -> None:
        state = _MockServerState()
        state.submit_response = {
            "id": "job_img_1",
            "kind": "img_gen",
            "status": "queued",
            "created": 1000,
            "poll_url": "/sdcpp/v1/jobs/job_img_1",
        }
        preview_b64 = _make_png_b64((10, 20, 30), size=(8, 8))
        img0_b64 = _make_png_b64((255, 0, 0), size=(16, 16))
        img1_b64 = _make_png_b64((0, 0, 255), size=(16, 16))

        # Return index 1 before index 0 to verify sorting by index
        state.poll_sequence = [
            {
                "id": "job_img_1",
                "status": "queued",
                "progress": {"stage": "queued", "completed": None, "total": None},
                "preview": None,
            },
            {
                "id": "job_img_1",
                "status": "generating",
                "progress": {"stage": "sampling", "completed": 5, "total": 10},
                "preview": {"pass": 1, "step": 5, "total_steps": 10, "b64_json": preview_b64},
            },
            {
                "id": "job_img_1",
                "status": "completed",
                "progress": {"stage": "encoding", "completed": 10, "total": 10},
                "result": {
                    "output_format": "png",
                    "images": [
                        {"index": 1, "b64_json": img1_b64},
                        {"index": 0, "b64_json": img0_b64},
                    ],
                },
            },
        ]

        server, base_url = _start_mock_server(state)
        try:
            init_img = torch.zeros((1, 8, 8, 4), dtype=torch.float32)
            init_img[:, :, :, 3] = 0.5
            mask_img = torch.ones((1, 8, 8), dtype=torch.float32)
            ref_imgs = torch.zeros((2, 8, 8, 3), dtype=torch.float32)

            pbar_calls: list[tuple[int, int, Any]] = []

            class SpyProgressBar:
                def __init__(self, total: int, node_id: str | None = None) -> None:
                    self.total = total

                def update_absolute(self, value: int, total: int | None = None, preview: Any = None) -> None:
                    if total is not None:
                        self.total = total
                    pbar_calls.append((value, self.total, preview))

            node = SDServerImageGen()
            with (
                mock.patch.object(sd_server, "ProgressBar", SpyProgressBar),
                mock.patch.object(sd_server.time, "sleep", return_value=None),
            ):
                (out_images,) = node.generate(
                    server_url=f"{base_url}/",
                    prompt="a test cat",
                    negative_prompt="blurry",
                    width=512,
                    height=512,
                    steps=10,
                    cfg_scale=6.5,
                    seed=42,
                    batch_count=2,
                    sampler="euler",
                    scheduler="karras",
                    init_image=init_img,
                    mask_image=mask_img,
                    ref_images=ref_imgs,
                    distilled_guidance=3.5,
                    flow_shift=2.0,
                    preview="tae",
                    api_key="secret-token",
                    extra_json='{"sample_params": {"eta": 0.5}, "cache_mode": "easycache"}',
                )
        finally:
            server.shutdown()
            server.server_close()

        post_req = state.requests[0]
        self.assertEqual(post_req["path"], "/sdcpp/v1/img_gen")
        self.assertEqual(post_req["auth"], "Bearer secret-token")
        body = post_req["body"]
        self.assertEqual(body["prompt"], "a test cat")
        self.assertEqual(body["sample_params"]["sample_method"], "euler")
        self.assertEqual(body["sample_params"]["scheduler"], "karras")
        self.assertEqual(body["sample_params"]["sample_steps"], 10)
        self.assertEqual(body["sample_params"]["eta"], 0.5)
        self.assertEqual(body["sample_params"]["flow_shift"], 2.0)
        self.assertEqual(body["sample_params"]["guidance"]["txt_cfg"], 6.5)
        self.assertEqual(body["sample_params"]["guidance"]["distilled_guidance"], 3.5)
        self.assertEqual(body["cache_mode"], "easycache")
        self.assertIsInstance(body["init_image"], str)
        self.assertIsInstance(body["mask_image"], str)
        self.assertEqual(len(body["ref_images"]), 2)

        with Image.open(io.BytesIO(base64.b64decode(body["init_image"]))) as decoded_init:
            self.assertEqual(decoded_init.mode, "RGBA")
        with Image.open(io.BytesIO(base64.b64decode(body["mask_image"]))) as decoded_mask:
            self.assertEqual(decoded_mask.mode, "L")

        self.assertEqual(len(pbar_calls), 2)
        self.assertEqual(pbar_calls[0][0:2], (5, 10))
        self.assertIsNotNone(pbar_calls[0][2])
        self.assertEqual(pbar_calls[0][2][0], "PNG")

        self.assertEqual(out_images.shape, (2, 16, 16, 3))
        self.assertEqual(out_images.dtype, torch.float32)
        self.assertAlmostEqual(float(out_images[0, 0, 0, 0]), 1.0, places=3)
        self.assertAlmostEqual(float(out_images[0, 0, 0, 2]), 0.0, places=3)
        self.assertAlmostEqual(float(out_images[1, 0, 0, 2]), 1.0, places=3)

    def test_vid_gen_animated_webp(self) -> None:
        state = _MockServerState()
        state.submit_response = {
            "id": "job_vid_1",
            "kind": "vid_gen",
            "status": "queued",
            "created": 1000,
            "poll_url": "/sdcpp/v1/jobs/job_vid_1",
        }
        webp_b64 = _make_animated_webp_b64([(255, 0, 0), (0, 255, 0), (0, 0, 255)], size=(16, 16))
        state.poll_sequence = [
            {
                "id": "job_vid_1",
                "status": "completed",
                "progress": {"stage": "encoding", "completed": 1, "total": 1},
                "result": {
                    "output_format": "webp",
                    "mime_type": "image/webp",
                    "fps": 24,
                    "frame_count": 3,
                    "b64_json": webp_b64,
                },
            }
        ]

        server, base_url = _start_mock_server(state)
        try:
            node = SDServerVideoGen()
            with mock.patch.object(sd_server.time, "sleep", return_value=None):
                frames, actual_fps, audio = node.generate(
                    server_url=base_url,
                    prompt="a walking cat",
                    negative_prompt="",
                    width=320,
                    height=240,
                    video_frames=9,
                    fps=16,
                    steps=0,
                    cfg_scale=5.0,
                    seed=123,
                    sampler="default",
                    scheduler="default",
                    high_noise_steps=12,
                    moe_boundary=0.875,
                )
        finally:
            server.shutdown()
            server.server_close()

        body = state.requests[0]["body"]
        self.assertEqual(state.requests[0]["path"], "/sdcpp/v1/vid_gen")
        self.assertEqual(body["high_noise_sample_params"], {"sample_steps": 12})
        self.assertAlmostEqual(body["moe_boundary"], 0.875, places=4)
        self.assertNotIn("sample_steps", body["sample_params"])
        self.assertNotIn("sample_method", body["sample_params"])
        self.assertNotIn("scheduler", body["sample_params"])

        self.assertEqual(frames.shape, (3, 16, 16, 3))
        self.assertEqual(frames.dtype, torch.float32)
        self.assertEqual(actual_fps, 24.0)
        self.assertIsNone(audio)

    def test_vid_gen_pyav_mp4(self) -> None:
        mp4_b64 = _make_mp4_b64([(255, 0, 0), (0, 255, 0), (0, 0, 255)], size=(16, 16))
        frames, audio = _decode_video_b64(mp4_b64, output_format="mp4")
        self.assertEqual(frames.shape, (3, 16, 16, 3))
        self.assertEqual(frames.dtype, torch.float32)
        self.assertGreaterEqual(float(frames.min()), 0.0)
        self.assertLessEqual(float(frames.max()), 1.0)
        self.assertIsNone(audio)

    def test_vid_gen_pyav_mp4_with_audio(self) -> None:
        mp4_b64 = _make_mp4_b64(
            [(255, 0, 0), (0, 255, 0), (0, 0, 255)],
            size=(16, 16),
            include_audio=True,
            audio_sample_rate=32000,
        )
        frames, audio = _decode_video_b64(mp4_b64, output_format="mp4")
        self.assertEqual(frames.shape, (3, 16, 16, 3))
        self.assertIsNotNone(audio)
        assert audio is not None
        self.assertEqual(audio["sample_rate"], 32000)
        waveform = audio["waveform"]
        self.assertEqual(waveform.ndim, 3)
        self.assertEqual(waveform.shape[0], 1)
        self.assertEqual(waveform.shape[1], 2)
        self.assertGreater(waveform.shape[2], 0)
        self.assertEqual(waveform.dtype, torch.float32)
        self.assertGreater(float(waveform.abs().max()), 0.1)

    def test_vid_gen_ref_video_and_audios(self) -> None:
        state = _MockServerState()
        state.submit_response = {
            "id": "job_vid_ref",
            "kind": "vid_gen",
            "status": "queued",
            "created": 1000,
            "poll_url": "/sdcpp/v1/jobs/job_vid_ref",
        }
        webp_b64 = _make_animated_webp_b64([(10, 20, 30)], size=(16, 16))
        state.poll_sequence = [
            {
                "id": "job_vid_ref",
                "status": "completed",
                "progress": {"stage": "encoding", "completed": 1, "total": 1},
                "result": {
                    "output_format": "webp",
                    "mime_type": "image/webp",
                    "fps": 24,
                    "frame_count": 1,
                    "b64_json": webp_b64,
                },
            }
        ]

        ref_video = torch.zeros((5, 8, 8, 4), dtype=torch.float32)
        ref_video_audio = {
            "waveform": torch.tensor([[[0.0, 0.5, -0.5, 1.0], [0.0, -1.0, 0.25, -0.25]]], dtype=torch.float32),
            "sample_rate": 32000,
        }
        ref_audio = {
            "waveform": torch.tensor([[[0.0, 1.0, -1.0]]], dtype=torch.float32),
            "sample_rate": 16000,
        }

        server, base_url = _start_mock_server(state)
        try:
            node = SDServerVideoGen()
            with mock.patch.object(sd_server.time, "sleep", return_value=None):
                node.generate(
                    server_url=base_url,
                    prompt="ref video test",
                    negative_prompt="",
                    width=320,
                    height=240,
                    video_frames=22,
                    fps=24,
                    steps=10,
                    cfg_scale=5.0,
                    seed=7,
                    sampler="default",
                    scheduler="default",
                    ref_video=ref_video,
                    ref_video_audio=ref_video_audio,
                    ref_audio=ref_audio,
                )
        finally:
            server.shutdown()
            server.server_close()

        body = state.requests[0]["body"]
        self.assertEqual(len(body["ref_videos"]), 1)
        self.assertEqual(len(body["ref_videos"][0]), 5)
        with Image.open(io.BytesIO(base64.b64decode(body["ref_videos"][0][0]))) as decoded_frame:
            self.assertEqual(decoded_frame.mode, "RGB")

        self.assertEqual(len(body["ref_video_audios"]), 1)
        with wave.open(io.BytesIO(base64.b64decode(body["ref_video_audios"][0])), "rb") as wav_in:
            self.assertEqual(wav_in.getnchannels(), 2)
            self.assertEqual(wav_in.getsampwidth(), 2)
            self.assertEqual(wav_in.getframerate(), 32000)
            self.assertEqual(wav_in.getnframes(), 4)
            samples = np.frombuffer(wav_in.readframes(4), dtype="<i2").reshape(4, 2)
            self.assertEqual(int(samples[1, 0]), 16384)
            self.assertEqual(int(samples[1, 1]), -32767)
            self.assertEqual(int(samples[3, 0]), 32767)

        self.assertEqual(len(body["ref_audios"]), 1)
        with wave.open(io.BytesIO(base64.b64decode(body["ref_audios"][0])), "rb") as wav_in:
            self.assertEqual(wav_in.getnchannels(), 1)
            self.assertEqual(wav_in.getsampwidth(), 2)
            self.assertEqual(wav_in.getframerate(), 16000)
            self.assertEqual(wav_in.getnframes(), 3)
            samples = np.frombuffer(wav_in.readframes(3), dtype="<i2")
            self.assertEqual(samples.tolist(), [0, 32767, -32767])

    def test_job_failure_and_http_error(self) -> None:
        # Case 1: HTTP 503 submission error
        state_http = _MockServerState()
        state_http.submit_status = 503
        state_http.submit_response = {"error": "No current model is configured", "code": "model_not_loaded"}
        server, base_url = _start_mock_server(state_http)
        try:
            node = SDServerImageGen()
            with self.assertRaises(RuntimeError) as ctx:
                node.generate(
                    server_url=base_url,
                    prompt="cat",
                    negative_prompt="",
                    width=512,
                    height=512,
                    steps=20,
                    cfg_scale=7.0,
                    seed=1,
                    batch_count=1,
                    sampler="default",
                    scheduler="default",
                )
            self.assertIn("503", str(ctx.exception))
            self.assertIn("model_not_loaded", str(ctx.exception))
        finally:
            server.shutdown()
            server.server_close()

        # Case 2: Failed job status
        state_fail = _MockServerState()
        state_fail.submit_response = {
            "id": "job_fail_1",
            "kind": "img_gen",
            "status": "queued",
            "poll_url": "/sdcpp/v1/jobs/job_fail_1",
        }
        state_fail.poll_sequence = [
            {
                "id": "job_fail_1",
                "status": "failed",
                "error": {"code": "generation_failed", "message": "generate_image returned empty results"},
            }
        ]
        server, base_url = _start_mock_server(state_fail)
        try:
            node = SDServerImageGen()
            with (
                mock.patch.object(sd_server.time, "sleep", return_value=None),
                self.assertRaises(RuntimeError) as ctx,
            ):
                node.generate(
                    server_url=base_url,
                    prompt="cat",
                    negative_prompt="",
                    width=512,
                    height=512,
                    steps=20,
                    cfg_scale=7.0,
                    seed=1,
                    batch_count=1,
                    sampler="default",
                    scheduler="default",
                )
            self.assertIn("generation_failed", str(ctx.exception))
            self.assertIn("generate_image returned empty results", str(ctx.exception))
        finally:
            server.shutdown()
            server.server_close()

    def test_cancel_on_interrupt(self) -> None:
        state = _MockServerState()
        state.submit_response = {
            "id": "job_cancel_1",
            "kind": "img_gen",
            "status": "queued",
            "poll_url": "/sdcpp/v1/jobs/job_cancel_1",
        }
        server, base_url = _start_mock_server(state)
        try:
            node = SDServerImageGen()
            with (
                mock.patch.object(sd_server, "processing_interrupted", return_value=True),
                mock.patch.object(
                    sd_server,
                    "throw_exception_if_processing_interrupted",
                    side_effect=InterruptedError("cancelled"),
                ),
                self.assertRaises(InterruptedError),
            ):
                node.generate(
                    server_url=base_url,
                    prompt="cat",
                    negative_prompt="",
                    width=512,
                    height=512,
                    steps=20,
                    cfg_scale=7.0,
                    seed=1,
                    batch_count=1,
                    sampler="default",
                    scheduler="default",
                )
        finally:
            server.shutdown()
            server.server_close()

        self.assertEqual(state.cancelled_jobs, ["job_cancel_1"])

    def test_is_changed_seed(self) -> None:
        nan_val = SDServerImageGen.IS_CHANGED(seed=-1, prompt="abc")
        self.assertIsNotNone(nan_val)
        self.assertTrue(math.isnan(nan_val))
        self.assertIsNone(SDServerImageGen.IS_CHANGED(seed=42, prompt="abc"))

        vid_nan = SDServerVideoGen.IS_CHANGED(seed=-1, prompt="abc")
        self.assertIsNotNone(vid_nan)
        self.assertTrue(math.isnan(vid_nan))
        self.assertIsNone(SDServerVideoGen.IS_CHANGED(seed=0, prompt="abc"))


if __name__ == "__main__":
    unittest.main()
