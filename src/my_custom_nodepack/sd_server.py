"""ComfyUI nodes for interacting with stable-diffusion.cpp's sd-server API."""

from __future__ import annotations

import base64
import io
import json
import time
import urllib.error
import urllib.request
import wave
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageSequence

try:
    import av
except ImportError:
    av = None  # type: ignore[assignment]

try:
    from comfy.model_management import (
        processing_interrupted,
        throw_exception_if_processing_interrupted,
    )
    from comfy.utils import ProgressBar
except ImportError:
    class ProgressBar:  # type: ignore[no-redef]
        def __init__(self, total: int, node_id: str | None = None) -> None:
            self.total = total
            self.current = 0

        def update_absolute(self, value: int, total: int | None = None, preview: Any = None) -> None:
            if total is not None:
                self.total = total
            self.current = value

        def update(self, value: int) -> None:
            self.update_absolute(self.current + value)

    def processing_interrupted() -> bool:
        return False

    def throw_exception_if_processing_interrupted() -> None:
        raise InterruptedError("Processing interrupted")


SAMPLERS = [
    "default",
    "euler",
    "euler_a",
    "heun",
    "dpm2",
    "dpm++2s_a",
    "dpm++2m",
    "dpm++2mv2",
    "ipndm",
    "ipndm_v",
    "lcm",
    "ddim_trailing",
    "tcd",
    "res_multistep",
    "res_2s",
    "er_sde",
    "euler_cfg_pp",
    "euler_a_cfg_pp",
    "euler_ge",
    "dpm++2m_sde",
    "dpm++2m_sde_bt",
    "lms",
]

SCHEDULERS = [
    "default",
    "discrete",
    "karras",
    "exponential",
    "ays",
    "gits",
    "sgm_uniform",
    "simple",
    "smoothstep",
    "kl_optimal",
    "lcm",
    "bong_tangent",
    "ltx2",
    "logit_normal",
    "flux2",
    "flux",
    "beta",
    "llada_image",
]

PREVIEW_MODES = ["none", "proj", "tae", "vae"]


def _normalize_base_url(server_url: str) -> str:
    """Validate and strip trailing slashes from the sd-server base URL."""
    url = server_url.strip().rstrip("/")
    if not url or not (url.startswith("http://") or url.startswith("https://")):
        raise ValueError(f"Invalid sd-server URL {server_url!r}: expected http:// or https:// URL")
    return url


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override into base without clobbering sibling nested keys."""
    result = dict(base)
    for key, value in override.items():
        existing = result.get(key)
        if isinstance(existing, dict) and isinstance(value, dict):
            result[key] = _deep_merge(existing, value)
        else:
            result[key] = value
    return result


def _parse_extra_json(extra_json: str) -> dict[str, Any]:
    """Parse optional JSON overrides into a dictionary."""
    text = extra_json.strip()
    if not text:
        return {}
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("extra_json must decode to a JSON object")
    return parsed


def _request_json(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    api_key: str = "",
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Send an HTTP JSON request to sd-server and decode the JSON response."""
    headers: dict[str, str] = {"Accept": "application/json"}
    data: bytes | None = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    token = api_key.strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        body_text = ""
        try:
            body_text = exc.read().decode("utf-8", errors="replace")
            err_json = json.loads(body_text)
        except Exception:
            err_json = None
        if isinstance(err_json, dict):
            err_obj = err_json.get("error")
            if isinstance(err_obj, dict):
                code = err_obj.get("code", "")
                msg = err_obj.get("message") or body_text
                detail = f"{code}: {msg}" if code else str(msg)
            else:
                code = err_json.get("code", "")
                msg = err_json.get("message") or err_obj or body_text
                detail = f"{code}: {msg}" if code else str(msg)
        else:
            detail = body_text or str(exc.reason)
        raise RuntimeError(f"sd-server HTTP {exc.code} for {method} {url}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Failed to connect to sd-server at {url}: {exc.reason}") from exc

    parsed = json.loads(raw.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise RuntimeError(f"Unexpected non-object JSON response from {url}")
    return parsed


def _encode_image_tensor(tensor: torch.Tensor, keep_alpha: bool = True) -> list[str]:
    """Encode a ComfyUI IMAGE tensor [B, H, W, C] (or [H, W, C]) into PNG base64 strings."""
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != 4:
        raise ValueError(f"Expected IMAGE tensor with 3 or 4 dims, got shape {tuple(tensor.shape)}")

    uint8_batch = tensor.detach().cpu().clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).numpy()
    encoded: list[str] = []
    for frame in uint8_batch:
        channels = frame.shape[2]
        if channels == 1:
            pil_img = Image.fromarray(frame[:, :, 0], mode="L")
        elif channels >= 4 and keep_alpha:
            pil_img = Image.fromarray(frame[:, :, :4], mode="RGBA")
        else:
            pil_img = Image.fromarray(frame[:, :, :3], mode="RGB")

        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        encoded.append(base64.b64encode(buf.getvalue()).decode("ascii"))
    return encoded


def _encode_mask_tensor(mask: torch.Tensor) -> str:
    """Encode a ComfyUI MASK tensor [H, W] or [B, H, W] into a 1-channel PNG base64 string."""
    if mask.ndim == 3:
        mask = mask[0]
    elif mask.ndim == 4:
        mask = mask[0, :, :, 0]
    if mask.ndim != 2:
        raise ValueError(f"Expected MASK tensor with 2 or 3 dims, got shape {tuple(mask.shape)}")

    uint8_mask = mask.detach().cpu().clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).numpy()
    pil_img = Image.fromarray(uint8_mask, mode="L")
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _encode_audio_dict(audio: dict[str, Any]) -> str:
    """Encode a ComfyUI AUDIO dict ({waveform, sample_rate}) into a PCM16 WAV base64 string."""
    if not isinstance(audio, dict) or "waveform" not in audio or "sample_rate" not in audio:
        raise ValueError("Expected AUDIO dict with 'waveform' and 'sample_rate' keys")

    waveform = audio["waveform"]
    if not isinstance(waveform, torch.Tensor):
        raise ValueError(f"Expected AUDIO 'waveform' to be a torch.Tensor, got {type(waveform).__name__}")

    sample_rate = int(audio["sample_rate"])
    if sample_rate <= 0:
        raise ValueError(f"Expected positive AUDIO 'sample_rate', got {sample_rate}")

    if waveform.ndim == 3:
        waveform = waveform[0]
    elif waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    if waveform.ndim != 2:
        raise ValueError(f"Expected AUDIO waveform with 1, 2, or 3 dims, got shape {tuple(waveform.shape)}")

    channels, num_samples = waveform.shape
    if channels <= 0 or num_samples <= 0:
        raise ValueError(f"AUDIO waveform must be non-empty, got shape {tuple(waveform.shape)}")

    pcm16 = (
        waveform.detach()
        .cpu()
        .to(torch.float32)
        .clamp(-1.0, 1.0)
        .mul(32767.0)
        .round()
        .to(torch.int16)
        .transpose(0, 1)
        .contiguous()
        .numpy()
        .astype("<i2", copy=False)
    )

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm16.tobytes())
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _decode_images_b64(images_list: list[dict[str, Any]]) -> torch.Tensor:
    """Decode sdcpp API result.images entries into a ComfyUI IMAGE tensor [B, H, W, 3]."""
    if not images_list:
        raise RuntimeError("sd-server returned no images")

    ordered = sorted(
        enumerate(images_list),
        key=lambda pair: int(pair[1].get("index", pair[0])),
    )
    arrays: list[np.ndarray] = []
    for _, item in ordered:
        b64_str = item.get("b64_json")
        if not b64_str:
            raise RuntimeError("sd-server image entry is missing 'b64_json'")
        raw = base64.b64decode(b64_str)
        with Image.open(io.BytesIO(raw)) as img:
            rgb = img.convert("RGB")
            arrays.append(np.asarray(rgb, dtype=np.float32) / 255.0)

    return torch.from_numpy(np.stack(arrays, axis=0))


def _decode_video_b64(b64_data: str, output_format: str = "") -> tuple[torch.Tensor, dict[str, Any] | None]:
    """Decode a base64-encoded video container from sd-server into ([F, H, W, 3] float32, optional AUDIO dict)."""
    raw = base64.b64decode(b64_data)
    fmt = output_format.strip().lower()
    frames: list[np.ndarray] = []
    audio: dict[str, Any] | None = None

    if fmt == "webp":
        with Image.open(io.BytesIO(raw)) as img:
            for frame in ImageSequence.Iterator(img):
                frames.append(np.asarray(frame.convert("RGB"), dtype=np.float32) / 255.0)
    else:
        if av is None:
            raise RuntimeError(
                f"PyAV ('av') is required to decode sd-server video format {fmt or 'container'!r}"
            )
        audio_chunks: list[np.ndarray] = []
        audio_sample_rate = 0
        with av.open(io.BytesIO(raw)) as container:
            video_stream = container.streams.video[0] if container.streams.video else None
            if video_stream is None:
                raise RuntimeError("sd-server returned a video container with zero frames")
            audio_stream = next((s for s in container.streams.audio if s.codec_context is not None), None)
            streams = [video_stream]
            resampler = None
            if audio_stream is not None:
                streams.append(audio_stream)
                resampler = av.audio.resampler.AudioResampler(format="fltp")
                if audio_stream.sample_rate:
                    audio_sample_rate = int(audio_stream.sample_rate)

            for packet in container.demux(*streams):
                if packet.stream.type == "video":
                    for frame in packet.decode():
                        frames.append(frame.to_ndarray(format="rgb24").astype(np.float32) / 255.0)
                elif packet.stream.type == "audio" and resampler is not None:
                    for frame in packet.decode():
                        for rframe in resampler.resample(frame):
                            arr = rframe.to_ndarray()
                            if arr.ndim == 1:
                                arr = arr[np.newaxis, :]
                            if arr.size > 0:
                                audio_chunks.append(arr)
                            if rframe.sample_rate:
                                audio_sample_rate = int(rframe.sample_rate)

            if resampler is not None:
                for rframe in resampler.resample(None):
                    arr = rframe.to_ndarray()
                    if arr.ndim == 1:
                        arr = arr[np.newaxis, :]
                    if arr.size > 0:
                        audio_chunks.append(arr)
                    if rframe.sample_rate:
                        audio_sample_rate = int(rframe.sample_rate)

        if audio_chunks and audio_sample_rate > 0:
            audio_data = np.concatenate(audio_chunks, axis=1)
            audio = {
                "waveform": torch.from_numpy(audio_data.astype(np.float32, copy=False)).unsqueeze(0),
                "sample_rate": audio_sample_rate,
            }

    if not frames:
        raise RuntimeError("sd-server returned a video container with zero frames")
    return torch.from_numpy(np.stack(frames, axis=0)), audio


def _submit_and_poll_job(
    base_url: str,
    endpoint: str,
    payload: dict[str, Any],
    api_key: str = "",
    poll_interval: float = 0.25,
) -> dict[str, Any]:
    """Submit an async job to sd-server, report progress/previews, and wait for completion."""
    submit_url = f"{base_url}{endpoint}"
    submission = _request_json("POST", submit_url, payload=payload, api_key=api_key)
    job_id = submission.get("id")
    if not job_id:
        raise RuntimeError(f"sd-server submission response missing 'id': {submission}")
    poll_path = submission.get("poll_url") or f"/sdcpp/v1/jobs/{job_id}"
    poll_url = poll_path if poll_path.startswith("http") else f"{base_url}{poll_path}"
    cancel_url = f"{base_url}/sdcpp/v1/jobs/{job_id}/cancel"

    pbar = ProgressBar(1)
    last_preview_key: tuple[Any, Any] | None = None

    while True:
        if processing_interrupted():
            try:
                _request_json("POST", cancel_url, payload=None, api_key=api_key, timeout=10.0)
            except Exception:
                pass
            throw_exception_if_processing_interrupted()

        job = _request_json("GET", poll_url, payload=None, api_key=api_key)
        status = job.get("status")

        progress = job.get("progress") or {}
        completed = progress.get("completed")
        total = progress.get("total")

        preview_obj = job.get("preview")
        preview_tuple = None
        if isinstance(preview_obj, dict) and preview_obj.get("b64_json"):
            preview_key = (preview_obj.get("pass"), preview_obj.get("step"))
            if preview_key != last_preview_key:
                try:
                    raw_preview = base64.b64decode(preview_obj["b64_json"])
                    pil_preview = Image.open(io.BytesIO(raw_preview))
                    pil_preview.load()
                    preview_tuple = ("PNG", pil_preview, max(pil_preview.width, pil_preview.height))
                    last_preview_key = preview_key
                except Exception:
                    preview_tuple = None

        if preview_tuple is not None:
            step_val = completed if completed is not None else int(preview_obj.get("step") or 0)
            total_val = total if total else int(preview_obj.get("total_steps") or max(pbar.total, 1))
            pbar.update_absolute(int(step_val), int(total_val), preview=preview_tuple)
        elif completed is not None and total:
            pbar.update_absolute(int(completed), int(total))

        if status == "completed":
            result = job.get("result")
            if not isinstance(result, dict):
                raise RuntimeError(f"sd-server job {job_id} completed without a result payload")
            return result

        if status == "failed":
            err = job.get("error") or {}
            code = err.get("code", "generation_failed")
            msg = err.get("message", "unknown error")
            raise RuntimeError(f"sd-server job {job_id} failed ({code}): {msg}")

        if status == "cancelled":
            err = job.get("error") or {}
            msg = err.get("message", "job cancelled")
            raise RuntimeError(f"sd-server job {job_id} cancelled: {msg}")

        time.sleep(poll_interval)


def _build_sample_params(
    sampler: str,
    scheduler: str,
    steps: int,
    cfg_scale: float,
    flow_shift: float,
    distilled_guidance: float | None = None,
) -> dict[str, Any]:
    """Build the native sdcpp sample_params object, omitting sentinel defaults."""
    guidance: dict[str, Any] = {"txt_cfg": float(cfg_scale)}
    if distilled_guidance is not None and distilled_guidance >= 0.0:
        guidance["distilled_guidance"] = float(distilled_guidance)

    sample_params: dict[str, Any] = {"guidance": guidance}
    if sampler and sampler != "default":
        sample_params["sample_method"] = sampler
    if scheduler and scheduler != "default":
        sample_params["scheduler"] = scheduler
    if steps > 0:
        sample_params["sample_steps"] = int(steps)
    if flow_shift >= 0.0:
        sample_params["flow_shift"] = float(flow_shift)
    return sample_params


class SDServerImageGen:
    """Generate images via stable-diffusion.cpp sd-server (/sdcpp/v1/img_gen)."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "server_url": ("STRING", {"default": "http://127.0.0.1:1234", "multiline": False}),
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "negative_prompt": ("STRING", {"default": "", "multiline": True}),
                "width": ("INT", {"default": 1024, "min": 64, "max": 8192, "step": 8}),
                "height": ("INT", {"default": 1024, "min": 64, "max": 8192, "step": 8}),
                "steps": ("INT", {"default": 20, "min": 0, "max": 200, "step": 1}),
                "cfg_scale": ("FLOAT", {"default": 7.0, "min": 0.0, "max": 50.0, "step": 0.1}),
                "seed": ("INT", {"default": -1, "min": -1, "max": 0x7FFFFFFFFFFFFFFF}),
                "batch_count": ("INT", {"default": 1, "min": 1, "max": 8, "step": 1}),
                "sampler": (SAMPLERS, {"default": "default"}),
                "scheduler": (SCHEDULERS, {"default": "default"}),
            },
            "optional": {
                "init_image": ("IMAGE",),
                "mask_image": ("MASK",),
                "ref_images": ("IMAGE",),
                "control_image": ("IMAGE",),
                "strength": ("FLOAT", {"default": 0.75, "min": 0.0, "max": 1.0, "step": 0.01}),
                "distilled_guidance": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 50.0, "step": 0.1}),
                "flow_shift": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 20.0, "step": 0.1}),
                "preview": (PREVIEW_MODES, {"default": "none"}),
                "api_key": ("STRING", {"default": "", "multiline": False}),
                "extra_json": ("STRING", {"default": "", "multiline": True}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "generate"
    CATEGORY = "sd.cpp"

    @classmethod
    def IS_CHANGED(cls, seed: int = -1, **kwargs: Any) -> float | None:
        if seed == -1:
            return float("nan")
        return None

    def generate(
        self,
        server_url: str,
        prompt: str,
        negative_prompt: str,
        width: int,
        height: int,
        steps: int,
        cfg_scale: float,
        seed: int,
        batch_count: int,
        sampler: str,
        scheduler: str,
        init_image: torch.Tensor | None = None,
        mask_image: torch.Tensor | None = None,
        ref_images: torch.Tensor | None = None,
        control_image: torch.Tensor | None = None,
        strength: float = 0.75,
        distilled_guidance: float = -1.0,
        flow_shift: float = -1.0,
        preview: str = "none",
        api_key: str = "",
        extra_json: str = "",
    ) -> tuple[torch.Tensor]:
        base_url = _normalize_base_url(server_url)
        payload: dict[str, Any] = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "width": int(width),
            "height": int(height),
            "strength": float(strength),
            "seed": int(seed),
            "batch_count": int(batch_count),
            "preview": preview,
            "output_format": "png",
            "sample_params": _build_sample_params(
                sampler=sampler,
                scheduler=scheduler,
                steps=steps,
                cfg_scale=cfg_scale,
                flow_shift=flow_shift,
                distilled_guidance=distilled_guidance,
            ),
        }

        if init_image is not None:
            payload["init_image"] = _encode_image_tensor(init_image, keep_alpha=True)[0]
        if mask_image is not None:
            payload["mask_image"] = _encode_mask_tensor(mask_image)
        if ref_images is not None:
            payload["ref_images"] = _encode_image_tensor(ref_images, keep_alpha=True)
        if control_image is not None:
            payload["control_image"] = _encode_image_tensor(control_image, keep_alpha=False)[0]

        overrides = _parse_extra_json(extra_json)
        if overrides:
            payload = _deep_merge(payload, overrides)

        result = _submit_and_poll_job(base_url, "/sdcpp/v1/img_gen", payload, api_key=api_key)
        images_tensor = _decode_images_b64(result.get("images") or [])
        return (images_tensor,)


class SDServerVideoGen:
    """Generate videos via stable-diffusion.cpp sd-server (/sdcpp/v1/vid_gen)."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "server_url": ("STRING", {"default": "http://127.0.0.1:1234", "multiline": False}),
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "negative_prompt": ("STRING", {"default": "", "multiline": True}),
                "width": ("INT", {"default": 832, "min": 64, "max": 4096, "step": 8}),
                "height": ("INT", {"default": 480, "min": 64, "max": 4096, "step": 8}),
                "video_frames": ("INT", {"default": 33, "min": 1, "max": 1024, "step": 1}),
                "fps": ("INT", {"default": 16, "min": 1, "max": 120, "step": 1}),
                "steps": ("INT", {"default": 20, "min": 0, "max": 200, "step": 1}),
                "cfg_scale": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 50.0, "step": 0.1}),
                "seed": ("INT", {"default": -1, "min": -1, "max": 0x7FFFFFFFFFFFFFFF}),
                "sampler": (SAMPLERS, {"default": "default"}),
                "scheduler": (SCHEDULERS, {"default": "default"}),
            },
            "optional": {
                "init_image": ("IMAGE",),
                "end_image": ("IMAGE",),
                "ref_images": ("IMAGE",),
                "ref_video": ("IMAGE",),
                "ref_video_audio": ("AUDIO",),
                "ref_audio": ("AUDIO",),
                "control_frames": ("IMAGE",),
                "strength": ("FLOAT", {"default": 0.75, "min": 0.0, "max": 1.0, "step": 0.01}),
                "flow_shift": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 20.0, "step": 0.1}),
                "high_noise_steps": ("INT", {"default": -1, "min": -1, "max": 200, "step": 1}),
                "moe_boundary": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 1.0, "step": 0.01}),
                "preview": (PREVIEW_MODES, {"default": "none"}),
                "api_key": ("STRING", {"default": "", "multiline": False}),
                "extra_json": ("STRING", {"default": "", "multiline": True}),
            },
        }

    RETURN_TYPES = ("IMAGE", "FLOAT", "AUDIO")
    RETURN_NAMES = ("images", "fps", "audio")
    FUNCTION = "generate"
    CATEGORY = "sd.cpp"

    @classmethod
    def IS_CHANGED(cls, seed: int = -1, **kwargs: Any) -> float | None:
        if seed == -1:
            return float("nan")
        return None

    def generate(
        self,
        server_url: str,
        prompt: str,
        negative_prompt: str,
        width: int,
        height: int,
        video_frames: int,
        fps: int,
        steps: int,
        cfg_scale: float,
        seed: int,
        sampler: str,
        scheduler: str,
        init_image: torch.Tensor | None = None,
        end_image: torch.Tensor | None = None,
        ref_images: torch.Tensor | None = None,
        ref_video: torch.Tensor | None = None,
        ref_video_audio: dict[str, Any] | None = None,
        ref_audio: dict[str, Any] | None = None,
        control_frames: torch.Tensor | None = None,
        strength: float = 0.75,
        flow_shift: float = -1.0,
        high_noise_steps: int = -1,
        moe_boundary: float = -1.0,
        preview: str = "none",
        api_key: str = "",
        extra_json: str = "",
    ) -> tuple[torch.Tensor, float, dict[str, Any] | None]:
        base_url = _normalize_base_url(server_url)
        payload: dict[str, Any] = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "width": int(width),
            "height": int(height),
            "video_frames": int(video_frames),
            "fps": int(fps),
            "strength": float(strength),
            "seed": int(seed),
            "preview": preview,
            "sample_params": _build_sample_params(
                sampler=sampler,
                scheduler=scheduler,
                steps=steps,
                cfg_scale=cfg_scale,
                flow_shift=flow_shift,
            ),
        }

        if high_noise_steps >= 0:
            payload["high_noise_sample_params"] = {"sample_steps": int(high_noise_steps)}
        if moe_boundary >= 0.0:
            payload["moe_boundary"] = float(moe_boundary)

        if init_image is not None:
            payload["init_image"] = _encode_image_tensor(init_image, keep_alpha=False)[0]
        if end_image is not None:
            payload["end_image"] = _encode_image_tensor(end_image, keep_alpha=False)[0]
        if ref_images is not None:
            payload["ref_images"] = _encode_image_tensor(ref_images, keep_alpha=True)
        if ref_video is not None:
            payload["ref_videos"] = [_encode_image_tensor(ref_video, keep_alpha=False)]
        if ref_video_audio is not None:
            payload["ref_video_audios"] = [_encode_audio_dict(ref_video_audio)]
        if ref_audio is not None:
            payload["ref_audios"] = [_encode_audio_dict(ref_audio)]
        if control_frames is not None:
            payload["control_frames"] = _encode_image_tensor(control_frames, keep_alpha=False)

        overrides = _parse_extra_json(extra_json)
        if overrides:
            payload = _deep_merge(payload, overrides)

        result = _submit_and_poll_job(base_url, "/sdcpp/v1/vid_gen", payload, api_key=api_key)
        b64_data = result.get("b64_json")
        if not b64_data:
            raise RuntimeError("sd-server video result is missing 'b64_json'")

        output_format = str(result.get("output_format") or "")
        frames_tensor, audio = _decode_video_b64(b64_data, output_format=output_format)
        actual_fps = float(result.get("fps", fps))
        return (frames_tensor, actual_fps, audio)


SD_SERVER_NODE_CLASS_MAPPINGS = {
    "SDServerImageGen": SDServerImageGen,
    "SDServerVideoGen": SDServerVideoGen,
}

SD_SERVER_NODE_DISPLAY_NAME_MAPPINGS = {
    "SDServerImageGen": "SD.cpp Server Image Gen",
    "SDServerVideoGen": "SD.cpp Server Video Gen",
}
