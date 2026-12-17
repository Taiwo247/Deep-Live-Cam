import base64
import io
import os
import threading
import json
import cv2
import numpy as np
from PIL import Image
from typing import Any, List, Optional

import modules.globals
import modules.processors.frame.core
from modules.core import update_status
from modules.face_analyser import get_one_face
from modules.processors.frame.face_masking import create_face_mask
from modules.typing import Frame, Face
from modules.utilities import is_image, is_video

try:
    import requests
except ImportError:
    requests = None

NAME = "DLC.STABLE-DIFFUSION-API"
DEFAULT_HUGGINGFACE_URL = "https://api-inference.huggingface.co/models"

SESSION = None
SESSION_LOCK = threading.Lock()


def pre_check() -> bool:
    if requests is None:
        update_status(
            f"{NAME}: Missing dependency requests. Install requests in your environment.",
            NAME,
        )
        return False
    return True


def pre_start() -> bool:
    if not is_image(modules.globals.target_path) and not is_video(
        modules.globals.target_path
    ):
        update_status("Select an image or video for target path.", NAME)
        return False
    if not modules.globals.sd_api_url and not os.environ.get("SD_API_URL"):
        update_status(
            f"{NAME}: No API endpoint configured. Set --sd-api-url or SD_API_URL.",
            NAME,
        )
        return False
    return True


def _get_session() -> Any:
    global SESSION
    if SESSION is None:
        with SESSION_LOCK:
            if SESSION is None:
                SESSION = requests.Session()
    return SESSION


def _encode_image(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def _get_api_url() -> str:
    if modules.globals.sd_api_url:
        return modules.globals.sd_api_url
    hf_token = modules.globals.sd_api_token or os.environ.get("HUGGINGFACE_API_TOKEN")
    if hf_token:
        model_id = modules.globals.sd_model_id or "runwayml/stable-diffusion-inpainting"
        return f"{DEFAULT_HUGGINGFACE_URL}/{model_id}"
    raise RuntimeError("No API URL or Hugging Face token configured.")


def _get_headers() -> dict[str, str]:
    headers = {"Accept": "application/json"}
    token = modules.globals.sd_api_token or os.environ.get("SD_API_TOKEN") or os.environ.get("HUGGINGFACE_API_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _resize_image(image: Image.Image) -> Image.Image:
    max_size = 768 if modules.globals.sd_profile == "inference" else 512
    width, height = image.size
    if width <= 0 or height <= 0:
        return image
    scale = min(max_size / width, max_size / height, 1.0)
    target_width = max(8, int((width * scale) // 8) * 8)
    target_height = max(8, int((height * scale) // 8) * 8)
    if target_width == width and target_height == height:
        return image
    return image.resize((target_width, target_height), Image.LANCZOS)


def _build_mask(frame: Frame, target_face: Optional[Face]) -> np.ndarray:
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    if target_face is not None:
        face_mask = create_face_mask(target_face, frame)
        if face_mask is not None and face_mask.size:
            mask = np.maximum(mask, face_mask)
    if mask.max() == 0:
        h, w = frame.shape[:2]
        mask = np.ones((h, w), dtype=np.uint8) * 255
    else:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
        mask = cv2.dilate(mask, kernel, iterations=2)
        mask = cv2.GaussianBlur(mask, (31, 31), 0)
    return mask


def _prepare_frame(frame: Frame) -> Image.Image:
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return _resize_image(Image.fromarray(rgb_frame))


def _sd_image_to_frame(image: Image.Image) -> Frame:
    result = np.asarray(image)
    if result.ndim == 2:
        result = np.stack([result] * 3, axis=-1)
    return cv2.cvtColor(result.astype(np.uint8), cv2.COLOR_RGB2BGR)


def _call_api(prompt: str, image: Image.Image, mask: Optional[Image.Image]) -> Optional[Image.Image]:
    api_url = _get_api_url()
    headers = _get_headers()
    session = _get_session()
    image_b64 = _encode_image(image)
    mask_b64 = _encode_image(mask) if mask is not None else None

    payload = {
        "prompt": prompt,
        "image": image_b64,
        "mask": mask_b64,
        "strength": modules.globals.sd_strength,
        "num_inference_steps": modules.globals.sd_num_inference_steps,
        "guidance_scale": modules.globals.sd_guidance_scale,
    }

    try:
        if "api-inference.huggingface.co" in api_url:
            image_buffer = io.BytesIO()
            image.save(image_buffer, format="PNG")
            image_buffer.seek(0)
            files = {
                "image": ("image.png", image_buffer, "image/png"),
            }
            if mask is not None:
                mask_buffer = io.BytesIO()
                mask.save(mask_buffer, format="PNG")
                mask_buffer.seek(0)
                files["mask"] = ("mask.png", mask_buffer, "image/png")
            response = session.post(
                api_url,
                headers=headers,
                data={"inputs": prompt},
                files=files,
                timeout=300,
            )
        else:
            response = session.post(
                api_url,
                headers={**headers, "Content-Type": "application/json"},
                json=payload,
                timeout=300,
            )
        response.raise_for_status()
    except Exception as exc:
        print(f"{NAME}: API request failed: {exc}")
        return None

    if response.headers.get("Content-Type", "").startswith("application/json"):
        data = response.json()
        image_data = None
        if isinstance(data, dict):
            image_data = data.get("image") or data.get("images")
            if isinstance(image_data, list):
                image_data = image_data[0] if image_data else None
        if image_data is None:
            print(f"{NAME}: API did not return an image: {data}")
            return None
        if isinstance(image_data, str):
            image_bytes = base64.b64decode(image_data)
            return Image.open(io.BytesIO(image_bytes)).convert("RGB")
        return None

    return Image.open(io.BytesIO(response.content)).convert("RGB")


def process_frame(source_face: Face | None, temp_frame: Frame, detected_faces=None) -> Frame:
    prompt = modules.globals.sd_prompt or "A high quality portrait of a person"
    if modules.globals.source_path and is_image(modules.globals.source_path):
        prompt = f"{prompt}. The person resembles the source image."

    image = _prepare_frame(temp_frame)
    target_face = get_one_face(temp_frame)
    mask = _build_mask(temp_frame, target_face)
    mask_image = Image.fromarray(mask).convert("L")
    result = _call_api(prompt, image, mask_image)
    if result is None:
        return temp_frame
    return _sd_image_to_frame(result)


def process_frames(source_path: str | None, temp_frame_paths: List[str], progress: Any = None) -> None:
    for temp_frame_path in temp_frame_paths:
        if not os.path.exists(temp_frame_path):
            print(f"{NAME}: Warning: Frame path not found {temp_frame_path}, skipping.")
            if progress:
                progress.update(1)
            continue

        temp_frame = cv2.imread(temp_frame_path)
        if temp_frame is None:
            print(f"{NAME}: Warning: Failed to read frame {temp_frame_path}, skipping.")
            if progress:
                progress.update(1)
            continue

        result_frame = process_frame(None, temp_frame)
        cv2.imwrite(temp_frame_path, result_frame)
        if progress:
            progress.update(1)


def process_image(source_path: str | None, target_path: str, output_path: str) -> None:
    target_frame = cv2.imread(target_path)
    if target_frame is None:
        print(f"{NAME}: Error: Failed to read target image {target_path}")
        return
    result_frame = process_frame(None, target_frame)
    cv2.imwrite(output_path, result_frame)
    print(f"{NAME}: SD API image saved to {output_path}")


def process_video(source_path: str | None, temp_frame_paths: List[str]) -> None:
    modules.processors.frame.core.process_video(source_path, temp_frame_paths, process_frames)
