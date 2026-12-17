from typing import Any, List, Optional, Tuple
import io
import os
import threading
import cv2
import numpy as np
from PIL import Image

import modules.globals
import modules.processors.frame.core
from modules.core import update_status
from modules.face_analyser import get_one_face
from modules.processors.frame.face_masking import create_face_mask
from modules.typing import Frame, Face
from modules.utilities import is_image, is_video

NAME = "DLC.STABLE-DIFFUSION"
MODEL_ID = "runwayml/stable-diffusion-v1-5"
CONTROLNET_ID = "lllyasviel/sd-controlnet-openpose"

PIPELINE = None
PIPELINE_LOCK = threading.Lock()
POSE_MODEL = None
POSE_MODEL_LOCK = threading.Lock()
SEGMENTATION_MODEL = None
SEGMENTATION_MODEL_LOCK = threading.Lock()


def pre_check() -> bool:
    try:
        import torch  # noqa: F401
        from diffusers import StableDiffusionControlNetImg2ImgPipeline  # noqa: F401
        from diffusers import ControlNetModel  # noqa: F401
        import mediapipe  # noqa: F401
    except ImportError as exc:
        update_status(
            f"{NAME}: Missing dependency {getattr(exc, 'name', exc)}. "
            "Install torch, diffusers, transformers, accelerate, safetensors, mediapipe.",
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
    return True


def _resize_image(input_image: Image.Image) -> Image.Image:
    max_size = 768 if modules.globals.sd_profile == "inference" else 512
    width, height = input_image.size
    if width <= 0 or height <= 0:
        return input_image

    scale = min(max_size / width, max_size / height, 1.0)
    target_width = max(8, int((width * scale) // 8) * 8)
    target_height = max(8, int((height * scale) // 8) * 8)
    if target_width == width and target_height == height:
        return input_image
    return input_image.resize((target_width, target_height), Image.LANCZOS)


def _get_device_and_dtype() -> Tuple[str, Any]:
    import torch

    if torch.cuda.is_available():
        return "cuda", torch.float16
    return "cpu", torch.float32


def _get_pose_model() -> Any:
    global POSE_MODEL
    import mediapipe as mp

    if POSE_MODEL is None:
        with POSE_MODEL_LOCK:
            if POSE_MODEL is None:
                POSE_MODEL = mp.solutions.pose.Pose(
                    static_image_mode=True,
                    model_complexity=1,
                    min_detection_confidence=0.4,
                    min_tracking_confidence=0.4,
                )
    return POSE_MODEL


def _get_segmentation_model() -> Any:
    global SEGMENTATION_MODEL
    import mediapipe as mp

    if SEGMENTATION_MODEL is None:
        with SEGMENTATION_MODEL_LOCK:
            if SEGMENTATION_MODEL is None:
                SEGMENTATION_MODEL = mp.solutions.selfie_segmentation.SelfieSegmentation(
                    model_selection=1
                )
    return SEGMENTATION_MODEL


def _build_pose_image(frame: Frame) -> Image.Image:
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pose_model = _get_pose_model()
    results = pose_model.process(rgb_frame)
    canvas = np.zeros_like(frame)

    if not results.pose_landmarks:
        return Image.fromarray(canvas)

    import mediapipe as mp
    h, w = frame.shape[:2]
    for connection in mp.solutions.pose.POSE_CONNECTIONS:
        start = results.pose_landmarks.landmark[connection[0]]
        end = results.pose_landmarks.landmark[connection[1]]
        if start.visibility < 0.3 or end.visibility < 0.3:
            continue
        start_xy = (int(start.x * w), int(start.y * h))
        end_xy = (int(end.x * w), int(end.y * h))
        cv2.line(canvas, start_xy, end_xy, (255, 255, 255), 4, lineType=cv2.LINE_AA)

    for landmark in results.pose_landmarks.landmark:
        if landmark.visibility < 0.3:
            continue
        x = int(landmark.x * w)
        y = int(landmark.y * h)
        cv2.circle(canvas, (x, y), 5, (255, 255, 255), -1, lineType=cv2.LINE_AA)

    return Image.fromarray(canvas)


def _build_person_mask(frame: Frame, target_face: Optional[Face]) -> np.ndarray:
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    segmenter = _get_segmentation_model()
    results = segmenter.process(rgb_frame)
    if results.segmentation_mask is None:
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    else:
        mask = (results.segmentation_mask > 0.35).astype(np.uint8) * 255

    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8), iterations=2)
    mask = cv2.GaussianBlur(mask, (31, 31), 0)

    if target_face is not None:
        face_mask = create_face_mask(target_face, frame)
        if face_mask is not None and face_mask.size:
            mask = np.maximum(mask, face_mask)

    if mask.max() > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
        mask = cv2.dilate(mask, kernel, iterations=2)
        mask = cv2.GaussianBlur(mask, (41, 41), 0)

    return mask


def _build_inputs(frame: Frame) -> Tuple[Image.Image, Optional[Image.Image], Optional[Image.Image]]:
    image = _prepare_frame(frame)
    face = get_one_face(frame)
    mask = _build_person_mask(frame, face)
    mask_image = Image.fromarray(mask).convert("L") if mask.max() > 0 else None
    control_image = _build_pose_image(frame)
    return image, mask_image, control_image


def _build_pipeline() -> Any:
    global PIPELINE

    with PIPELINE_LOCK:
        if PIPELINE is not None:
            return PIPELINE

        import torch
        from diffusers import ControlNetModel
        from diffusers import StableDiffusionControlNetImg2ImgPipeline

        model_id = modules.globals.sd_model_id or MODEL_ID
        device, torch_dtype = _get_device_and_dtype()
        update_status(
            f"{NAME}: Loading local SD model {model_id} on {device} with ControlNet.",
            NAME,
        )

        controlnet = ControlNetModel.from_pretrained(
            CONTROLNET_ID,
            torch_dtype=torch_dtype,
        )

        try:
            PIPELINE = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
                model_id,
                controlnet=controlnet,
                torch_dtype=torch_dtype,
                safety_checker=None,
            )
        except Exception as exc:
            raise RuntimeError(f"{NAME}: Failed to load local SD model: {exc}")

        PIPELINE.to(device)
        PIPELINE.enable_attention_slicing()

        if modules.globals.sd_profile == "mid_memory_fine_tuning":
            try:
                PIPELINE.enable_xformers_memory_efficient_attention()
            except Exception:
                pass
            try:
                PIPELINE.enable_vae_tiling()
            except Exception:
                pass
            try:
                PIPELINE.enable_sequential_cpu_offload()
            except Exception:
                pass

        return PIPELINE


def _prepare_frame(frame: Frame) -> Image.Image:
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb_frame)
    return _resize_image(pil_image)


def _sd_image_to_frame(image: Image.Image) -> Frame:
    result = np.asarray(image)
    if result.ndim == 2:
        result = np.stack([result] * 3, axis=-1)
    if result.dtype != np.uint8:
        result = result.astype(np.uint8)
    return cv2.cvtColor(result, cv2.COLOR_RGB2BGR)


def get_pipeline() -> Any:
    global PIPELINE
    if PIPELINE is None:
        PIPELINE = _build_pipeline()
    return PIPELINE


def process_frame(source_face: Face | None, temp_frame: Frame, detected_faces=None) -> Frame:
    try:
        pipe = get_pipeline()
        image, mask_image, control_image = _build_inputs(temp_frame)
        prompt = modules.globals.sd_prompt or "A high quality portrait of a person"
        if modules.globals.source_path and is_image(modules.globals.source_path):
            prompt = f"{prompt}. The person should resemble the source image."

        strength = max(0.2, min(0.85, modules.globals.sd_strength))
        num_steps = max(1, min(100, modules.globals.sd_num_inference_steps))
        guidance_scale = max(1.0, min(20.0, modules.globals.sd_guidance_scale))

        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        generator = torch.Generator(device=device).manual_seed(42)

        result = pipe(
            prompt=prompt,
            image=image,
            mask_image=mask_image,
            control_image=control_image,
            strength=strength,
            num_inference_steps=num_steps,
            guidance_scale=guidance_scale,
            generator=generator,
        )

        if not result or not getattr(result, "images", None):
            return temp_frame
        return _sd_image_to_frame(result.images[0])
    except Exception as exc:
        print(f"{NAME}: Error during Stable Diffusion inference: {exc}")
        return temp_frame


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
    print(f"{NAME}: SD image saved to {output_path}")


def process_video(source_path: str | None, temp_frame_paths: List[str]) -> None:
    modules.processors.frame.core.process_video(source_path, temp_frame_paths, process_frames)
