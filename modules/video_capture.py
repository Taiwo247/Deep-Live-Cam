import cv2
import numpy as np
import sys
import time
from typing import Optional, Tuple, Callable
import platform
import threading

# Only import Windows-specific library if on Windows
if platform.system() == "Windows":
    from pygrabber.dshow_graph import FilterGraph


class VideoCapturer:
    def __init__(self, device_index: int):
        self.device_index = device_index
        self.frame_callback = None
        self._current_frame = None
        self._frame_ready = threading.Event()
        self.is_running = False
        self.cap = None
        # Actual values reported by the camera after configuration
        self.actual_width: int = 0
        self.actual_height: int = 0
        self.actual_fps: float = 0.0

        # Initialize Windows-specific components if on Windows
        if platform.system() == "Windows":
            self.graph = FilterGraph()
            # Verify device exists
            devices = self.graph.get_input_devices()
            if self.device_index >= len(devices):
                raise ValueError(
                    f"Invalid device index {device_index}. Available devices: {len(devices)}"
                )

    def _open_cap_windows(self, width: int, height: int, fps: int,
                          use_mjpg: bool, unconstrained: bool = False) -> bool:
        """Open a DirectShow/MSMF capture.

        unconstrained=True: no format, resolution, or fps hints — used for
        virtual cameras (Camo, DroidCam, OBS) that deliver their own native
        format and choke when DSHOW forces an unsupported resolution/codec.
        """
        if unconstrained:
            for dev_id, backend in (
                (self.device_index, cv2.CAP_DSHOW),
                (self.device_index, cv2.CAP_MSMF),
            ):
                try:
                    self.cap = cv2.VideoCapture(dev_id, backend)
                    if self.cap.isOpened():
                        return True
                    self.cap.release()
                except Exception:
                    continue
            return False

        open_params = [
            cv2.CAP_PROP_FRAME_WIDTH, width,
            cv2.CAP_PROP_FRAME_HEIGHT, height,
            cv2.CAP_PROP_FPS, fps,
        ]
        if use_mjpg:
            mjpg = cv2.VideoWriter_fourcc(*'MJPG')
            open_params = [cv2.CAP_PROP_FOURCC, mjpg] + open_params

        for dev_id, backend in (
            (self.device_index, cv2.CAP_DSHOW),
            (self.device_index, cv2.CAP_MSMF),
            (self.device_index, cv2.CAP_ANY),
        ):
            try:
                self.cap = cv2.VideoCapture(dev_id, backend, open_params)
                if self.cap.isOpened():
                    return True
                self.cap.release()
            except Exception:
                continue
        return False

    def start(self, width: int = 960, height: int = 540, fps: int = 60) -> bool:
        """Initialize and start video capture.

        On Windows, tries MJPG first (best for hardware webcams).
        If the quick fps probe shows < 10fps (common with virtual cameras like
        Camo, DroidCam, OBS virtual cam that don't support MJPG hardware
        encoding), retries without MJPG so the camera uses its native format.
        """
        try:
            if platform.system() == "Windows":
                # Try MJPG first — best for real hardware webcams.
                if not self._open_cap_windows(width, height, fps, use_mjpg=True):
                    raise RuntimeError("Failed to open camera")

                self.actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                self.actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                reported_fps = self.cap.get(cv2.CAP_PROP_FPS)

                # Quick probe: 2-frame warmup + 5 frames timed, 4s timeout.
                # Avoids 40-second waits when a virtual camera delivers 1fps
                # with MJPG (it can't hardware-encode MJPG, so it's slow).
                quick_fps = self._measure_fps(warmup=2, sample=5,
                                              fallback=reported_fps or fps,
                                              timeout=4.0)

                if quick_fps < 10:
                    print(f"[VideoCapturer] MJPG fps too low ({quick_fps:.1f}), "
                          "retrying unconstrained (virtual camera mode — Camo/DroidCam/OBS)...")
                    self.cap.release()
                    self.cap = None

                    # No format/resolution/fps hints: let the virtual camera
                    # deliver its native output. Requesting 640x360 MJPG from
                    # Camo causes DSHOW to do slow software conversion → 1fps.
                    if not self._open_cap_windows(width, height, fps,
                                                  use_mjpg=False, unconstrained=True):
                        raise RuntimeError("Failed to open camera in virtual-camera mode")

                    self.actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    self.actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    reported_fps = self.cap.get(cv2.CAP_PROP_FPS)

                self.actual_fps = self._measure_fps(warmup=5, sample=20,
                                                    fallback=reported_fps or fps,
                                                    timeout=8.0)
            else:
                # Unix-like systems (Linux/Mac) capture method
                self.cap = cv2.VideoCapture(self.device_index)

                if not self.cap or not self.cap.isOpened():
                    raise RuntimeError("Failed to open camera")

                self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                self.cap.set(cv2.CAP_PROP_FPS, fps)

                self.actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                self.actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                reported_fps = self.cap.get(cv2.CAP_PROP_FPS)
                self.actual_fps = self._measure_fps(warmup=5, sample=20,
                                                    fallback=reported_fps or fps,
                                                    timeout=8.0)

            print(f"[VideoCapturer] {self.actual_width}x{self.actual_height} "
                  f"@ {self.actual_fps:.1f}fps (reported={reported_fps:.0f})",
                  flush=True)

            self.is_running = True
            return True

        except Exception as e:
            print(f"Failed to start capture: {str(e)}")
            if self.cap:
                self.cap.release()
            return False

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read a frame from the camera"""
        if not self.is_running or self.cap is None:
            return False, None

        ret, frame = self.cap.read()
        if ret:
            self._current_frame = frame
            if self.frame_callback:
                self.frame_callback(frame)
            return True, frame
        return False, None

    def release(self) -> None:
        """Stop capture and release resources"""
        if self.is_running and self.cap is not None:
            self.cap.release()
            self.is_running = False
            self.cap = None
        elif self.cap is not None:
            self.cap.release()
            self.cap = None

    def _measure_fps(self, warmup: int = 10, sample: int = 30,
                     fallback: float = 30.0, timeout: float = None) -> float:
        """Read warmup+sample frames and return measured FPS.

        timeout caps total wall time so a 1fps camera doesn't stall startup
        for 40 seconds. Returns a partial measurement if the timeout fires
        mid-sample, or fallback if fewer than 2 frames are captured.
        """
        try:
            t_start = time.perf_counter()
            for _ in range(warmup):
                if timeout and time.perf_counter() - t_start > timeout:
                    return fallback
                self.cap.read()
            t0 = time.perf_counter()
            count = 0
            for _ in range(sample):
                if timeout and time.perf_counter() - t0 > timeout:
                    break
                ret, _ = self.cap.read()
                if not ret:
                    return fallback
                count += 1
            elapsed = time.perf_counter() - t0
            if elapsed <= 0 or count < 2:
                return fallback
            return count / elapsed
        except Exception:
            return fallback

    def set_frame_callback(self, callback: Callable[[np.ndarray], None]) -> None:
        """Set callback for frame processing"""
        self.frame_callback = callback
