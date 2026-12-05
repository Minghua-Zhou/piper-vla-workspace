from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Optional, Tuple

from client_piper.config import CameraSpec


@dataclass
class DualCameraFrame:
    exterior_rgb: Any
    wrist_rgb: Any
    wrist_depth_m: Optional[Any]
    timestamp_s: float


class CameraRig(ABC):
    @abstractmethod
    def start(self) -> None:
        ...

    @abstractmethod
    def capture(self) -> DualCameraFrame:
        ...

    @abstractmethod
    def stop(self) -> None:
        ...


class MockCameraRig(CameraRig):
    """Zero-dependency synthetic camera rig for Mac local testing."""

    def __init__(self, exterior_cfg: CameraSpec, wrist_cfg: CameraSpec) -> None:
        self.exterior_cfg = exterior_cfg
        self.wrist_cfg = wrist_cfg
        self._started = False
        self._frame_idx = 0

    def start(self) -> None:
        self._started = True

    def capture(self) -> DualCameraFrame:
        if not self._started:
            raise RuntimeError("MockCameraRig must be started before capture().")
        self._frame_idx += 1
        h_e, w_e = self.exterior_cfg.policy_size
        h_w, w_w = self.wrist_cfg.policy_size
        return DualCameraFrame(
            exterior_rgb={"mock_image": True, "camera": self.exterior_cfg.name, "shape": (h_e, w_e, 3), "frame": self._frame_idx},
            wrist_rgb={"mock_image": True, "camera": self.wrist_cfg.name, "shape": (h_w, w_w, 3), "frame": self._frame_idx},
            wrist_depth_m={"mock_depth": True, "camera": self.wrist_cfg.name, "range_m": (0.07, 0.50), "frame": self._frame_idx},
            timestamp_s=time.monotonic(),
        )

    def stop(self) -> None:
        self._started = False


class RealDualCameraRig(CameraRig):
    """Linux hardware rig: eMeet C960 (OpenCV V4L2 RGB) + Intel RealSense D405 (aligned RGB-D)."""

    def __init__(self, exterior_cfg: CameraSpec, wrist_cfg: CameraSpec) -> None:
        self.exterior_cfg = exterior_cfg
        self.wrist_cfg = wrist_cfg
        self._cap: Any = None
        self._rs_pipeline: Any = None
        self._rs_align: Any = None
        self._depth_scale: float = 0.001

    def start(self) -> None:
        try:
            import cv2  # type: ignore
            import pyrealsense2 as rs  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Real camera mode requires opencv-python and pyrealsense2 on Linux:\n"
                '  pip install -e ".[client-linux]"'
            ) from exc

        # 1. Start eMeet C960 via OpenCV
        cap = cv2.VideoCapture(self.exterior_cfg.device)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open exterior camera: {self.exterior_cfg.device}")
        if self.exterior_cfg.fourcc:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.exterior_cfg.fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.exterior_cfg.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.exterior_cfg.height)
        cap.set(cv2.CAP_PROP_FPS, self.exterior_cfg.fps)
        self._cap = cap

        # 2. Start Intel RealSense D405 (RGB + aligned short-range Depth)
        pipeline = rs.pipeline()
        rs_cfg = rs.config()
        if self.wrist_cfg.serial_number:
            rs_cfg.enable_device(self.wrist_cfg.serial_number)
        rs_cfg.enable_stream(
            rs.stream.color,
            self.wrist_cfg.width,
            self.wrist_cfg.height,
            rs.format.rgb8,
            self.wrist_cfg.fps,
        )
        if self.wrist_cfg.enable_depth:
            rs_cfg.enable_stream(
                rs.stream.depth,
                self.wrist_cfg.width,
                self.wrist_cfg.height,
                rs.format.z16,
                self.wrist_cfg.fps,
            )
        profile = pipeline.start(rs_cfg)
        if self.wrist_cfg.enable_depth:
            depth_sensor = profile.get_device().first_depth_sensor()
            self._depth_scale = float(depth_sensor.get_depth_scale())
            self._rs_align = rs.align(rs.stream.color)
        self._rs_pipeline = pipeline

    @staticmethod
    def _resize_rgb(img: Any, size_hw: Tuple[int, int]) -> Any:
        import cv2  # type: ignore

        h, w = size_hw
        if img.shape[0] == h and img.shape[1] == w:
            return img
        return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)

    def capture(self) -> DualCameraFrame:
        import cv2  # type: ignore
        import numpy as np  # type: ignore

        ok, bgr = self._cap.read()
        if not ok or bgr is None:
            raise RuntimeError("Failed to read frame from exterior camera (eMeet C960).")
        ext_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        ext_rgb = self._resize_rgb(ext_rgb, self.exterior_cfg.policy_size)

        frames = self._rs_pipeline.wait_for_frames(timeout_ms=2000)
        if self._rs_align is not None:
            frames = self._rs_align.process(frames)

        color_frame = frames.get_color_frame()
        if not color_frame:
            raise RuntimeError("Failed to read RGB frame from RealSense D405.")
        wrist_rgb = np.asanyarray(color_frame.get_data())
        wrist_rgb = self._resize_rgb(wrist_rgb, self.wrist_cfg.policy_size)

        depth_m = None
        if self.wrist_cfg.enable_depth:
            depth_frame = frames.get_depth_frame()
            if depth_frame:
                depth_m = np.asanyarray(depth_frame.get_data()).astype(np.float32) * self._depth_scale

        return DualCameraFrame(
            exterior_rgb=ext_rgb,
            wrist_rgb=wrist_rgb,
            wrist_depth_m=depth_m,
            timestamp_s=time.monotonic(),
        )

    def stop(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        if self._rs_pipeline is not None:
            self._rs_pipeline.stop()
            self._rs_pipeline = None
