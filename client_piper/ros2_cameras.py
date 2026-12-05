"""ROS 2 Jazzy Dual-Camera Subscriber Rig (Zero USB Conflict with c960/D405 Launch Nodes).

在 Ubuntu + ROS 2 Jazzy 宿主机上，`c960.launch.py` (`usb_cam`) 与 `wrist_existing.launch.py`
(`realsense2_camera`) 已独占打开两路相机 USB 句柄。本模块直接订阅 ROS 2 `sensor_msgs/Image`
话题（不依赖 `cv_bridge`，纯 NumPy 解码，彻底避免 Ubuntu 24.04 Python 3.12 ABI 冲突）：
  - 全局相机 C960: `/global_cam/image_raw` -> `observation.images.global` (RGB uint8)
  - 腕部相机 D405: `/wrist_cam/color/image_raw` -> `observation.images.wrist` (RGB uint8)
  - 腕部深度流（项目 B 可选）: `/wrist_cam/aligned_depth_to_color/image_raw` -> float32 米制深度图
"""
from __future__ import annotations

import threading
import time
from typing import Any, Optional, Tuple

from client_piper.cameras import CameraRig, DualCameraFrame
from client_piper.config import CameraSpec


def decode_ros_image_msg(msg: Any) -> Any:
    """Decode a ROS 2 `sensor_msgs/msg/Image`-like object into an RGB uint8 or depth float32 NumPy array."""
    import numpy as np  # type: ignore

    height = int(msg.height)
    width = int(msg.width)
    encoding = str(msg.encoding).lower()
    raw_bytes = bytes(msg.data)

    if encoding in ("rgb8", "bgr8"):
        arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape((height, width, 3))
        return arr[:, :, ::-1].copy() if encoding == "bgr8" else arr.copy()
    if encoding in ("rgba8", "bgra8"):
        arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape((height, width, 4))
        rgb = arr[:, :, :3]
        return rgb[:, :, ::-1].copy() if encoding == "bgra8" else rgb.copy()
    if encoding in ("16uc1", "mono16"):
        depth_mm = np.frombuffer(raw_bytes, dtype=np.uint16).reshape((height, width))
        return depth_mm.astype(np.float32) * 0.001
    if encoding == "32fc1":
        return np.frombuffer(raw_bytes, dtype=np.float32).reshape((height, width)).copy()
    raise ValueError(f"Unsupported ROS 2 Image encoding: {msg.encoding!r}")


def resize_rgb_nearest_or_pil(img: Any, size_hw: Tuple[int, int]) -> Any:
    """Resize an HxWx3 RGB uint8 image without requiring OpenCV (uses PIL if available, else NumPy)."""
    import numpy as np  # type: ignore

    target_h, target_w = int(size_hw[0]), int(size_hw[1])
    if img.shape[0] == target_h and img.shape[1] == target_w:
        return img
    try:
        from PIL import Image  # type: ignore

        return np.asarray(
            Image.fromarray(img).resize((target_w, target_h), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )
    except ImportError:
        ys = np.linspace(0, img.shape[0] - 1, target_h).astype(np.int64)
        xs = np.linspace(0, img.shape[1] - 1, target_w).astype(np.int64)
        return img[ys][:, xs].copy()


class ROS2DualCameraRig(CameraRig):
    """Thread-safe ROS 2 Jazzy dual-camera rig with staleness protection."""

    def __init__(
        self,
        exterior_cfg: CameraSpec,
        wrist_cfg: CameraSpec,
        node_name: str = "piper_vla_camera_sub",
        startup_timeout_s: float = 5.0,
        max_frame_age_s: float = 1.0,
        resize_for_policy: bool = False,
    ) -> None:
        self.exterior_cfg = exterior_cfg
        self.wrist_cfg = wrist_cfg
        self.node_name = node_name
        self.startup_timeout_s = startup_timeout_s
        self.max_frame_age_s = max_frame_age_s
        self.resize_for_policy = resize_for_policy

        self.ext_topic = exterior_cfg.ros2_rgb_topic or "/global_cam/image_raw"
        self.wrist_topic = wrist_cfg.ros2_rgb_topic or "/wrist_cam/color/image_raw"
        self.depth_topic = wrist_cfg.ros2_depth_topic or "/wrist_cam/aligned_depth_to_color/image_raw"

        self._lock = threading.Lock()
        self._ext_rgb: Optional[Any] = None
        self._ext_stamp: float = 0.0
        self._wrist_rgb: Optional[Any] = None
        self._wrist_stamp: float = 0.0
        self._wrist_depth: Optional[Any] = None
        self._depth_stamp: float = 0.0

        self._rclpy: Any = None
        self._node: Any = None
        self._spin_thread: Optional[threading.Thread] = None
        self._started = False

    def _on_exterior_image(self, msg: Any) -> None:
        img = decode_ros_image_msg(msg)
        if self.resize_for_policy:
            img = resize_rgb_nearest_or_pil(img, self.exterior_cfg.policy_size)
        with self._lock:
            self._ext_rgb = img
            self._ext_stamp = time.monotonic()

    def _on_wrist_image(self, msg: Any) -> None:
        img = decode_ros_image_msg(msg)
        if self.resize_for_policy:
            img = resize_rgb_nearest_or_pil(img, self.wrist_cfg.policy_size)
        with self._lock:
            self._wrist_rgb = img
            self._wrist_stamp = time.monotonic()

    def _on_wrist_depth(self, msg: Any) -> None:
        depth = decode_ros_image_msg(msg)
        with self._lock:
            self._wrist_depth = depth
            self._depth_stamp = time.monotonic()

    def start(self) -> None:
        try:
            import rclpy  # type: ignore
            from sensor_msgs.msg import Image  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "ROS2DualCameraRig requires ROS 2 Jazzy (`rclpy`, `sensor_msgs`) on Ubuntu."
            ) from exc

        self._rclpy = rclpy
        if not rclpy.ok():
            rclpy.init()
        self._node = rclpy.create_node(self.node_name)
        self._node.create_subscription(Image, self.ext_topic, self._on_exterior_image, 5)
        self._node.create_subscription(Image, self.wrist_topic, self._on_wrist_image, 5)
        if self.wrist_cfg.enable_depth and self.depth_topic:
            self._node.create_subscription(Image, self.depth_topic, self._on_wrist_depth, 5)

        self._spin_thread = threading.Thread(
            target=rclpy.spin, args=(self._node,), daemon=True
        )
        self._spin_thread.start()

        deadline = time.monotonic() + self.startup_timeout_s
        while time.monotonic() < deadline:
            with self._lock:
                if self._ext_rgb is not None and self._wrist_rgb is not None:
                    self._started = True
                    return
            time.sleep(0.02)

        self.stop()
        raise TimeoutError(
            f"Timed out waiting for dual ROS 2 cameras: `{self.ext_topic}` & `{self.wrist_topic}`."
        )

    def capture(self) -> DualCameraFrame:
        now = time.monotonic()
        with self._lock:
            if self._ext_rgb is None or self._wrist_rgb is None:
                raise RuntimeError("ROS2DualCameraRig has not received both RGB streams yet.")
            ext_age = now - self._ext_stamp
            wrist_age = now - self._wrist_stamp
            if ext_age > self.max_frame_age_s:
                raise TimeoutError(
                    f"Stale global camera `{self.ext_topic}` (age={ext_age:.2f}s > {self.max_frame_age_s}s)"
                )
            if wrist_age > self.max_frame_age_s:
                raise TimeoutError(
                    f"Stale wrist camera `{self.wrist_topic}` (age={wrist_age:.2f}s > {self.max_frame_age_s}s)"
                )
            return DualCameraFrame(
                exterior_rgb=self._ext_rgb.copy(),
                wrist_rgb=self._wrist_rgb.copy(),
                wrist_depth_m=self._wrist_depth.copy() if self._wrist_depth is not None else None,
                timestamp_s=min(self._ext_stamp, self._wrist_stamp),
            )

    def stop(self) -> None:
        self._started = False
        if self._node is not None:
            self._node.destroy_node()
            self._node = None
