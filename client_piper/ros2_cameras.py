"""ROS 2 Jazzy Dual-Camera Subscriber Rig (Zero USB Conflict with c960/D405 Launch Nodes).

在 Ubuntu + ROS 2 Jazzy 宿主机上，`c960.launch.py` (`usb_cam`) 与 `wrist_existing.launch.py`
(`realsense2_camera`) 已独占打开两路相机 USB 句柄。本模块直接订阅 ROS 2 `sensor_msgs/Image`
话题（不依赖 `cv_bridge`，纯 NumPy 解码，彻底避免 Ubuntu 24.04 Python 3.12 ABI 冲突）：
  - 全局相机 C960: `/piper/global/image_raw` -> `observation.images.global` (RGB uint8)
  - 腕部相机 D405: `/piper/wrist/color/image_raw` -> `observation.images.wrist` (RGB uint8)
  - 腕部深度流（项目 B 可选）: `/piper/wrist/depth/image_rect_raw` -> float32 米制深度图
支持 `rgb8`/`bgr8`/`rgba8`/`bgra8`/`yuyv`/`yuv422_yuy2`/`16UC1`/`32FC1`、行对齐 `msg.step`
处理、RELIABLE/BEST_EFFORT 自动兼容 QoS 与 `SingleThreadedExecutor` 安全退出。
"""
from __future__ import annotations

import math
import threading
import time
from typing import Any, Dict, Optional, Tuple

from client_piper.cameras import CameraRig, DualCameraFrame
from client_piper.config import CameraSpec

# Exact wrist RGB tone curve from `robot_host/.../piper_capture/common.py` (applied to all 101 training episodes!)
_WRIST_TONE_CURVE = bytes(round(255 * (level / 255.0) ** 0.50) for level in range(256))


def enhance_wrist_rgb(rgb: Any) -> Any:
    """Exact match to `piper_capture.common.enhance_wrist_rgb` used during 101-episode training capture!

    Preserves dark stroke detail via 5x5 Gaussian sigma=1.0 unsharp mask (contrast=1.04, dark_detail_gain=1.85)
    then applies gamma=0.50 shadow/midtone lift LUT. Uses OpenCV if installed on Ubuntu, else exact pure-NumPy.
    """
    import numpy as np  # type: ignore

    lut = np.frombuffer(_WRIST_TONE_CURVE, dtype=np.uint8)
    contrast, dark_detail_gain = 1.04, 1.85
    try:
        import cv2  # type: ignore

        blurred = cv2.GaussianBlur(rgb, (5, 5), 1.0)
        dark_detail = cv2.subtract(blurred, rgb)
        detailed = cv2.addWeighted(
            rgb, contrast, dark_detail, -dark_detail_gain, 128.0 * (1.0 - contrast)
        )
        return cv2.LUT(detailed, lut)
    except ImportError:
        # Exact separable 5x5 Gaussian kernel (sigma=1.0) matching OpenCV BORDER_REFLECT_101
        raw_k = np.array([math.exp(-0.5 * (x * x) / 1.0) for x in (-2, -1, 0, 1, 2)], dtype=np.float32)
        k = raw_k / raw_k.sum()
        arr = np.asarray(rgb, dtype=np.float32)
        pad_x = np.pad(arr, ((0, 0), (2, 2), (0, 0)), mode="reflect")
        tmp = (
            k[0] * pad_x[:, 0:-4]
            + k[1] * pad_x[:, 1:-3]
            + k[2] * pad_x[:, 2:-2]
            + k[3] * pad_x[:, 3:-1]
            + k[4] * pad_x[:, 4:]
        )
        pad_y = np.pad(tmp, ((2, 2), (0, 0), (0, 0)), mode="reflect")
        blurred = (
            k[0] * pad_y[0:-4]
            + k[1] * pad_y[1:-3]
            + k[2] * pad_y[2:-2]
            + k[3] * pad_y[3:-1]
            + k[4] * pad_y[4:]
        )
        blurred_u8 = np.clip(np.rint(blurred), 0, 255).astype(np.float32)
        dark_detail = np.maximum(0.0, blurred_u8 - arr)  # Matches cv2.subtract uint8 saturating subtraction
        detailed = np.clip(
            np.rint(arr * contrast - dark_detail * dark_detail_gain + 128.0 * (1.0 - contrast)),
            0,
            255,
        ).astype(np.uint8)
        return lut[detailed]


def _yuyv_to_rgb(yuyv_rows: Any, height: int, width: int) -> Any:
    """Convert H x (W*2) uint8 YUYV422 packed buffer to H x W x 3 uint8 RGB (BT.601)."""
    import numpy as np  # type: ignore

    packed = yuyv_rows[:, : width * 2].reshape((height, width // 2, 4)).astype(np.float32)
    y0 = packed[:, :, 0]
    u = packed[:, :, 1] - 128.0
    y1 = packed[:, :, 2]
    v = packed[:, :, 3] - 128.0

    y = np.empty((height, width), dtype=np.float32)
    y[:, 0::2] = y0
    y[:, 1::2] = y1
    u_full = np.repeat(u, 2, axis=1)
    v_full = np.repeat(v, 2, axis=1)

    r = np.clip(y + 1.402 * v_full, 0.0, 255.0)
    g = np.clip(y - 0.344136 * u_full - 0.714136 * v_full, 0.0, 255.0)
    b = np.clip(y + 1.772 * u_full, 0.0, 255.0)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def decode_ros_image_msg(msg: Any) -> Any:
    """Decode a ROS 2 `sensor_msgs/msg/Image`-like object into an RGB uint8 or depth float32 NumPy array."""
    import numpy as np  # type: ignore

    height = int(msg.height)
    width = int(msg.width)
    encoding = str(msg.encoding).lower().strip()
    raw_bytes = bytes(msg.data)
    step = int(getattr(msg, "step", 0) or 0)

    def _rows(min_row_bytes: int) -> Any:
        row_stride = step if step >= min_row_bytes else min_row_bytes
        return np.frombuffer(raw_bytes, dtype=np.uint8, count=height * row_stride).reshape(
            (height, row_stride)
        )

    if encoding in ("rgb8", "bgr8"):
        rows = _rows(width * 3)[:, : width * 3]
        arr = rows.reshape((height, width, 3))
        return arr[:, :, ::-1].copy() if encoding == "bgr8" else arr.copy()
    if encoding in ("rgba8", "bgra8"):
        rows = _rows(width * 4)[:, : width * 4]
        rgb = rows.reshape((height, width, 4))[:, :, :3]
        return rgb[:, :, ::-1].copy() if encoding == "bgra8" else rgb.copy()
    if encoding in ("yuyv", "yuv422_yuy2", "yuv422"):
        rows = _rows(width * 2)
        return _yuyv_to_rgb(rows, height, width)
    if encoding in ("16uc1", "mono16"):
        rows = _rows(width * 2)[:, : width * 2]
        depth_mm = np.ascontiguousarray(rows).view(np.uint16).reshape((height, width))
        return depth_mm.astype(np.float32) * 0.001
    if encoding == "32fc1":
        rows = _rows(width * 4)[:, : width * 4]
        return np.ascontiguousarray(rows).view(np.float32).reshape((height, width)).copy()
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


def _sensor_compatible_qos(depth: int = 5) -> Any:
    """BEST_EFFORT subscriber is DDS-compatible with BOTH RELIABLE and BEST_EFFORT camera publishers."""
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy  # type: ignore

    return QoSProfile(
        reliability=ReliabilityPolicy.BEST_EFFORT,
        history=HistoryPolicy.KEEP_LAST,
        depth=depth,
    )


class ROS2DualCameraRig(CameraRig):
    """Thread-safe ROS 2 Jazzy dual-camera rig with staleness protection & clean executor teardown."""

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

        self.ext_topic = exterior_cfg.ros2_rgb_topic or "/piper/global/image_raw"
        self.wrist_topic = wrist_cfg.ros2_rgb_topic or "/piper/wrist/color/image_raw"
        self.depth_topic = wrist_cfg.ros2_depth_topic or "/piper/wrist/depth/image_rect_raw"

        self._lock = threading.Lock()
        self._ext_rgb: Optional[Any] = None
        self._ext_stamp: float = 0.0
        self._ext_first_s: float = 0.0
        self._ext_count: int = 0
        self._ext_encoding: str = ""

        self._wrist_rgb: Optional[Any] = None
        self._wrist_stamp: float = 0.0
        self._wrist_first_s: float = 0.0
        self._wrist_count: int = 0
        self._wrist_encoding: str = ""

        self._wrist_depth: Optional[Any] = None
        self._depth_stamp: float = 0.0
        self._depth_first_s: float = 0.0
        self._depth_count: int = 0
        self._depth_encoding: str = ""

        self._rclpy: Any = None
        self._node: Any = None
        self._executor: Any = None
        self._spin_stop = threading.Event()
        self._spin_thread: Optional[threading.Thread] = None
        self._started = False

    def _on_exterior_image(self, msg: Any) -> None:
        img = decode_ros_image_msg(msg)
        if self.resize_for_policy:
            img = resize_rgb_nearest_or_pil(img, self.exterior_cfg.policy_size)
        now = time.monotonic()
        with self._lock:
            self._ext_rgb = img
            self._ext_stamp = now
            self._ext_encoding = str(getattr(msg, "encoding", ""))
            if self._ext_count == 0:
                self._ext_first_s = now
            self._ext_count += 1

    def _on_wrist_image(self, msg: Any) -> None:
        img = decode_ros_image_msg(msg)
        if getattr(self.wrist_cfg, "enhance_wrist_rgb", False):
            img = enhance_wrist_rgb(img)
        if self.resize_for_policy:
            img = resize_rgb_nearest_or_pil(img, self.wrist_cfg.policy_size)
        now = time.monotonic()
        with self._lock:
            self._wrist_rgb = img
            self._wrist_stamp = now
            self._wrist_encoding = str(getattr(msg, "encoding", ""))
            if self._wrist_count == 0:
                self._wrist_first_s = now
            self._wrist_count += 1

    def _on_wrist_depth(self, msg: Any) -> None:
        depth = decode_ros_image_msg(msg)
        now = time.monotonic()
        with self._lock:
            self._wrist_depth = depth
            self._depth_stamp = now
            self._depth_encoding = str(getattr(msg, "encoding", ""))
            if self._depth_count == 0:
                self._depth_first_s = now
            self._depth_count += 1

    def _spin_loop(self) -> None:
        while not self._spin_stop.is_set():
            if self._rclpy is not None and not self._rclpy.ok():
                break
            try:
                if self._executor is not None:
                    self._executor.spin_once(timeout_sec=0.02)
            except Exception:
                if self._spin_stop.is_set():
                    break
                time.sleep(0.01)

    def start(self) -> None:
        try:
            import rclpy  # type: ignore
            from rclpy.executors import SingleThreadedExecutor  # type: ignore
            from sensor_msgs.msg import Image  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "ROS2DualCameraRig requires ROS 2 Jazzy (`rclpy`, `sensor_msgs`) on Ubuntu."
            ) from exc

        self._rclpy = rclpy
        if not rclpy.ok():
            rclpy.init()
        self._node = rclpy.create_node(self.node_name)
        qos = _sensor_compatible_qos(depth=5)
        self._node.create_subscription(Image, self.ext_topic, self._on_exterior_image, qos)
        self._node.create_subscription(Image, self.wrist_topic, self._on_wrist_image, qos)
        if self.wrist_cfg.enable_depth and self.depth_topic:
            self._node.create_subscription(Image, self.depth_topic, self._on_wrist_depth, qos)

        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self._node)
        self._spin_stop.clear()
        self._spin_thread = threading.Thread(
            target=self._spin_loop, name=f"{self.node_name}-spin", daemon=True
        )
        self._spin_thread.start()

        deadline = time.monotonic() + self.startup_timeout_s
        while time.monotonic() < deadline:
            with self._lock:
                if self._ext_rgb is not None and self._wrist_rgb is not None:
                    self._started = True
                    return
            time.sleep(0.02)

        missing = []
        with self._lock:
            if self._ext_rgb is None:
                missing.append(self.ext_topic)
            if self._wrist_rgb is None:
                missing.append(self.wrist_topic)
        self.stop()
        raise TimeoutError(
            f"Timed out waiting for ROS 2 camera stream(s): {', '.join(missing)} "
            f"(waited {self.startup_timeout_s:.1f}s)."
        )

    def read_diagnostics(self) -> Dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            def _hz(cnt: int, t0: float) -> float:
                dt = now - t0
                return (cnt - 1) / dt if cnt > 1 and dt > 1e-3 else 0.0

            return {
                "exterior": {
                    "topic": self.ext_topic,
                    "count": self._ext_count,
                    "hz": _hz(self._ext_count, self._ext_first_s),
                    "encoding": self._ext_encoding,
                    "shape": list(self._ext_rgb.shape) if self._ext_rgb is not None else None,
                    "age_s": (now - self._ext_stamp) if self._ext_stamp > 0 else float("inf"),
                },
                "wrist": {
                    "topic": self.wrist_topic,
                    "count": self._wrist_count,
                    "hz": _hz(self._wrist_count, self._wrist_first_s),
                    "encoding": self._wrist_encoding,
                    "shape": list(self._wrist_rgb.shape) if self._wrist_rgb is not None else None,
                    "age_s": (now - self._wrist_stamp) if self._wrist_stamp > 0 else float("inf"),
                },
                "depth": {
                    "topic": self.depth_topic,
                    "count": self._depth_count,
                    "hz": _hz(self._depth_count, self._depth_first_s),
                    "encoding": self._depth_encoding,
                    "shape": list(self._wrist_depth.shape) if self._wrist_depth is not None else None,
                    "age_s": (now - self._depth_stamp) if self._depth_stamp > 0 else float("inf"),
                },
            }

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
        self._spin_stop.set()
        if self._spin_thread is not None and self._spin_thread.is_alive():
            self._spin_thread.join(timeout=1.0)
        self._spin_thread = None
        if self._executor is not None and self._node is not None:
            try:
                self._executor.remove_node(self._node)
            except Exception:
                pass
        if self._executor is not None:
            try:
                self._executor.shutdown()
            except Exception:
                pass
            self._executor = None
        if self._node is not None:
            try:
                self._node.destroy_node()
            except Exception:
                pass
            self._node = None
