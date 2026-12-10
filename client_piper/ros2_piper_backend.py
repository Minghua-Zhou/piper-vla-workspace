"""Lightweight ROS 2 Jazzy Backend for Single-Arm AgileX PiPER (agx_arm_ros).

严格对齐 Linux 宿主机 ROS 2 Jazzy 契约：
  - 订阅 `/feedback/joint_states` 与 `/feedback/tcp_pose` 读取 6 轴弧度 + 夹爪米制 + 法兰位姿；
    支持按 `msg.name` 精确映射 `joint1..joint6` 与 `gripper`/`joint7`，避免消息字段乱序；
  - 使用 `SingleThreadedExecutor` + 停止事件安全退订，绝不与同进程 `ROS2DualCameraRig` 争抢
    `rclpy.shutdown()` 引发 teardown 竞态崩溃；
  - 经过 `SafetyGuard` 关节限位、单步速度夹紧（<= 0.45 rad/s 默认）与 NaN/Inf 熔断后，
    发布绝对 7 维目标 `[joint1..joint6 (rad), gripper (m)]` 到 `/control/joint_states`；
  - 退出或收到 SIGINT/SIGTERM 时先读取当前真实关节位姿，余弦插值平滑回到 `park_pose_rad` 再断开。
"""
from __future__ import annotations

import math
import threading
import time
from typing import Any, Dict, List, Optional, Sequence

from client_piper.config import RobotConfig, SafetyConfig
from client_piper.piper_backend import PiperBackend, RobotState

JOINT_NAMES_6D = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
JOINT_NAMES_7D = JOINT_NAMES_6D + ["gripper"]


def _sensor_compatible_qos(depth: int = 10) -> Any:
    """Return a ROS 2 QoSProfile compatible with both RELIABLE and BEST_EFFORT publishers."""
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy  # type: ignore

    return QoSProfile(
        reliability=ReliabilityPolicy.BEST_EFFORT,
        history=HistoryPolicy.KEEP_LAST,
        depth=depth,
    )


class ROS2PiperBackend(PiperBackend):
    """ROS 2 Jazzy thin control backend talking exclusively via `/feedback/*` and `/control/joint_states`."""

    def __init__(
        self,
        robot_cfg: RobotConfig,
        safety_cfg: SafetyConfig,
        max_speed_rad_s: Optional[float] = None,
        feedback_joint_topic: str = "/feedback/joint_states",
        control_joint_topic: str = "/control/joint_states",
        tcp_pose_topic: str = "/feedback/tcp_pose",
        node_name: str = "piper_vla_rtc_client",
        startup_timeout_s: float = 5.0,
        max_state_age_s: float = 1.0,
        enable_control_gate: bool = True,
        control_enable_service: str = "/control_enable",
    ) -> None:
        super().__init__(robot_cfg, safety_cfg, max_speed_rad_s)
        self.feedback_joint_topic = feedback_joint_topic
        self.control_joint_topic = control_joint_topic
        self.tcp_pose_topic = tcp_pose_topic
        self.node_name = node_name
        self.startup_timeout_s = startup_timeout_s
        self.max_state_age_s = max_state_age_s
        self.enable_control_gate = bool(enable_control_gate)
        self.control_enable_service = control_enable_service

        self._rclpy: Any = None
        self._node: Any = None
        self._executor: Any = None
        self._pub: Any = None
        self._control_enable_client: Any = None
        self._set_bool_cls: Any = None
        self._control_gate_opened: bool = False
        self._joint_msg_cls: Any = None
        self._spin_stop = threading.Event()
        self._spin_thread: Optional[threading.Thread] = None
        self._state_lock = threading.Lock()
        self._latest_joints: Optional[List[float]] = None
        self._latest_gripper_m: float = robot_cfg.gripper_max_m
        self._latest_stamp: float = 0.0
        self._latest_joint_names: List[str] = []
        self._joint_rx_count: int = 0
        self._joint_first_rx_s: float = 0.0
        self._latest_tcp_pose: Optional[List[float]] = None  # [x, y, z, qx, qy, qz, qw]
        self._tcp_stamp: float = 0.0
        self._tcp_rx_count: int = 0
        self._diagnostics: Dict[str, Dict[str, Any]] = {}

    def connect(self) -> None:
        try:
            import rclpy  # type: ignore
            from diagnostic_msgs.msg import DiagnosticArray  # type: ignore
            from geometry_msgs.msg import PoseStamped  # type: ignore
            from rclpy.executors import SingleThreadedExecutor  # type: ignore
            from sensor_msgs.msg import JointState  # type: ignore
            from std_srvs.srv import SetBool  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "ROS2PiperBackend requires ROS 2 Jazzy (`rclpy`, `sensor_msgs`, `geometry_msgs`, "
                "`diagnostic_msgs`, `std_srvs`) on the Ubuntu robot host."
            ) from exc

        self._rclpy = rclpy
        if not rclpy.ok():
            rclpy.init()
        self._node = rclpy.create_node(self.node_name)
        self._joint_msg_cls = JointState
        self._set_bool_cls = SetBool

        sensor_qos = _sensor_compatible_qos(depth=10)
        if self.enable_control_gate:
            self._pub = self._node.create_publisher(JointState, self.control_joint_topic, 10)
            self._control_enable_client = self._node.create_client(
                SetBool, self.control_enable_service
            )
        self._node.create_subscription(
            JointState, self.feedback_joint_topic, self._on_joint_state, sensor_qos
        )
        self._node.create_subscription(
            PoseStamped, self.tcp_pose_topic, self._on_tcp_pose, sensor_qos
        )
        for diag_key, diag_topic in (
            ("arm", "/feedback/arm_status"),
            ("motor", "/feedback/motor_status"),
            ("gripper", "/feedback/gripper_status"),
        ):
            self._node.create_subscription(
                DiagnosticArray,
                diag_topic,
                lambda msg, k=diag_key: self._on_diagnostic(k, msg),
                sensor_qos,
            )

        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self._node)
        self._spin_stop.clear()
        self._spin_thread = threading.Thread(
            target=self._spin_loop, name=f"{self.node_name}-spin", daemon=True
        )
        self._spin_thread.start()

        deadline = time.monotonic() + self.startup_timeout_s
        while time.monotonic() < deadline:
            with self._state_lock:
                if self._latest_joints is not None:
                    self._connected = True
                    break
            time.sleep(0.02)

        if not self._connected:
            self._disconnect_hardware()
            raise TimeoutError(
                f"Timed out waiting for joint feedback on `{self.feedback_joint_topic}` "
                f"(waited {self.startup_timeout_s:.1f}s)."
            )

        # Open patched `agx_arm_ros` external command gate (`/control_enable` SetBool=True)
        if self.enable_control_gate:
            self._set_control_gate(True)

    def _set_control_gate(self, enabled: bool, timeout_s: float = 3.0) -> None:
        if self._control_enable_client is None or self._set_bool_cls is None:
            return
        if not self._control_enable_client.wait_for_service(timeout_sec=timeout_s):
            if enabled:
                raise RuntimeError(
                    f"ROS 2 service `{self.control_enable_service}` not ready after {timeout_s:.1f}s. "
                    "Ensure `/agx_arm_ctrl_single_node` is running (`piper_tools/start_driver.sh`)."
                )
            return
        req = self._set_bool_cls.Request(data=bool(enabled))
        fut = self._control_enable_client.call_async(req)
        deadline = time.monotonic() + timeout_s
        while not fut.done() and time.monotonic() < deadline:
            time.sleep(0.01)
        if not fut.done():
            fut.cancel()
            if enabled:
                raise TimeoutError(f"Timed out waiting for `{self.control_enable_service}` response.")
            return
        resp = fut.result()
        if enabled and (resp is None or not getattr(resp, "success", False)):
            raise RuntimeError(
                f"`{self.control_enable_service}(True)` rejected: {getattr(resp, 'message', resp)}"
            )
        self._control_gate_opened = bool(enabled)

    def _on_diagnostic(self, category: str, msg: Any) -> None:
        entries: Dict[str, Any] = {}
        for st in getattr(msg, "status", []):
            raw_lvl = getattr(st, "level", 0)
            lvl = int.from_bytes(raw_lvl, "little") if isinstance(raw_lvl, (bytes, bytearray)) else int(raw_lvl)
            vals = {str(kv.key): str(kv.value) for kv in getattr(st, "values", [])}
            entries[str(st.name)] = {"level": lvl, "message": str(getattr(st, "message", "")), "values": vals}
        with self._state_lock:
            self._diagnostics[category] = entries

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

    def _on_joint_state(self, msg: Any) -> None:
        pos = list(getattr(msg, "position", []))
        if len(pos) < 6:
            return
        names = [str(n) for n in getattr(msg, "name", [])]

        joints_6: Optional[List[float]] = None
        gripper_val: Optional[float] = None

        if names and len(names) == len(pos):
            name_to_val = {n: float(v) for n, v in zip(names, pos)}
            if all(j in name_to_val for j in JOINT_NAMES_6D):
                joints_6 = [name_to_val[j] for j in JOINT_NAMES_6D]
                if "gripper" in name_to_val:
                    gripper_val = name_to_val["gripper"]
                elif "joint7" in name_to_val:
                    gripper_val = name_to_val["joint7"]

        if joints_6 is None:
            joints_6 = [float(x) for x in pos[:6]]
            if len(pos) >= 7:
                gripper_val = float(pos[6])

        if not all(math.isfinite(v) for v in joints_6):
            return
        if gripper_val is not None and not math.isfinite(gripper_val):
            gripper_val = None

        now = time.monotonic()
        with self._state_lock:
            self._latest_joints = joints_6
            if gripper_val is not None:
                self._latest_gripper_m = gripper_val
            self._latest_joint_names = names
            self._latest_stamp = now
            if self._joint_rx_count == 0:
                self._joint_first_rx_s = now
            self._joint_rx_count += 1

    def _on_tcp_pose(self, msg: Any) -> None:
        p = msg.pose.position
        q = msg.pose.orientation
        vals = [float(p.x), float(p.y), float(p.z), float(q.x), float(q.y), float(q.z), float(q.w)]
        if not all(math.isfinite(v) for v in vals):
            return
        with self._state_lock:
            self._latest_tcp_pose = vals
            self._tcp_stamp = time.monotonic()
            self._tcp_rx_count += 1

    def read_tcp_pose(self) -> Optional[List[float]]:
        with self._state_lock:
            return list(self._latest_tcp_pose) if self._latest_tcp_pose is not None else None

    def read_diagnostics(self) -> Dict[str, Any]:
        now = time.monotonic()
        with self._state_lock:
            elapsed = max(1e-3, now - self._joint_first_rx_s) if self._joint_rx_count > 1 else 0.0
            hz = (self._joint_rx_count - 1) / elapsed if elapsed > 0 else 0.0
            return {
                "joint_rx_count": self._joint_rx_count,
                "joint_hz": hz,
                "joint_age_s": (now - self._latest_stamp) if self._latest_stamp > 0 else float("inf"),
                "joint_names": list(self._latest_joint_names),
                "tcp_rx_count": self._tcp_rx_count,
                "tcp_age_s": (now - self._tcp_stamp) if self._tcp_stamp > 0 else float("inf"),
                "tcp_pose": list(self._latest_tcp_pose) if self._latest_tcp_pose is not None else None,
                "diagnostics": {k: dict(v) for k, v in self._diagnostics.items()},
                "control_gate_opened": self._control_gate_opened,
            }

    def read_state(self) -> RobotState:
        now = time.monotonic()
        with self._state_lock:
            if self._latest_joints is None:
                raise RuntimeError("No ROS 2 joint state received yet.")
            age = now - self._latest_stamp
            if self._connected and age > self.max_state_age_s:
                raise TimeoutError(
                    f"Stale joint feedback on `{self.feedback_joint_topic}` "
                    f"(age={age:.2f}s > {self.max_state_age_s:.2f}s)."
                )
            return RobotState(
                joints_rad=list(self._latest_joints),
                gripper_m=self._latest_gripper_m,
                timestamp_s=self._latest_stamp,
            )

    def _write_hardware(
        self, joints_rad: Sequence[float], gripper_m: float, gripper_force: float
    ) -> None:
        if not all(math.isfinite(float(x)) for x in joints_rad) or not math.isfinite(float(gripper_m)):
            raise ValueError(f"Refusing to publish non-finite joint command: {joints_rad}, {gripper_m}")
        msg = self._joint_msg_cls()
        msg.header.stamp = self._node.get_clock().now().to_msg()
        msg.name = list(JOINT_NAMES_7D)
        msg.position = [float(x) for x in joints_rad] + [float(gripper_m)]
        msg.effort = [0.0] * 6 + [float(gripper_force)]
        self._pub.publish(msg)

    def _disconnect_hardware(self) -> None:
        if self._control_gate_opened:
            try:
                self._set_control_gate(False, timeout_s=1.0)
            except Exception:
                pass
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
