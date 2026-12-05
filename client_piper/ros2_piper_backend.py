"""Lightweight ROS 2 Jazzy Backend for Single-Arm AgileX PiPER (agx_arm_ros).

严格对齐 Linux 宿主机 ROS 2 Jazzy 契约：
  - 订阅 `/feedback/joint_states` (或 `/feedback/gripper_status`、`/feedback/tcp_pose`) 读取 6 轴弧度 + 夹爪米制；
  - 经过 `SafetyGuard` 关节限位、单步速度夹紧（<= 0.45 rad/s 默认）与急停/超时保活后，
    发布绝对 7 维目标 `[joint1..joint6 (rad), gripper (m)]` 到 `/control/joint_states`；
  - 退出或收到 SIGINT/SIGTERM 时先读取当前真实关节位姿，余弦插值平滑回到 `park_pose_rad` 再断开。
"""
from __future__ import annotations

import threading
import time
from typing import Any, List, Optional, Sequence

from client_piper.config import RobotConfig, SafetyConfig
from client_piper.piper_backend import PiperBackend, RobotState

JOINT_NAMES_7D = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "gripper"]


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
    ) -> None:
        super().__init__(robot_cfg, safety_cfg, max_speed_rad_s)
        self.feedback_joint_topic = feedback_joint_topic
        self.control_joint_topic = control_joint_topic
        self.tcp_pose_topic = tcp_pose_topic
        self.node_name = node_name

        self._rclpy: Any = None
        self._node: Any = None
        self._pub: Any = None
        self._spin_thread: Optional[threading.Thread] = None
        self._state_lock = threading.Lock()
        self._latest_joints: Optional[List[float]] = None
        self._latest_gripper_m: float = robot_cfg.gripper_max_m
        self._latest_stamp: float = 0.0
        self._latest_tcp_pose: Optional[List[float]] = None  # [x, y, z, qx, qy, qz, qw]

    def connect(self) -> None:
        try:
            import rclpy  # type: ignore
            from geometry_msgs.msg import PoseStamped  # type: ignore
            from sensor_msgs.msg import JointState  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "ROS2PiperBackend requires ROS 2 Jazzy (`rclpy`, `sensor_msgs`, `geometry_msgs`) "
                "on the Ubuntu robot host."
            ) from exc

        self._rclpy = rclpy
        if not rclpy.ok():
            rclpy.init()
        self._node = rclpy.create_node(self.node_name)
        self._joint_msg_cls = JointState

        self._pub = self._node.create_publisher(JointState, self.control_joint_topic, 10)
        self._node.create_subscription(
            JointState, self.feedback_joint_topic, self._on_joint_state, 10
        )
        self._node.create_subscription(
            PoseStamped, self.tcp_pose_topic, self._on_tcp_pose, 10
        )

        self._spin_thread = threading.Thread(
            target=rclpy.spin, args=(self._node,), daemon=True
        )
        self._spin_thread.start()

        # Wait up to 3 seconds for initial feedback message so guard-proof homing reads real joints
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            with self._state_lock:
                if self._latest_joints is not None:
                    self._connected = True
                    return
            time.sleep(0.02)

        self._disconnect_hardware()
        raise TimeoutError(
            f"Timed out waiting for joint feedback on `{self.feedback_joint_topic}`."
        )

    def _on_joint_state(self, msg: Any) -> None:
        pos = list(msg.position)
        if len(pos) < 6:
            return
        with self._state_lock:
            self._latest_joints = [float(x) for x in pos[:6]]
            if len(pos) >= 7:
                self._latest_gripper_m = float(pos[6])
            self._latest_stamp = time.monotonic()

    def _on_tcp_pose(self, msg: Any) -> None:
        p = msg.pose.position
        q = msg.pose.orientation
        with self._state_lock:
            self._latest_tcp_pose = [
                float(p.x), float(p.y), float(p.z),
                float(q.x), float(q.y), float(q.z), float(q.w),
            ]

    def read_tcp_pose(self) -> Optional[List[float]]:
        with self._state_lock:
            return list(self._latest_tcp_pose) if self._latest_tcp_pose is not None else None

    def read_state(self) -> RobotState:
        with self._state_lock:
            if self._latest_joints is None:
                raise RuntimeError("No ROS 2 joint state received yet.")
            return RobotState(
                joints_rad=list(self._latest_joints),
                gripper_m=self._latest_gripper_m,
                timestamp_s=self._latest_stamp,
            )

    def _write_hardware(
        self, joints_rad: Sequence[float], gripper_m: float, gripper_force: float
    ) -> None:
        msg = self._joint_msg_cls()
        msg.header.stamp = self._node.get_clock().now().to_msg()
        msg.name = list(JOINT_NAMES_7D)
        msg.position = [float(x) for x in joints_rad] + [float(gripper_m)]
        msg.effort = [0.0] * 6 + [float(gripper_force)]
        self._pub.publish(msg)

    def _disconnect_hardware(self) -> None:
        if self._node is not None:
            self._node.destroy_node()
            self._node = None
        if self._rclpy is not None and self._rclpy.ok():
            self._rclpy.shutdown()
