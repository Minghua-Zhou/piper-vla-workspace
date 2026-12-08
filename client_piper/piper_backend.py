from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence

from client_piper.config import RobotConfig, SafetyConfig
from client_piper.safety_guard import GuardResult, SafetyGuard


@dataclass
class RobotState:
    joints_rad: List[float]
    gripper_m: float
    timestamp_s: float

    def as_7d_vector(self) -> List[float]:
        return list(self.joints_rad) + [float(self.gripper_m)]


class PiperBackend(ABC):
    def __init__(
        self,
        robot_cfg: RobotConfig,
        safety_cfg: SafetyConfig,
        max_speed_rad_s: Optional[float] = None,
    ) -> None:
        self.robot_cfg = robot_cfg
        self.safety_cfg = safety_cfg
        self.guard = SafetyGuard(robot_cfg, safety_cfg, max_speed_rad_s)
        self._connected = False
        self._cmd_initialized = False
        self._last_cmd_joints = list(robot_cfg.park_pose_rad)
        self._last_cmd_gripper = robot_cfg.gripper_max_m
        self.peak_joint_speed_rad_s: float = 0.0

    @property
    def is_connected(self) -> bool:
        return self._connected

    @abstractmethod
    def connect(self) -> None:
        ...

    @abstractmethod
    def read_state(self) -> RobotState:
        ...

    @abstractmethod
    def _write_hardware(
        self, joints_rad: Sequence[float], gripper_m: float, gripper_force: float
    ) -> None:
        ...

    @abstractmethod
    def _disconnect_hardware(self) -> None:
        ...

    def send_command(
        self,
        desired_joints_rad: Sequence[float],
        desired_gripper_m: float,
        dt: float,
        desired_force: Optional[float] = None,
    ) -> GuardResult:
        state = self.read_state()
        if not self._cmd_initialized:
            self._last_cmd_joints = list(state.joints_rad)
            self._cmd_initialized = True
        res = self.guard.guard_command(
            current_joints_rad=self._last_cmd_joints,
            desired_joints_rad=desired_joints_rad,
            desired_gripper_m=desired_gripper_m,
            dt=dt,
            actual_gripper_m=state.gripper_m,
            desired_force=desired_force,
            actual_joints_rad=state.joints_rad,
        )
        self._write_hardware(res.joints_rad, res.gripper_m, res.gripper_force)
        if dt > 1e-6:
            step_disp = max(abs(n - o) for o, n in zip(self._last_cmd_joints, res.joints_rad))
            self.peak_joint_speed_rad_s = max(self.peak_joint_speed_rad_s, step_disp / dt)
        self._last_cmd_joints = list(res.joints_rad)
        self._last_cmd_gripper = res.gripper_m
        return res

    def smooth_move_to(
        self,
        goal_joints_rad: Sequence[float],
        gripper_m: Optional[float] = None,
        speed_rad_s: Optional[float] = None,
        realtime_sleep: bool = True,
    ) -> None:
        """Guard-proof cosine-interpolated move from ACTUAL current joint state to goal."""
        state = self.read_state()
        self._last_cmd_joints = list(state.joints_rad)
        self._cmd_initialized = True
        target_g = state.gripper_m if gripper_m is None else gripper_m
        traj = self.guard.cosine_trajectory(
            start_joints_rad=state.joints_rad,
            goal_joints_rad=goal_joints_rad,
            speed_rad_s=speed_rad_s,
            control_hz=self.robot_cfg.control_hz,
        )
        dt = 1.0 / self.robot_cfg.control_hz
        for waypoint in traj:
            t0 = time.monotonic()
            self.send_command(waypoint, target_g, dt=dt)
            if realtime_sleep:
                rem = dt - (time.monotonic() - t0)
                if rem > 0:
                    time.sleep(rem)

    def safe_park_and_disconnect(
        self,
        release_gripper_at_park: bool = True,
        realtime_sleep: bool = True,
    ) -> None:
        """Drop-proof teardown: read actual joints -> smooth cosine ramp to park_pose -> disconnect."""
        if not self._connected:
            return
        try:
            state = self.read_state()
            # If the arm is extended downward/forward (J2 > 0.6 rad), lift gently before parking
            if state.joints_rad[1] > 0.60:
                retreat = list(state.joints_rad)
                retreat[1] = max(self.robot_cfg.joint_min_rad[1], retreat[1] - 0.18)
                retreat[2] = min(self.robot_cfg.joint_max_rad[2], retreat[2] + 0.18)
                self.smooth_move_to(
                    retreat,
                    gripper_m=state.gripper_m,
                    speed_rad_s=self.safety_cfg.homing_speed_rad_s,
                    realtime_sleep=realtime_sleep,
                )

            park_g = (
                self.robot_cfg.gripper_max_m
                if release_gripper_at_park
                else self.read_state().gripper_m
            )
            self.smooth_move_to(
                self.robot_cfg.park_pose_rad,
                gripper_m=park_g,
                speed_rad_s=self.safety_cfg.homing_speed_rad_s,
                realtime_sleep=realtime_sleep,
            )
            # Allow PD servo joints (including low-kp wrist J5) to settle cleanly onto park_pose before releasing
            dt = 1.0 / self.robot_cfg.control_hz
            max_settle_steps = max(8, int(round(1.6 * self.robot_cfg.control_hz)))
            for _ in range(max_settle_steps):
                self.send_command(self.robot_cfg.park_pose_rad, park_g, dt=dt)
                cur_q = self.read_state().joints_rad
                if max(abs(a - b) for a, b in zip(cur_q, self.robot_cfg.park_pose_rad)) < 0.035:
                    break
                if realtime_sleep:
                    time.sleep(dt)
        finally:
            self._disconnect_hardware()
            self._connected = False
            self._cmd_initialized = False


class PyAgxArmBackend(PiperBackend):
    """Real Linux SocketCAN driver wrapping agilexrobotics/pyAgxArm for single-arm PiPER."""

    def __init__(
        self,
        robot_cfg: RobotConfig,
        safety_cfg: SafetyConfig,
        max_speed_rad_s: Optional[float] = None,
    ) -> None:
        super().__init__(robot_cfg, safety_cfg, max_speed_rad_s)
        self._robot: Any = None
        self._gripper: Any = None

    def connect(self) -> None:
        try:
            from pyAgxArm import (  # type: ignore
                AgxArmFactory,
                ArmModel,
                PiperFW,
                create_agx_arm_config,
            )
        except ImportError as exc:
            raise RuntimeError(
                "pyAgxArm is not installed. Run on Linux:\n"
                '  pip install "git+https://github.com/agilexrobotics/pyAgxArm.git"'
            ) from exc

        cfg = create_agx_arm_config(
            robot=ArmModel.PIPER,
            firmeware_version=PiperFW.DEFAULT,
            interface=self.robot_cfg.can_interface,
            channel=self.robot_cfg.can_channel,
            bitrate=self.robot_cfg.can_bitrate,
        )
        self._robot = AgxArmFactory.create_arm(cfg)
        self._robot.connect()

        if hasattr(self._robot, "has_comm_error") and self._robot.has_comm_error():
            self._robot.disconnect()
            raise RuntimeError(
                f"CAN communication error on {self.robot_cfg.can_channel}. "
                "Verify `sudo ip link set can0 up type can bitrate 1000000` and power."
            )

        self._gripper = self._robot.init_effector(
            self._robot.OPTIONS.EFFECTOR.AGX_GRIPPER
        )
        if hasattr(self._robot, "enable_arm"):
            self._robot.enable_arm()
        self._connected = True

    def read_state(self) -> RobotState:
        if not self._connected or self._robot is None:
            raise RuntimeError("PyAgxArmBackend is not connected.")

        joints: Optional[List[float]] = None
        for getter in ("get_joint_angles", "get_joint_states", "get_arm_joint_msgs"):
            fn = getattr(self._robot, getter, None)
            if callable(fn):
                raw = fn()
                if isinstance(raw, (list, tuple)) and len(raw) >= 6:
                    joints = [float(x) for x in raw[:6]]
                    break
                if hasattr(raw, "msg") and hasattr(raw.msg, "joint_1"):
                    m = raw.msg
                    joints = [
                        float(getattr(m, f"joint_{i}")) for i in range(1, 7)
                    ]
                    break
        if joints is None:
            raise RuntimeError(
                "Could not read 6 joint angles from pyAgxArm instance. "
                "Check your installed pyAgxArm version's joint feedback method."
            )

        gripper_m = self._last_cmd_gripper
        if self._gripper is not None:
            for g_getter in ("get_gripper_width_m", "get_gripper_status", "get_status"):
                fn = getattr(self._gripper, g_getter, None)
                if callable(fn):
                    raw_g = fn()
                    if isinstance(raw_g, (int, float)):
                        gripper_m = float(raw_g)
                        break
                    for attr in ("width_m", "width", "grippers_angle"):
                        if hasattr(raw_g, attr):
                            gripper_m = float(getattr(raw_g, attr))
                            break
                    break

        return RobotState(
            joints_rad=joints,
            gripper_m=gripper_m,
            timestamp_s=time.monotonic(),
        )

    def _write_hardware(
        self, joints_rad: Sequence[float], gripper_m: float, gripper_force: float
    ) -> None:
        self._robot.move_j(list(joints_rad))
        if self._gripper is not None:
            self._gripper.move_gripper_m(value=float(gripper_m), force=float(gripper_force))

    def _disconnect_hardware(self) -> None:
        if self._robot is not None:
            self._robot.disconnect()
            self._robot = None
            self._gripper = None


class MockPiperBackend(PiperBackend):
    """High-fidelity kinematic & gripper physics simulator for Mac local verification."""

    def __init__(
        self,
        robot_cfg: RobotConfig,
        safety_cfg: SafetyConfig,
        max_speed_rad_s: Optional[float] = None,
        inject_empty_grasp_attempts: int = 0,
        object_width_m: float = 0.032,
    ) -> None:
        super().__init__(robot_cfg, safety_cfg, max_speed_rad_s)
        self._joints = list(robot_cfg.park_pose_rad)
        self._gripper_m = robot_cfg.gripper_max_m
        self.inject_empty_grasp_attempts = inject_empty_grasp_attempts
        self.object_width_m = object_width_m

        # Tracking for automated tests
        self._grasp_close_episodes = 0
        self._in_close_episode = False
        self.peak_joint_speed_rad_s = 0.0
        self.max_single_step_observed_rad = 0.0
        self.command_count = 0
        self.parked_before_disconnect = False
        self.history: List[RobotState] = []

    def connect(self) -> None:
        self._connected = True
        self._joints = list(self.robot_cfg.park_pose_rad)
        self._gripper_m = self.robot_cfg.gripper_max_m

    def read_state(self) -> RobotState:
        return RobotState(
            joints_rad=list(self._joints),
            gripper_m=self._gripper_m,
            timestamp_s=time.monotonic(),
        )

    def _write_hardware(
        self, joints_rad: Sequence[float], gripper_m: float, gripper_force: float
    ) -> None:
        dt = 1.0 / self.robot_cfg.control_hz
        step_disp = max(abs(n - o) for o, n in zip(self._joints, joints_rad))
        inst_speed = step_disp / dt
        self.max_single_step_observed_rad = max(self.max_single_step_observed_rad, step_disp)
        self.peak_joint_speed_rad_s = max(self.peak_joint_speed_rad_s, inst_speed)
        self._joints = [float(x) for x in joints_rad]

        # Simulate realistic gripper physics:
        # On the first `inject_empty_grasp_attempts` close commands, jaws collapse to ~1mm (missed object!).
        # On subsequent attempts, jaws stop cleanly on the simulated object width (`object_width_m`).
        if gripper_m <= 0.025:
            if not self._in_close_episode:
                self._in_close_episode = True
                self._grasp_close_episodes += 1
            if self._grasp_close_episodes <= self.inject_empty_grasp_attempts:
                target_actual = max(0.001, gripper_m)
            else:
                target_actual = max(self.object_width_m, gripper_m)
        else:
            self._in_close_episode = False
            target_actual = gripper_m

        # First-order gripper response lag
        self._gripper_m = 0.55 * self._gripper_m + 0.45 * target_actual
        self.command_count += 1
        self.history.append(self.read_state())

    def _disconnect_hardware(self) -> None:
        err = max(
            abs(a - b) for a, b in zip(self._joints, self.robot_cfg.park_pose_rad)
        )
        self.parked_before_disconnect = err < 0.02
