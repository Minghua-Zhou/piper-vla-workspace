from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple

from client_piper.config import RobotConfig, SafetyConfig


@dataclass
class GuardResult:
    joints_rad: List[float]
    gripper_m: float
    gripper_force: float
    speed_clamped: bool
    limit_clamped: bool
    thermal_warning: bool


class SafetyGuard:
    """Enforces physical robot speed limits, joint bounds, cosine ramps, and gripper thermal safety."""

    def __init__(
        self,
        robot_cfg: RobotConfig,
        safety_cfg: SafetyConfig,
        active_max_speed_rad_s: float | None = None,
    ) -> None:
        self.robot_cfg = robot_cfg
        self.safety_cfg = safety_cfg
        requested = (
            safety_cfg.default_max_joint_speed_rad_s
            if active_max_speed_rad_s is None
            else active_max_speed_rad_s
        )
        # Never allow exceeding the configured hard safety cap
        self.max_speed_rad_s = min(
            max(0.05, requested), safety_cfg.hard_max_joint_speed_rad_s
        )
        self._continuous_clamp_s = 0.0

    def clamp_joints(self, joints_rad: Sequence[float]) -> Tuple[List[float], bool]:
        if len(joints_rad) != self.robot_cfg.num_joints:
            raise ValueError(
                f"Expected {self.robot_cfg.num_joints} joints, got {len(joints_rad)}"
            )
        clamped = False
        out: List[float] = []
        for idx, val in enumerate(joints_rad):
            lo = self.robot_cfg.joint_min_rad[idx]
            hi = self.robot_cfg.joint_max_rad[idx]
            c = max(lo, min(hi, float(val)))
            if c != float(val):
                clamped = True
            out.append(c)
        return out, clamped

    def clamp_gripper(
        self, gripper_m: float, force: float | None = None
    ) -> Tuple[float, float]:
        g = max(
            self.robot_cfg.gripper_min_m,
            min(self.robot_cfg.gripper_max_m, float(gripper_m)),
        )
        f = (
            self.robot_cfg.gripper_default_force
            if force is None
            else float(force)
        )
        f = max(0.2, min(self.robot_cfg.gripper_max_force, f))
        return g, f

    def guard_command(
        self,
        current_joints_rad: Sequence[float],
        desired_joints_rad: Sequence[float],
        desired_gripper_m: float,
        dt: float,
        actual_gripper_m: float | None = None,
        desired_force: float | None = None,
        actual_joints_rad: Sequence[float] | None = None,
        max_following_error_rad: float = 0.15,
    ) -> GuardResult:
        """Clamp target joints to mechanical limits, per-tick velocity bounds, and anti-windup following error."""
        bounded_target, limit_clamped = self.clamp_joints(desired_joints_rad)
        max_delta = min(
            self.max_speed_rad_s * max(dt, 1e-4),
            self.safety_cfg.max_single_step_rad,
        )

        safe_joints: List[float] = []
        speed_clamped = False
        for idx, (cur, tgt) in enumerate(zip(current_joints_rad, bounded_target)):
            delta = tgt - float(cur)
            if abs(delta) > max_delta:
                delta = math.copysign(max_delta, delta)
                speed_clamped = True
            next_val = float(cur) + delta
            # Anti-windup bound: never let setpoint drift far ahead of actual physical joint state
            if actual_joints_rad is not None and max_following_error_rad > 0.0:
                actual_val = float(actual_joints_rad[idx])
                lead = next_val - actual_val
                if abs(lead) > max_following_error_rad:
                    next_val = actual_val + math.copysign(max_following_error_rad, lead)
                    speed_clamped = True
            safe_joints.append(next_val)

        # Re-clamp after step integration to guarantee strict limit adherence
        safe_joints, second_clamp = self.clamp_joints(safe_joints)
        limit_clamped = limit_clamped or second_clamp

        safe_gripper, safe_force = self.clamp_gripper(desired_gripper_m, desired_force)

        # Thermal protection: detect prolonged hard clamping against a rigid object/stop
        thermal_warning = False
        is_hard_clamping = safe_gripper <= 0.015 and safe_force >= 1.0
        if actual_gripper_m is not None and abs(actual_gripper_m - safe_gripper) > 0.005:
            is_hard_clamping = is_hard_clamping or (safe_gripper < actual_gripper_m)
        if is_hard_clamping:
            self._continuous_clamp_s += max(dt, 0.0)
            if self._continuous_clamp_s >= self.safety_cfg.max_continuous_clamp_s:
                thermal_warning = True
                # Automatically dial back clamp force to protect actuator thermals
                safe_force = min(safe_force, 0.8)
        else:
            self._continuous_clamp_s = 0.0

        return GuardResult(
            joints_rad=safe_joints,
            gripper_m=safe_gripper,
            gripper_force=safe_force,
            speed_clamped=speed_clamped,
            limit_clamped=limit_clamped,
            thermal_warning=thermal_warning,
        )

    def cosine_trajectory(
        self,
        start_joints_rad: Sequence[float],
        goal_joints_rad: Sequence[float],
        speed_rad_s: float | None = None,
        control_hz: float | None = None,
    ) -> List[List[float]]:
        """Generate a zero-endpoint-velocity cosine ramp trajectory.

        For q(s) = q0 + d * 0.5 * (1 - cos(pi * s)), peak speed is |d| * pi / (2 * T).
        Choosing T >= max(|d|) * pi / (2 * v_max) guarantees peak speed <= v_max.
        """
        start, _ = self.clamp_joints(start_joints_rad)
        goal, _ = self.clamp_joints(goal_joints_rad)
        hz = self.robot_cfg.control_hz if control_hz is None else control_hz
        v_max = (
            self.safety_cfg.homing_speed_rad_s
            if speed_rad_s is None
            else min(speed_rad_s, self.safety_cfg.hard_max_joint_speed_rad_s)
        )
        v_max = max(0.05, v_max)

        max_disp = max(abs(g - s) for s, g in zip(start, goal))
        if max_disp < 1e-4:
            return [goal]

        min_duration_s = (max_disp * math.pi) / (2.0 * v_max)
        # Also honor per-step maximum jump constraint
        max_step = self.safety_cfg.max_single_step_rad
        min_steps_by_step = int(math.ceil((max_disp * math.pi) / (2.0 * max_step)))
        steps = max(2, int(math.ceil(min_duration_s * hz)), min_steps_by_step)

        traj: List[List[float]] = []
        for k in range(1, steps + 1):
            alpha = 0.5 * (1.0 - math.cos(math.pi * (k / steps)))
            q = [s + (g - s) * alpha for s, g in zip(start, goal)]
            traj.append(q)
        return traj
