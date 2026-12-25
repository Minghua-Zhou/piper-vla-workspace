from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Sequence

from client_piper.config import GraspRecoveryConfig, RobotConfig


class GraspState(str, Enum):
    IDLE = "idle"
    CLOSING = "closing"
    HOLDING = "holding"
    EMPTY_GRASP = "empty_grasp"
    SLIP_DROPPED = "slip_dropped"
    EXHAUSTED = "exhausted"


@dataclass
class RecoveryDecision:
    state: GraspState
    trigger_recovery: bool
    reason: str
    retry_count: int
    retreat_pose_rad: Optional[List[float]] = None


class GraspRecoveryMonitor:
    """Monitors gripper width feedback to detect empty grasps and mid-transit object slips.

    Complements Project A's DAgger/recovery fine-tuning of pi0.5 with a deterministic
    hardware-feedback safety net:
      - If policy commands gripper closed (<= close_cmd_threshold_m) and actual AgxGripper
        opening collapses to <= empty_width_threshold_m for `confirm_frames` consecutive ticks,
        triggers a clean retreat -> open -> re-grasp cycle.
      - If the arm was HOLDING an object (width > empty_width_threshold_m) and width suddenly
        collapses while still commanding closed, flags a mid-transit slip/drop.
    """

    def __init__(
        self, recovery_cfg: GraspRecoveryConfig, robot_cfg: RobotConfig
    ) -> None:
        self.cfg = recovery_cfg
        self.robot_cfg = robot_cfg
        self.state = GraspState.IDLE
        self._empty_streak = 0
        self._holding_streak = 0
        self._armed = False  # Only arm after gripper opens (>=40mm) so closed-start demos never false-trigger!
        self.retry_count = 0

    def reset_for_new_attempt(self) -> None:
        self.state = GraspState.IDLE
        self._empty_streak = 0
        self._holding_streak = 0
        self._armed = False

    def reset_all(self) -> None:
        self.reset_for_new_attempt()
        self.retry_count = 0

    def _compute_retreat_pose(self, current_joints_rad: Sequence[float]) -> List[float]:
        # Lift arm safely upward from table before returning to ready_pose
        retreat = [float(x) for x in current_joints_rad]
        retreat[1] += self.cfg.retreat_j2_delta_rad
        retreat[2] += self.cfg.retreat_j3_delta_rad
        for i in range(6):
            retreat[i] = max(
                self.robot_cfg.joint_min_rad[i],
                min(self.robot_cfg.joint_max_rad[i], retreat[i]),
            )
        return retreat

    def update(
        self,
        cmd_gripper_m: float,
        actual_gripper_m: float,
        current_joints_rad: Sequence[float],
    ) -> RecoveryDecision:
        if not self.cfg.enabled:
            return RecoveryDecision(
                state=GraspState.IDLE,
                trigger_recovery=False,
                reason="",
                retry_count=self.retry_count,
            )

        is_cmd_closed = cmd_gripper_m <= self.cfg.close_cmd_threshold_m
        is_actually_empty = actual_gripper_m <= self.cfg.empty_width_threshold_m

        if not is_cmd_closed:
            # Policy intentionally opened the gripper (pre-grasp or release) -> arm grasp detection
            if cmd_gripper_m >= 0.045 or actual_gripper_m >= 0.040:
                self._armed = True
            self.state = GraspState.IDLE
            self._empty_streak = 0
            self._holding_streak = 0
            return RecoveryDecision(
                state=self.state,
                trigger_recovery=False,
                reason="",
                retry_count=self.retry_count,
            )

        # Do not trigger false empty-grasp recovery during closed-gripper initial approach
        # (100/101 training demos start with closed gripper ~9mm before opening near the cube!)
        if not self._armed:
            if actual_gripper_m >= 0.040:
                self._armed = True
            else:
                self.state = GraspState.IDLE
                self._empty_streak = 0
                self._holding_streak = 0
                return RecoveryDecision(
                    state=self.state,
                    trigger_recovery=False,
                    reason="",
                    retry_count=self.retry_count,
                )

        # Policy commands gripper closed
        if is_actually_empty:
            self._empty_streak += 1
            self._holding_streak = 0
            if self._empty_streak >= self.cfg.confirm_frames:
                was_holding = self.state == GraspState.HOLDING
                if was_holding and not self.cfg.detect_mid_transit_drop:
                    return RecoveryDecision(
                        state=self.state,
                        trigger_recovery=False,
                        reason="",
                        retry_count=self.retry_count,
                    )

                self.retry_count += 1
                failure_state = (
                    GraspState.SLIP_DROPPED if was_holding else GraspState.EMPTY_GRASP
                )
                reason = (
                    f"Mid-transit object slip detected (gripper collapsed to {actual_gripper_m*1000:.1f}mm)"
                    if was_holding
                    else f"Empty grasp detected (cmd={cmd_gripper_m*1000:.1f}mm, actual={actual_gripper_m*1000:.1f}mm)"
                )

                if self.retry_count > self.cfg.max_retries:
                    self.state = GraspState.EXHAUSTED
                    return RecoveryDecision(
                        state=GraspState.EXHAUSTED,
                        trigger_recovery=False,
                        reason=f"{reason}; max retries ({self.cfg.max_retries}) exhausted",
                        retry_count=self.retry_count,
                    )

                self.state = failure_state
                return RecoveryDecision(
                    state=failure_state,
                    trigger_recovery=True,
                    reason=reason,
                    retry_count=self.retry_count,
                    retreat_pose_rad=self._compute_retreat_pose(current_joints_rad),
                )
            else:
                if self.state == GraspState.IDLE:
                    self.state = GraspState.CLOSING
                return RecoveryDecision(
                    state=self.state,
                    trigger_recovery=False,
                    reason="",
                    retry_count=self.retry_count,
                )
        else:
            # Gripper stopped on an object while commanding closed
            self._empty_streak = 0
            self._holding_streak += 1
            if self._holding_streak >= max(2, self.cfg.confirm_frames // 2):
                self.state = GraspState.HOLDING
            elif self.state == GraspState.IDLE:
                self.state = GraspState.CLOSING
            return RecoveryDecision(
                state=self.state,
                trigger_recovery=False,
                reason="",
                retry_count=self.retry_count,
            )
