"""Pure validation and feedback monitoring; no ROS, CAN, SDK or device access."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Mapping

JOINTS = tuple(f"joint{i}" for i in range(1, 7))
MOTOR_FAULTS = (
    "undervoltage", "motor_overtemp", "driver_overcurrent", "driver_overtemp",
    "collision_tripped", "driver_error", "stall_tripped",
)
GRIPPER_FAULTS = (
    "voltage_too_low", "motor_overheating", "driver_overcurrent",
    "driver_overheating", "sensor_status", "driver_error_status",
)


class ToolError(Exception):
    def __init__(self, message: str, code: int = 4):
        super().__init__(message)
        self.code = code


def finite(value: float, label: str) -> float:
    if not math.isfinite(value):
        raise ToolError(f"{label} 必须是有限数值，不能为 NaN/Inf", 2)
    return value


def load_profile(path: Path, verify: bool = True) -> dict:
    profile = json.loads(path.read_text())
    if profile["model"] != "piper" or tuple(profile["joints"]) != JOINTS:
        raise ToolError("本工具的核对配置仅适用于 piper 六轴加原装夹爪")
    if verify:
        for item in profile["source_checks"]:
            source = Path(item["path"])
            if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != item["sha256"]:
                raise ToolError(f"本机接口文件已改变或缺失，需重新核对后更新 piper_model.json：{source}")
    return profile


@dataclass(frozen=True)
class JointFeedback:
    positions: Mapping[str, float]
    stamp_ns: int
    received: float
    sequence: int


@dataclass(frozen=True)
class Diagnostic:
    name: str
    level: int
    message: str
    values: Mapping[str, str]
    stamp_ns: int
    received: float


def freshness(stamp_ns: int, received: float, now: float, ros_ns: int, max_age: float) -> None:
    source_age = (ros_ns - stamp_ns) / 1e9
    if stamp_ns <= 0 or source_age < -0.05 or source_age > max_age or now - received > max_age:
        raise ToolError(f"反馈过期或时间戳异常（接收年龄 {now-received:.3f}s，源年龄 {source_age:.3f}s）", 3)


class FeedbackStore:
    def __init__(self):
        self.joint: JointFeedback | None = None
        self.joint_problem = "尚未收到反馈"
        self.sequence = 0
        self.diagnostics: dict[str, dict[str, Diagnostic]] = {}

    def accept_joint(self, names, positions, stamp_ns: int, now: float) -> None:
        try:
            if len(names) != len(positions) or len(names) != len(set(names)):
                raise ValueError("关节名称重复或 name/position 长度不一致")
            values = dict(zip(names, positions))
            if not set(JOINTS).issubset(values):
                raise ValueError("六轴反馈不完整；不使用零值补齐")
            if not all(math.isfinite(float(value)) for value in values.values()):
                raise ValueError("反馈包含 NaN/Inf")
            if stamp_ns <= 0:
                raise ValueError("反馈缺少有效源时间戳")
        except (ValueError, TypeError) as exc:
            self.joint = None
            self.joint_problem = str(exc)
            return
        if self.joint is not None and stamp_ns <= self.joint.stamp_ns:
            # Re-publishing a cached SDK packet must not refresh its age.
            return
        self.sequence += 1
        self.joint = JointFeedback(values, stamp_ns, now, self.sequence)
        self.joint_problem = ""

    def fresh_joint(self, now: float, ros_ns: int, max_age: float = 0.5) -> JointFeedback:
        if self.joint is None:
            raise ToolError(self.joint_problem, 3)
        freshness(self.joint.stamp_ns, self.joint.received, now, ros_ns, max_age)
        return self.joint

    def fresh_diagnostic(self, topic: str, name: str, now: float, ros_ns: int) -> Diagnostic:
        diagnostic = self.diagnostics.get(topic, {}).get(name)
        if diagnostic is None:
            raise ToolError(f"{topic} 缺少 {name} 状态")
        freshness(diagnostic.stamp_ns, diagnostic.received, now, ros_ns, 1.5)
        if diagnostic.level != 0:
            raise ToolError(f"{name} 状态非 OK：level={diagnostic.level}, {diagnostic.message}")
        return diagnostic


def boolean(value: str | None) -> bool | None:
    if value == "true":
        return True
    if value == "false":
        return False
    return None


@dataclass(frozen=True)
class Plan:
    kind: str
    topic: str
    names: tuple[str, ...]
    positions: tuple[float, ...]
    effort: tuple[float, ...]
    current: Mapping[str, float]
    tolerance: Mapping[str, float]
    changed_joint: str | None = None


def validate_request(kind: str, profile: dict, *, joint=None, deg=None, mm=None, force=1.0) -> None:
    if kind == "jog":
        if joint not in JOINTS:
            raise ToolError(f"未知关节 {joint!r}；有效名称：{', '.join(JOINTS)}", 2)
        finite(deg, "相对角度")
        if not 0 < abs(deg) <= profile["max_jog_deg"]:
            raise ToolError("单次相对角度必须满足 0 < |deg| <= 2°", 2)
    elif kind == "gripper":
        finite(mm, "夹爪开度")
        finite(force, "夹持力")
        lo, hi = profile["gripper_width_m"]
        if not lo * 1000 <= mm <= hi * 1000:
            raise ToolError(f"夹爪开度必须在 [{lo*1000:g}, {hi*1000:g}] mm 内", 2)
        lo, hi = profile["gripper_force_n"]
        if not lo <= force <= hi:
            raise ToolError(f"夹持力必须在 [{lo:g}, {hi:g}] N 内", 2)


def make_plan(kind: str, feedback: JointFeedback, profile: dict, **request) -> Plan:
    validate_request(kind, profile, **request)
    current = dict(feedback.positions)
    if kind == "jog":
        joint, deg = request["joint"], request["deg"]
        target = {name: current[name] for name in JOINTS}
        target[joint] += math.radians(deg)
        violations = []
        for name, value in target.items():
            lo, hi = profile["joint_limits_rad"][name]
            if not lo <= value <= hi:
                violations.append(
                    f"{name} 目标 {math.degrees(value):.6f}° 超出本机限位 "
                    f"[{math.degrees(lo):.6f}, {math.degrees(hi):.6f}]°")
        if violations:
            raise ToolError('\n'.join(violations) + '；不自动截断目标', 2)
        tolerance = {name: math.radians(0.1) for name in JOINTS}
        tolerance[joint] = min(tolerance[joint], math.radians(abs(deg)) / 4)
        return Plan(kind, "/control/move_j", JOINTS, tuple(target.values()), (), current, tolerance, joint)
    if "gripper" not in current:
        raise ToolError("反馈没有 gripper；检查驱动 effector_type 和夹爪连接", 3)
    return Plan(kind, "/control/joint_states", ("gripper",), (request["mm"] / 1000,),
                (request.get("force", 1.0),), current, {"gripper": 0.0005})


def health_issues(store: FeedbackStore, kind: str, now: float, ros_ns: int,
                  allow_mode_transition: bool = False) -> list[str]:
    issues = []
    try:
        arm = store.fresh_diagnostic("arm", "arm", now, ros_ns)
        values = arm.values
        if json.loads(values.get("err_status", "null")) != 0:
            issues.append("机械臂 err_status 非零或不可读")
        if json.loads(values.get("arm_status", "null")) != 0:
            issues.append("机械臂不是 NORMAL 状态")
        control_mode = json.loads(values.get("ctrl_mode", "null"))
        # Only an explicit, stationary startup handover may admit ended teach
        # mode. Normal motion and standalone gripper checks remain CAN-only.
        allowed_modes = (0, 1, 2) if allow_mode_transition else (1,)
        if kind == 'gripper' and control_mode not in allowed_modes:
            issues.append(
                f"夹爪执行要求 ctrl_mode=1（CAN 控制），当前 ctrl_mode={control_mode}"
                "；使能和结束示教记录不等于切回 CAN。官方夹爪回调不会切换该模式")
        elif kind == 'jog' and control_mode not in (0, 1):
            issues.append(f"机械臂当前 ctrl_mode={control_mode}，不是待机/CAN 控制模式")
        if json.loads(values.get("teach_status", "null")) not in (0, 2, 6):
            issues.append("示教/轨迹状态不允许此次动作")
    except (ToolError, ValueError, TypeError) as exc:
        issues.append(f"机械臂状态不可用：{exc}")
    for name in JOINTS:
        try:
            motor = store.fresh_diagnostic("motor", name, now, ros_ns)
            if boolean(motor.values.get("enabled")) is not True:
                issues.append(f"{name} 未确认使能；请现场调用 /enable_agx_arm")
            for field in MOTOR_FAULTS:
                if boolean(motor.values.get(field)) is not False:
                    issues.append(f"{name}.{field} 为故障或不可读")
        except ToolError as exc:
            issues.append(f"{name}：{exc}")
    try:
        gripper = store.fresh_diagnostic("gripper", "gripper", now, ros_ns)
        for field in GRIPPER_FAULTS:
            if boolean(gripper.values.get(field)) is not False:
                issues.append(f"gripper.{field} 为故障或不可读")
        if kind == "gripper" and boolean(gripper.values.get("driver_enable_status")) is not True:
            issues.append("夹爪未确认使能；CLI 不自动使能，请先用 status --gripper-enable-command 生成现场手动命令")
    except ToolError as exc:
        issues.append(f"夹爪状态不可用：{exc}")
    return issues


def parameter_issues(parameters: Mapping, profile: dict) -> list[str]:
    issues = []
    for key in ("arm_type", "effector_type", "can_port"):
        expected = profile["model"] if key == "arm_type" else profile[key]
        if parameters.get(key) != expected:
            issues.append(f"驱动 {key}={parameters.get(key)!r}，要求 {expected!r}")
    if parameters.get("auto_enable") is not False:
        issues.append("要求驱动 auto_enable=false，首次使能由现场执行")
    speed = parameters.get("speed_percent")
    if isinstance(speed, bool) or not isinstance(speed, int) or not 1 <= speed <= 100:
        issues.append(f"要求驱动 speed_percent 为 1..100，实际 {speed!r}")
    if parameters.get("use_sim_time") is not False:
        issues.append("真机要求驱动 use_sim_time=false")
    return issues


class MotionMonitor:
    def __init__(self, plan: Plan, sent_sequence: int, sent_at: float, timeout: float):
        self.plan = plan
        self.last_sequence = sent_sequence
        self.deadline = sent_at + timeout
        self.settle_start: float | None = None
        self.settle_samples = 0

    def observe(self, feedback: JointFeedback, now: float) -> bool:
        if now >= self.deadline:
            actual = {name: feedback.positions.get(name) for name in self.plan.names}
            raise ToolError(f"到位超时；实际反馈 {actual}。命令仅发送一次，未重发。", 5)
        if feedback.sequence <= self.last_sequence:
            return False
        self.last_sequence = feedback.sequence
        close = all(name in feedback.positions and abs(feedback.positions[name] - target) <= self.plan.tolerance[name]
                    for name, target in zip(self.plan.names, self.plan.positions))
        if not close:
            self.settle_start = None
            self.settle_samples = 0
            return False
        if self.settle_start is None:
            self.settle_start = now
        self.settle_samples += 1
        return self.settle_samples >= 3 and now - self.settle_start >= 0.25


def execute_once(transport, plan: Plan, timeout: float) -> JointFeedback:
    """Transport owns ROS; there is exactly one publication, no retry path."""
    transport.check_execution(plan)
    sample = transport.feedback()
    for name, value in plan.current.items():
        if name in JOINTS and abs(sample.positions[name] - value) > math.radians(0.1):
            raise ToolError("准备期间机械臂位置发生变化，拒绝执行旧目标；请重新预览")
    if plan.kind == 'jog':
        target = dict(zip(plan.names, plan.positions))[plan.changed_joint]
        if abs(target - sample.positions[plan.changed_joint]) > math.radians(2) + 1e-12:
            raise ToolError('最新位置相对目标的偏移超过 2°，拒绝执行旧目标；请重新预览')
    sent_at = transport.monotonic()
    transport.publish_once(plan)
    monitor = MotionMonitor(plan, sample.sequence, sent_at, timeout)
    while True:
        transport.spin(0.02)
        sample = transport.feedback()
        transport.check_health(plan.kind)
        if monitor.observe(sample, transport.monotonic()):
            return sample
