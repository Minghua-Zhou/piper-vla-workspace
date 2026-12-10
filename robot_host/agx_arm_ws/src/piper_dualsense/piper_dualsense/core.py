"""Deterministic control law and interlocks, independent of ROS and hardware."""
from dataclasses import dataclass, field, replace
import math

NAMES = tuple(f'joint{i}' for i in range(1, 7)) + ('gripper',)
AXES = ('lx', 'ly', 'rx', 'ry', 'l2', 'r2', 'dx', 'dy')
BUTTONS = ('cross', 'circle', 'square', 'triangle', 'l1', 'r1',
           'create', 'options', 'ps', 'l3', 'r3')

# Local command ceilings, distinct from the manufacturer's hardware ratings.
# Defaults below are unchanged; higher rates require an explicit speed scale.
MAX_SPEED_SCALE = 10.0
MAX_JOINT_SPEED_DEG_S = 30.0
MAX_JOINT_ACCEL_DEG_S2 = 150.0
MAX_GRIPPER_SPEED_M_S = 0.05
MAX_GRIPPER_ACCEL_M_S2 = 0.25


@dataclass(frozen=True)
class Pad:
    axes: dict = field(default_factory=lambda: dict.fromkeys(AXES, 0.0))
    buttons: frozenset = frozenset()
    connected: bool = True

    def validate(self):
        if not self.connected:
            raise ValueError('手柄已断开；重新连接后必须重新启动')
        if set(self.axes) != set(AXES) or not self.buttons.issubset(BUTTONS):
            raise ValueError('手柄映射不完整或包含未知按键')
        for key, value in self.axes.items():
            lo = 0 if key in ('l2', 'r2') else -1
            if not math.isfinite(value) or not lo <= value <= 1:
                raise ValueError(f'手柄轴 {key} 无效：{value}')


@dataclass(frozen=True)
class Config:
    rate_hz: float = 50.0
    deadzone: float = 0.12
    joint_speed_deg_s: float = 3.0
    joint_accel_deg_s2: float = 15.0
    gripper_speed_m_s: float = 0.005
    gripper_accel_m_s2: float = 0.025
    fine_scale: float = 0.25
    lead_deg: float = 1.0
    gripper_lead_m: float = 0.003
    tracking_error_deg: float = 3.0
    max_dt: float = 0.1
    force_n: float = 1.0
    joint_guard_deg: float = 0.25
    feedback_tolerance_deg: float = 0.1

    def __post_init__(self):
        bounds = {
            'rate_hz': (20, 100), 'deadzone': (0.05, 0.3),
            'joint_speed_deg_s': (0.1, MAX_JOINT_SPEED_DEG_S),
            'joint_accel_deg_s2': (0.1, MAX_JOINT_ACCEL_DEG_S2),
            'gripper_speed_m_s': (0.0001, MAX_GRIPPER_SPEED_M_S),
            'gripper_accel_m_s2': (0.0001, MAX_GRIPPER_ACCEL_M_S2), 'fine_scale': (0.05, 1),
            'lead_deg': (0.1, 2), 'gripper_lead_m': (0.0001, 0.005),
            'tracking_error_deg': (0.5, 5), 'max_dt': (0.04, 0.15),
            'force_n': (0.5, 3),
            'joint_guard_deg': (0.1, 1), 'feedback_tolerance_deg': (0.01, 0.15),
        }
        for name, (lo, hi) in bounds.items():
            v = getattr(self, name)
            if isinstance(v, bool) or not math.isfinite(v) or not lo <= v <= hi:
                raise ValueError(f'{name} 必须在 [{lo}, {hi}] 内')
        if self.tracking_error_deg <= self.lead_deg:
            raise ValueError('tracking_error_deg 必须大于 lead_deg')


def scaled_config(config, scale):
    if isinstance(scale, bool) or not math.isfinite(scale) or not 0.25 <= scale <= MAX_SPEED_SCALE:
        raise ValueError(f'--speed/-s 必须在 0.25..{MAX_SPEED_SCALE:g} 内；最大 {MAX_SPEED_SCALE:g} 倍')
    # Absolute Config ceilings still apply to custom configurations multiplied
    # by a legal factor. Force, limits, watchdogs and tolerances never scale.
    return replace(config,
        joint_speed_deg_s=round(config.joint_speed_deg_s * scale, 12),
        joint_accel_deg_s2=round(config.joint_accel_deg_s2 * scale, 12),
        gripper_speed_m_s=round(config.gripper_speed_m_s * scale, 12),
        gripper_accel_m_s2=round(config.gripper_accel_m_s2 * scale, 12))


def deadband(x, width):
    return math.copysign((abs(x) - width) / (1 - width), x) if abs(x) > width else 0.0


def demands(pad, config):
    a = pad.axes
    d = lambda x: deadband(x, config.deadzone)
    # Positive Y is forward/up; linux_input performs the Y inversion once.
    return [d(a['lx']), d(a['ly']), a['dy'], d(a['rx']), d(a['ry']),
            a['dx'], d(a['r2']) - d(a['l2'])]


def neutral(pad, config):
    # Do not allow both triggers held to cancel each other during arming.
    return all(abs(x) <= config.deadzone for x in pad.axes.values())


def positions_checked(positions, limits, feedback_tolerance_deg=0):
    if set(positions) != set(NAMES):
        raise ValueError('需要按名称提供完整六轴和夹爪反馈')
    for name in NAMES:
        value = positions[name]
        lo, hi = limits[name]
        tolerance = math.radians(feedback_tolerance_deg) if name != 'gripper' else 0
        if not math.isfinite(value) or not lo - tolerance <= value <= hi + tolerance:
            raise ValueError(f'{name} 当前值 {value} 超出 [{lo}, {hi}]；需现场核实，禁止自动回零')


def boundary_recovery(measured, limits):
    """Build a bounded INWARD target, without changing the normal joint limits.

    For near-boundary feedback only; never recalibrates encoders or changes
    firmware limits. Preview and explicit execution are separate CLI steps.
    """
    if set(measured) != set(NAMES):
        raise ValueError('恢复需要完整七维反馈')
    target = dict(measured)
    changes = {}
    for name in NAMES:
        value = measured[name]
        lo, hi = limits[name]
        if not math.isfinite(value):
            raise ValueError('恢复反馈包含非有限值')
        if lo <= value <= hi:
            continue
        outside = max(lo - value, value - hi)
        if name == 'gripper' or outside > math.radians(0.25):
            raise ValueError(f'{name} 超限不满足微小边界恢复条件（最多 0.25°，夹爪不自动恢复）')
        target[name] = lo + math.radians(0.2) if value < lo else hi - math.radians(0.2)
        delta = target[name] - value
        if abs(delta) > math.radians(0.5):
            raise ValueError('恢复增量超过 0.5°；拒绝动作')
        changes[name] = {'current_deg': math.degrees(value),
                         'target_deg': math.degrees(target[name]), 'delta_deg': math.degrees(delta)}
    positions_checked(target, limits)
    return target, changes


@dataclass
class Output:
    state: str
    target: dict | None = None
    reason: str = ''
    stop: bool = False
    limited: tuple = ()


class Controller:
    def __init__(self, limits, config=Config()):
        self.limits = limits
        self.config = config
        self.state = 'DISARMED'
        self.target = None
        self.velocity = [0.0] * 7
        self.previous_buttons = frozenset()
        self.clutch_blocked = False

    def fault(self, reason):
        self.state = 'FAULT'
        self.target = None
        self.velocity = [0.0] * 7
        return Output(self.state, reason=reason, stop=True)

    def tick(self, pad, measured, dt, health_problem=''):
        if self.state == 'FAULT':
            return Output('FAULT', reason='故障已锁存；排查后重新启动')
        try:
            pad.validate()
        except (ValueError, TypeError) as e:
            return self.fault(str(e))
        rising = pad.buttons - self.previous_buttons
        self.previous_buttons = pad.buttons
        if pad.buttons.intersection(('circle', 'ps')):
            return self.fault('手柄软件停止键')
        if not math.isfinite(dt) or not 0 < dt <= self.config.max_dt:
            return self.fault(f'控制循环间隔异常：{dt:.4f}s')
        if health_problem:
            if self.state in ('READY', 'ACTIVE'):
                return self.fault(health_problem)
            return Output(self.state, reason=health_problem)
        try:
            positions_checked(measured, self.limits, self.config.feedback_tolerance_deg)
        except (ValueError, TypeError) as e:
            if self.state in ('READY', 'ACTIVE'):
                return self.fault(str(e))
            return Output(self.state, reason=str(e))
        if 'create' in rising:
            was_active = self.state == 'ACTIVE'
            self.state = 'DISARMED'
            self.target = None
            self.velocity = [0.0] * 7
            hold = {n: max(self.limits[n][0], min(self.limits[n][1], measured[n])) for n in NAMES}
            return Output(self.state, hold if was_active else None, '已取消遥操作')
        if 'options' in rising:
            if self.state == 'DISARMED':
                # Unlocking never publishes a target. Requiring perfect analog
                # centering here made Options appear unreliable in field use;
                # keep the neutral interlock at the actual L1 engagement.
                if 'l1' in pad.buttons:
                    return Output(self.state, reason='解锁时请先松开 L1，再按 Options')
                self.state = 'READY'
                self.clutch_blocked = False
                return Output(self.state, reason='已解锁；居中按住 L1 后再移动摇杆')
        if self.state == 'DISARMED':
            return Output(self.state, reason='按 Options 解锁')
        if 'l1' not in pad.buttons:
            was_active = self.state == 'ACTIVE'
            self.state = 'READY'
            self.clutch_blocked = False
            self.target = None
            self.velocity = [0.0] * 7
            hold = {n: max(self.limits[n][0], min(self.limits[n][1], measured[n])) for n in NAMES}
            return Output(self.state, hold if was_active else None, '松手保持')
        if self.state == 'READY':
            if not neutral(pad, self.config):
                self.clutch_blocked = True
                return Output(self.state, reason='L1 已按住：将摇杆回中并松开扳机，即可接合')
            self.clutch_blocked = False
            self.target = {n: max(self.limits[n][0], min(self.limits[n][1], measured[n])) for n in NAMES}
            self.state = 'ACTIVE'
            return Output(self.state, dict(self.target), '离合接合')
        if any(abs(self.target[n] - measured[n]) > math.radians(self.config.tracking_error_deg)
               for n in NAMES[:6]):
            return self.fault('目标与实际关节跟踪误差过大')
        demand = demands(pad, self.config)
        scale = self.config.fine_scale if 'r1' in pad.buttons else 1.0
        limited = []
        for i, name in enumerate(NAMES):
            is_gripper = i == 6
            vmax = self.config.gripper_speed_m_s if is_gripper else math.radians(self.config.joint_speed_deg_s)
            accel = self.config.gripper_accel_m_s2 if is_gripper else math.radians(self.config.joint_accel_deg_s2)
            wanted = demand[i] * vmax * scale
            lo, hi = self.limits[name]
            guard = 0 if is_gripper else math.radians(self.config.joint_guard_deg)
            # Keep new motion away from hard limits. An initial pose within the
            # guard can hold or move inward, without a forced pose jump.
            if self.target[name] <= lo + guard and wanted < 0:
                wanted = 0
                limited.append(name)
            if self.target[name] >= hi - guard and wanted > 0:
                wanted = 0
                limited.append(name)
            # Neutral input stops integration immediately, rather than coasting.
            if wanted == 0:
                self.velocity[i] = 0.0
            else:
                change = max(-accel * dt, min(accel * dt, wanted - self.velocity[i]))
                self.velocity[i] += change
            delta = self.velocity[i] * dt
            lead = self.config.gripper_lead_m if is_gripper else math.radians(self.config.lead_deg)
            old = self.target[name]
            proposed = old + delta
            if not is_gripper:
                lo = min(lo + guard, old)
                hi = max(hi - guard, old)
            # A lagging measurement must never pull a target backwards with an
            # unbounded jump: use the allowed interval AND the per-cycle slew.
            lower = max(lo, old - vmax * dt, measured[name] - lead)
            upper = min(hi, old + vmax * dt, measured[name] + lead)
            if lower > upper:
                return self.fault(f'{name} 反馈变化超出目标跟随窗口')
            clipped = max(lower, min(upper, proposed))
            if abs(clipped - proposed) > 1e-12:
                limited.append(name)
                self.velocity[i] = 0.0
            self.target[name] = clipped
        return Output(self.state, dict(self.target), limited=tuple(limited))
