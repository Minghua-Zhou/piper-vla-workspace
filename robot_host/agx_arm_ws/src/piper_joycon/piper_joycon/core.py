"""Bounded Cartesian control and clutch state, independent of ROS/HID."""
from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial.transform import Rotation

from piper_dualsense.core import NAMES, positions_checked, deadband
from .input_policy import INPUT_HOLD_S, DEFAULT_INPUT_TIMEOUT_S, input_timeout
from .kinematics import checked_vector

BUTTONS = frozenset(('y', 'x', 'b', 'a', 'sr', 'sl', 'r', 'zr', 'plus', 'stick', 'home'))


@dataclass(frozen=True)
class Config:
    speed_scale: float = 1.
    rate_hz: float = 50.
    deadzone: float = .15
    gripper_open_m: float = .07
    force_n: float = 1.
    joint_margin_deg: float = 1.
    orientation_gain: float = 1.
    rotation_deadzone_deg: float = 1.
    clutch_settle_s: float = .3
    rotation_filter_s: float = .06
    translation_frame: str = 'hand'
    hand_reference: str = 'arm'
    translation_attitude: str = 'free'
    attitude_quiet_s: float = .35
    attitude_motion_deg: float = .1
    input_timeout_s: float = DEFAULT_INPUT_TIMEOUT_S

    def __post_init__(self):
        for name, lo, hi in (('speed_scale', .25, 10), ('rate_hz', 50, 50),
                             ('deadzone', .1, .3), ('gripper_open_m', .005, .1),
                             ('force_n', .5, 3), ('joint_margin_deg', .1, 5.),
                             ('orientation_gain', .25, 4.), ('rotation_deadzone_deg', .2, 5.),
                             ('clutch_settle_s', .1, 1.), ('rotation_filter_s', .02, .2),
                             ('attitude_quiet_s', .1, 1.), ('attitude_motion_deg', .05, 1.)):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or not lo <= value <= hi:
                raise ValueError(f'{name} 必须在 [{lo}, {hi}] 内')
        if self.translation_frame not in ('hand', 'base'):
            raise ValueError('translation_frame 必须为 hand 或 base')
        if self.hand_reference not in ('arm', 'tool'):
            raise ValueError('hand_reference 必须为 arm 或 tool')
        if self.translation_attitude not in ('free', 'hold'):
            raise ValueError('translation_attitude 必须为 free 或 hold')
        input_timeout(self.input_timeout_s)

    @property
    def joint_speed(self):
        return math.radians(3*self.speed_scale)

    @property
    def joint_accel(self):
        return math.radians(15*self.speed_scale)

    @property
    def translation_speed(self):
        return .025*self.speed_scale

    @property
    def rotation_speed(self):
        return math.radians(min(60., 20*self.speed_scale))

    @property
    def gripper_speed(self):
        return .005*self.speed_scale


@dataclass
class Output:
    state: str
    target: dict | None = None
    reason: str = ''
    stop: bool = False
    close_gate: bool = False


class Controller:
    def __init__(self, model, limits, config=Config()):
        self.model, self.limits, self.config = model, limits, config
        self.state = 'LOCKED'
        self.buttons = frozenset()
        self.last_orientation = Rotation.identity()
        self.sensor_anchor = Rotation.identity()
        self.robot_anchor = Rotation.identity()
        self.target = None
        self.velocity = np.zeros(7)
        self.clutch_blocked = False
        self.anchor = None
        self.gripper_goal = 0.
        self.gripper_running = False
        self.gripper_phase = 'HOLD'
        self.sequence = 0
        self.input_stamp = None
        self.input_gap_count = None
        self.input_paused = False
        self.input_hold_target = None
        self.control_mode = 'rotation'
        self.was_translating = False
        self.position_reference = None
        self.posture_reference = None
        self.translation_orientation = None
        self.hand_translation_anchor = Rotation.identity()
        self.hand_translation_basis = np.eye(3)
        self.attitude_active = False
        self.attitude_basis = np.eye(3)
        self.hand_motion_probe = Rotation.identity()
        self.last_hand_motion = 0.
        self.diagnostics = {}
        self.motion_limits = {n: (lo+math.radians(config.joint_margin_deg), hi-math.radians(config.joint_margin_deg))
                              if n != 'gripper' else (lo, hi) for n, (lo, hi) in limits.items()}
        self.filtered_orientation = Rotation.identity()
        self.settle_until = 0.

    def capture_rotation_reference(self, orientation, pose, now=0.):
        self.sensor_anchor = orientation
        self.filtered_orientation = orientation
        self.robot_anchor = Rotation.from_matrix(pose[:3, :3])
        self.attitude_active = False
        self.hand_motion_probe = orientation
        self.last_hand_motion = now

    @staticmethod
    def direction_basis(forward, fallback_left):
        forward = np.array(forward, dtype=float, copy=True)
        forward /= np.linalg.norm(forward)
        left = np.cross(np.array([0., 0., 1.]), forward)
        if np.linalg.norm(left) < 1e-6:
            left = np.array(fallback_left, dtype=float, copy=True)
        left -= forward*np.dot(left, forward)
        left /= np.linalg.norm(left)
        up = np.cross(forward, left)
        up /= np.linalg.norm(up)
        return np.column_stack([forward, left, up])

    def capture_translation_reference(self, orientation, q):
        """Pair the current grip with the robot's current travel frame.

        A comfortable initial hand yaw/tilt must not turn an intended forward
        jog into a lateral path. Only subsequent hand rotation changes it.
        """
        pose = self.model.fk(q)
        wrist = self.model.control_pose(q, True)[:3, 3]
        radial = np.array([wrist[0], wrist[1], 0.])
        if np.linalg.norm(radial) < 1e-6:
            radial = np.array([pose[0, 2], pose[1, 2], 0.])
        if np.linalg.norm(radial) < 1e-6:
            radial = np.array([1., 0., 0.])
        radial /= np.linalg.norm(radial)
        forward = pose[:3, 2].copy() if self.config.hand_reference == 'tool' else radial
        self.hand_translation_basis = self.direction_basis(forward, [-radial[1], radial[0], 0.])
        self.hand_translation_anchor = orientation

    def attitude_target(self, pose, translating, settling, now):
        """Apply an angle task only for deliberate rotation, not every ZR press.

        Translation is free by default. Quieting the hand during translation
        cancels pending attitude catch-up, without resetting the stick frame.
        """
        current = Rotation.from_matrix(pose[:3, :3])
        if settling:
            return current, False, np.zeros(3), 'clutch_settling'
        probe_angle = (self.hand_motion_probe.inv()*self.filtered_orientation).magnitude()
        if probe_angle >= math.radians(self.config.attitude_motion_deg):
            self.hand_motion_probe = self.filtered_orientation
            self.last_hand_motion = now
        event = ''
        if (self.config.translation_attitude == 'free' and translating and self.attitude_active and
                now-self.last_hand_motion >= self.config.attitude_quiet_s):
            self.attitude_active = False
            self.sensor_anchor = self.filtered_orientation
            self.hand_motion_probe = self.filtered_orientation
            self.robot_anchor = current
            self.velocity[:6] = 0.  # A task change may stop before a smooth ramp.
            event = 'position_only_resumed'
        # Express the rotation in the grip's local reference, then map all
        # three components into the tool's forward/left/up reference. A tool
        # pointing inward must not receive the outward frame's pitch sign.
        hand_delta = (self.sensor_anchor.inv()*self.filtered_orientation).as_rotvec()
        amount = float(np.linalg.norm(hand_delta))
        if not self.attitude_active and amount > math.radians(self.config.rotation_deadzone_deg):
            self.attitude_active = True
            self.robot_anchor = current
            self.attitude_basis = self.direction_basis(pose[:3, 2], self.hand_translation_basis[:, 1])
            self.last_hand_motion = now
            event = 'rotation_intent_started'
        if self.attitude_active:
            mapped = (self.config.orientation_gain*amount
                      if amount > math.radians(self.config.rotation_deadzone_deg) else 0.)
            scaled = hand_delta*(min(math.radians(179), mapped)/amount) if amount else hand_delta
            requested = Rotation.from_rotvec(self.attitude_basis @ scaled)*self.robot_anchor
            return requested, True, hand_delta, event
        if self.config.translation_attitude == 'hold':
            return self.robot_anchor, True, hand_delta, event
        return current, False, hand_delta, event

    def fault(self, reason):
        self.state = 'FAULT'
        self.target = None
        self.velocity[:] = 0
        self.gripper_running = False
        self.gripper_phase = 'HOLD'
        return Output('FAULT', reason=reason, stop=True, close_gate=True)

    def pause_input(self, current, orientation):
        """Freeze a measured full target once, cancelling all pending input."""
        if not self.input_paused:
            self.input_paused = True
            self.input_hold_target = self._legal_target(current) if self.state != 'LOCKED' else None
            if self.state != 'LOCKED':
                self.state = 'READY'
            self.target = (np.array([self.input_hold_target[n] for n in NAMES])
                           if self.input_hold_target is not None else None)
            self.velocity[:] = 0.
            self.gripper_goal = float(np.clip(current[6], *self.limits['gripper']))
            self.gripper_running = False
            self.gripper_phase = 'HOLD'
        self.last_orientation = orientation
        self.filtered_orientation = orientation
        self.diagnostics.update(input_paused=True, gripper_phase='HOLD')
        if self.target is not None and (np.max(np.abs(self.target[:6]-current[:6])) > math.radians(3) or
                                        abs(self.target[6]-current[6]) > .01):
            return self.fault('输入暂停期间保持目标与反馈偏差过大')
        return Output(self.state, self.input_hold_target,
                      '输入暂停，机械臂保持当前位置。请松开 ZR 和其他按键，让摇杆回中；看到“输入恢复”后再操作。')

    def tick(self, frame, measured, dt, now, problem=''):
        self.diagnostics = {}
        if self.state == 'FAULT':
            return Output('FAULT', reason='故障已锁存，需要重启', stop=True, close_gate=True)
        try:
            if problem:
                raise ValueError(problem)
            if frame is None or not frame.calibrated:
                raise ValueError('Joy-Con 尚未完成静止标定')
            input_age = now-frame.stamp
            if not math.isfinite(input_age) or input_age < 0:
                raise ValueError('Joy-Con 输入时间戳无效或晚于当前时间')
            if input_age > self.config.input_timeout_s:
                raise ValueError(f'Joy-Con 连续 {input_age:.2f} 秒无新报告，超过 {self.config.input_timeout_s:g} 秒超时')
            if type(frame.seq) is not int or frame.seq < 1 or not frame.buttons.issubset(BUTTONS):
                raise ValueError('输入序号/按键无效')
            if frame.seq < self.sequence:
                raise ValueError('Joy-Con 输入序号倒退')
            input_gap = frame.stamp-self.input_stamp if self.input_stamp is not None else 0.
            if input_gap < 0 or (frame.seq == self.sequence and input_gap != 0):
                raise ValueError('Joy-Con 输入时间戳倒退或相同序号被重新打时间戳')
            if input_gap > self.config.input_timeout_s:
                raise ValueError(f'Joy-Con 两次报告间隔 {input_gap:.2f} 秒，超过 {self.config.input_timeout_s:g} 秒超时')
            gap_count = getattr(frame, 'gap_count', None)
            if gap_count is None:
                if self.input_gap_count is not None:
                    raise ValueError('Joy-Con 原始报告间隔计数缺失')
                raw_gap_detected = input_gap > INPUT_HOLD_S
            else:
                if (type(gap_count) is not int or gap_count < 0 or
                        (self.input_gap_count is not None and
                         (gap_count < self.input_gap_count or
                          (frame.seq == self.sequence and gap_count != self.input_gap_count)))):
                    raise ValueError('Joy-Con 原始报告间隔计数无效或倒退')
                raw_gap_detected = gap_count > (self.input_gap_count or 0)
                self.input_gap_count = gap_count
            self.sequence = frame.seq
            self.input_stamp = frame.stamp
            stick = checked_vector(frame.stick, 2)
            quat = checked_vector(frame.orientation, 4)
            if np.max(np.abs(stick)) > 1 or abs(np.linalg.norm(quat)-1) > 1e-3:
                raise ValueError('摇杆/四元数无效')
            if not math.isfinite(dt) or not 0 < dt <= .1:
                raise ValueError('控制循环超过 0.1 秒或时间间隔无效')
            positions_checked(measured, self.limits, feedback_tolerance_deg=.1)
        except (ValueError, TypeError, AttributeError) as e:
            return self.fault(str(e))
        orientation = Rotation.from_quat(quat)
        if 'home' in frame.buttons:
            return self.fault('HOME 软件停止')
        current = np.array([measured[n] for n in NAMES])
        self.diagnostics.update(input_age_s=input_age, input_gap_s=input_gap,
                                snapshot_gap_s=input_gap, raw_gap_count=gap_count,
                                raw_gap_detected=raw_gap_detected,
                                input_timeout_s=self.config.input_timeout_s, input_paused=False)
        # Snapshot stamps can span a service handshake while the reader keeps
        # accepting fresh reports. Only reader-observed gaps or a stale latest
        # report pause live control; never discard a real gap hidden by a burst.
        if input_age > INPUT_HOLD_S or raw_gap_detected:
            self.buttons = frame.buttons
            return self.pause_input(current, orientation)
        if self.input_paused:
            # Never resume a held ZR/stick/A command after a missing interval.
            # Only a genuinely neutral new report rearms the current session.
            self.buttons = frame.buttons
            if frame.buttons or np.max(np.abs(stick)) > self.config.deadzone:
                return self.pause_input(current, orientation)
            hold = self._legal_target(current) if self.state != 'LOCKED' else None
            self.input_paused = False
            self.input_hold_target = None
            self.target = np.array([hold[n] for n in NAMES]) if hold is not None else None
            self.velocity[:] = 0.
            self.gripper_goal = float(np.clip(current[6], *self.limits['gripper']))
            self.last_orientation = self.filtered_orientation = orientation
            return Output(self.state, hold, reason=('输入恢复；按 + 解锁' if self.state == 'LOCKED' else
                                                    '输入恢复；已按当前姿态重置参考，可重新操作'))
        rising, self.buttons = frame.buttons-self.buttons, frame.buttons
        neutral = np.max(np.abs(stick)) <= self.config.deadzone and not frame.buttons & {'r', 'stick', 'a', 'x', 'b'}
        if 'plus' in rising:
            if self.state != 'LOCKED':
                self.state, self.target = 'LOCKED', None
                self.velocity[:] = 0
                self.gripper_running = False
                self.gripper_phase = 'HOLD'
                return Output('LOCKED', reason='+ 重新锁定', close_gate=True)
            if neutral and frame.buttons == {'plus'}:
                self.state = 'READY'
                self.clutch_blocked = False
                self.posture_reference = np.array([self._legal_target(current)[n] for n in NAMES[:6]])
                return Output('READY', reason='解锁成功；按住 ZR，摇杆平移与体感转腕同时生效')
            return Output('LOCKED', reason='解锁时需松开 ZR/其他按钮并居中摇杆')
        if self.state == 'LOCKED':
            self.last_orientation = orientation
            self.filtered_orientation = orientation
            return Output('LOCKED', reason='按 + 解锁')
        gripper_action = ''
        if 'a' in rising:
            # After a lock/hold, infer the first direction from fresh jaw feedback.
            # Once latched, reverse the requested endpoint even partway through a stroke.
            was_open = (self.gripper_phase == 'OPEN' or
                        (self.gripper_phase == 'HOLD' and current[6] >= self.config.gripper_open_m / 2))
            self.gripper_phase = 'CLOSE' if was_open else 'OPEN'
            self.gripper_goal = 0. if was_open else self.config.gripper_open_m
            gripper_action = '夹爪闭合' if was_open else '夹爪张开'
        self.gripper_running = (self.gripper_phase != 'HOLD' and
                                (self.target is None or abs(self.target[6] - self.gripper_goal) > 1e-8
                                 or abs(current[6] - self.gripper_goal) >= .0005))
        rotation_enabled = 'zr' in frame.buttons
        translation_stick = stick if rotation_enabled else np.zeros(2)
        # Upstream pure_dx: X wins if both X and B are held. This is a fixed
        # base-X jog, independent of the hand-oriented stick and of ZR.
        fixed_x = 1. if 'x' in frame.buttons else -1. if 'b' in frame.buttons else 0.
        translation_input = bool(np.max(np.abs(translation_stick)) > self.config.deadzone or
                                 frame.buttons & {'r', 'stick'} or fixed_x)
        rolling_input = bool(frame.buttons & {'sl', 'sr'})
        self.diagnostics.update(gripper_phase=self.gripper_phase,
                                fixed_x_input=fixed_x)
        if not (translation_input or rolling_input or rotation_enabled or self.gripper_running):
            send_hold = self.state == 'ACTIVE' or self.target is None
            self.state, self.clutch_blocked = 'READY', False
            self.last_orientation = orientation
            self.filtered_orientation = orientation
            self.velocity[:] = 0
            hold = self._legal_target(current)
            self.target = current.copy()
            if self.gripper_phase == 'HOLD':
                self.gripper_goal = current[6]
            else:
                hold['gripper'] = self.gripper_goal
                self.target[6] = self.gripper_goal
            return Output('READY', hold if send_hold else None, reason=gripper_action or
                          '输入松开，保持；ZR 联合摇杆/体感，X/B 固定 X 前后')
        if self.state != 'ACTIVE':
            self.state = 'ACTIVE'
            self.target = np.array([self._legal_target(current)[n] for n in NAMES])
            if self.posture_reference is None:
                self.posture_reference = self.target[:6].copy()
            if self.gripper_phase == 'HOLD':
                self.gripper_goal = current[6]
            self.anchor = self.model.fk(self.target[:6])[:3, 3].copy()
            self.sensor_anchor = orientation
            self.robot_anchor = Rotation.from_matrix(self.model.fk(self.target[:6])[:3, :3])
            self.control_mode = 'rotation'
            self.position_reference = self.model.control_pose(self.target[:6], True)[:3, 3].copy()
            self.translation_orientation = self.robot_anchor
            self.velocity[:] = 0
            self.last_orientation = orientation
            self.filtered_orientation = orientation
            self.settle_until = now+self.config.clutch_settle_s
        if np.max(np.abs(self.target[:6]-current[:6])) > math.radians(3) or abs(self.target[6]-current[6]) > .01:
            return self.fault('目标与真实反馈偏差过大')
        fine = .25 if 'y' in frame.buttons else 1.
        current_pose = self.model.fk(self.target[:6])
        desired = current_pose.copy()
        # ZR uses one paired frame for the entire clutch interval. Capture it
        # BEFORE transforming this tick's stick, not after generating a target.
        rolling = rolling_input
        rotating = rotation_enabled and not rolling
        # One ZR Cartesian mode accepts position and intentional orientation.
        # Travel stays paired; free-translation quieting may release attitude.
        delta = (self.last_orientation.inv()*orientation).as_rotvec()
        self.last_orientation = orientation
        if rotating and np.linalg.norm(delta) > math.radians(30):
            return self.fault('单次体感姿态跳变超过 30°')
        filtered_delta = (self.filtered_orientation.inv()*orientation).as_rotvec()
        self.filtered_orientation *= Rotation.from_rotvec(filtered_delta*dt/(self.config.rotation_filter_s+dt))
        mode = 'roll' if rolling else 'cartesian' if rotation_enabled else 'translation' if translation_input else 'gripper'
        if mode != self.control_mode:
            self.control_mode = mode
            if mode == 'gripper':
                held = self._legal_target(current)
                self.target[:6] = [held[n] for n in NAMES[:6]]
                current_pose = self.model.fk(self.target[:6])
                desired = current_pose.copy()
            self.sensor_anchor = orientation
            self.robot_anchor = Rotation.from_matrix(current_pose[:3, :3])
            self.translation_orientation = self.robot_anchor
            self.position_reference = self.model.control_pose(self.target[:6], rotating)[:3, 3].copy()
            self.was_translating = False
            self.velocity[:6] = 0.
            self.capture_rotation_reference(orientation, current_pose, now)
            if rotating:
                self.capture_translation_reference(orientation, self.target[:6])
            self.settle_until = now+self.config.clutch_settle_s
        settling = rotating and now < self.settle_until
        if settling:
            # The two references settle together after the trigger press.
            # Do not retain a program-start yaw for translation while using
            # a fresh clutch-relative anchor for wrist orientation.
            self.capture_rotation_reference(orientation, current_pose, now)
            self.hand_translation_anchor = orientation
            if not translation_input:
                self.velocity[:6] = 0.
        direction = np.array([deadband(translation_stick[1], self.config.deadzone),
                              -deadband(translation_stick[0], self.config.deadzone), 0.])
        if self.config.translation_frame == 'hand':
            # Hand-local gesture axes are mapped into the chosen travel basis.
            relative_hand = self.hand_translation_anchor.inv()*self.filtered_orientation
            direction = self.hand_translation_basis @ relative_hand.apply(direction)
        direction[0] += fixed_x
        direction[2] += float('r' in frame.buttons)-float('stick' in frame.buttons)
        direction /= max(1., np.linalg.norm(direction))
        translating = bool(np.linalg.norm(direction) > 0) and not rolling
        control_position = self.model.control_pose(self.target[:6], rotating)[:3, 3]
        if self.was_translating and not translating:
            # Releasing only the stick holds the achieved wrist position but
            # leaves the ZR orientation anchor intact for uninterrupted turning.
            self.position_reference = control_position.copy()
        self.was_translating = translating
        desired[:3, 3] = control_position
        if translating:
            # Advance the path reference only by achieved progress along the
            # requested line. Retain perpendicular error so approximation in
            # one servo step cannot accumulate into a diagonal drift.
            self.position_reference += direction*(np.dot(control_position-self.position_reference, direction)/np.dot(direction, direction))
            desired[:3, 3] = self.position_reference+direction*self.config.translation_speed*fine*dt
        elif rotating:
            correction = self.position_reference-control_position
            correction *= min(1., .02*dt/max(1e-12, np.linalg.norm(correction)))
            desired[:3, 3] += correction
        orientation_control = self.config.translation_attitude == 'hold'
        hand_delta = np.zeros(3)
        attitude_event = ''
        if rotating:
            requested, orientation_control, hand_delta, attitude_event = self.attitude_target(
                current_pose, translating, settling, now)
        elif translating:
            # X/B and R/stick-click can jog without engaging ZR orientation.
            requested = (self.translation_orientation if orientation_control else
                         Rotation.from_matrix(current_pose[:3, :3]))
        else:
            # Dedicated J6 buttons: keep the other five joint targets and the
            # current gripper goal; hand tilt cannot affect this operation.
            requested = Rotation.from_matrix(current_pose[:3, :3])
        delta = (Rotation.from_matrix(desired[:3, :3]).inv()*requested).as_rotvec()
        norm = np.linalg.norm(delta)
        if norm:
            gain = 4.
            delta *= min(1., gain*dt, self.config.rotation_speed*dt/norm)*fine
        desired[:3, :3] = desired[:3, :3] @ Rotation.from_rotvec(delta).as_matrix()
        reason = ''
        proposed = self.target.copy()
        lead = np.r_[np.full(6, math.radians(1)), .003]
        speed = np.r_[np.full(6, self.config.joint_speed), self.config.gripper_speed]*fine
        accel = np.r_[np.full(6, self.config.joint_accel), .025*self.config.speed_scale]*fine
        lower = np.maximum(np.array([self.limits[n][0] for n in NAMES]), current-lead)
        upper = np.minimum(np.array([self.limits[n][1] for n in NAMES]), current+lead)
        # If initially inside the 1deg guard band, hold that position or move
        # inward; do not jump to the new software boundary on takeover.
        soft_lower = np.array([self.motion_limits[n][0] for n in NAMES])
        soft_upper = np.array([self.motion_limits[n][1] for n in NAMES])
        lower = np.maximum(lower, np.minimum(soft_lower, self.target))
        upper = np.minimum(upper, np.maximum(soft_upper, self.target))
        low_step = np.maximum(lower[:6]-self.target[:6], -speed[:6]*dt)
        high_step = np.minimum(upper[:6]-self.target[:6], speed[:6]*dt)
        low_step = np.maximum(low_step, (self.velocity[:6]-accel[:6]*dt)*dt)
        high_step = np.minimum(high_step, (self.velocity[:6]+accel[:6]*dt)*dt)
        ik_diagnostics = {}
        if rolling:
            sign = float('sr' in frame.buttons)-float('sl' in frame.buttons)
            desired_velocity = sign*speed[5]
            velocity = self.velocity[5]+np.clip(desired_velocity-self.velocity[5], -accel[5]*dt, accel[5]*dt)
            if not sign:
                velocity = 0.
            if low_step[5] <= high_step[5]:
                proposed[5] += float(np.clip(velocity*dt, low_step[5], high_step[5]))
            else:
                reason = 'J6 到达关节软限位，保持'
        elif settling and not translating:
            reason = '体感接管缓冲：以当前握姿归零'
        elif mode == 'gripper':
            proposed[:6] = self.target[:6]
            self.velocity[:6] = 0.
        elif rotating and not orientation_control and not translating:
            reason = 'ZR 已接管：推杆控制平移，主动转柄才控制朝向'
            self.velocity[:6] = 0.
        else:
            solution = self.model.servo_step(desired, self.target[:6], low_step, high_step,
                rotation_priority=rotating, wrist_pivot=rotating,
                posture_reference=self.posture_reference, previous_step=self.velocity[:6]*dt,
                orientation_control=orientation_control)
            ik_diagnostics = getattr(solution, 'diagnostics', {})
            if solution.success:
                proposed[:6] = solution.q
            else:
                reason = '当前方向受关节/奇异位形约束，保持六轴；可松开 ZR 重新接管'
        proposed[6] = self.gripper_goal
        error = proposed-self.target
        step = error.copy()
        wanted_gripper = np.sign(error[6])*min(speed[6], math.sqrt(2*accel[6]*abs(error[6])))
        gripper_velocity = self.velocity[6]+np.clip(wanted_gripper-self.velocity[6], -accel[6]*dt, accel[6]*dt)
        step[6] = gripper_velocity*dt
        if abs(step[6]) > abs(error[6]) and step[6]*error[6] >= 0:
            step[6] = error[6]
        if reason:
            step[:6] = 0.  # protective hold takes priority over a smooth ramp
        new = self.target+step
        new[6] = np.clip(new[6], lower[6], upper[6])
        if rolling and self.posture_reference is not None:
            # An explicit SL/SR adjustment is intentional. Don't let the soft
            # posture preference subsequently undo the user's manual J6 jog.
            self.posture_reference[5] = new[5]
        if reason:
            self.position_reference = self.model.control_pose(new[:6], rotating)[:3, 3].copy()
        result_pose = self.model.fk(new[:6])
        self.diagnostics = dict(mode=mode, tcp_target_m=result_pose[:3, 3].tolist(),
            translating=translating, rotating=rotating and self.attitude_active,
            clutched=rotating, orientation_control=orientation_control,
            attitude_active=self.attitude_active if rotating else False,
            attitude_event=attitude_event, hand_local_rotvec_deg=np.rad2deg(hand_delta).tolist(),
            attitude_basis_base=self.attitude_basis.tolist(),
            translation_attitude=self.config.translation_attitude,
            simultaneous_inputs=translating and rotating and orientation_control,
            control_point='joint5_wrist_center' if rotating else 'tcp',
            control_target_m=desired[:3, 3].tolist(),
            input_age_s=input_age, input_gap_s=input_gap, input_paused=False,
            snapshot_gap_s=input_gap, raw_gap_count=gap_count,
            raw_gap_detected=raw_gap_detected,
            rotation_pivot='joint5_wrist_center' if rotating else 'joint6_axis' if rolling else None,
            rotation_axis='tool_forward_left_up' if rotating and orientation_control else None,
            orientation_gain=self.config.orientation_gain, settling=settling,
            translation_frame=self.config.translation_frame,
            hand_reference=self.config.hand_reference,
            hand_translation_basis_base=self.hand_translation_basis.tolist(),
            translation_direction_base=direction.tolist(),
            hand_translation_anchor_xyzw=self.hand_translation_anchor.as_quat().tolist(),
            gripper_phase=self.gripper_phase,
            gripper_goal_m=self.gripper_goal,
            fixed_x_input=fixed_x, fixed_x_frame='base',
            joint6_step_deg=math.degrees(new[5]-self.target[5]),
            ik_policy='whole_arm_pose_first' if orientation_control else 'position_only_minimum_motion', ik=ik_diagnostics,
            requested_rotation_error_deg=math.degrees((Rotation.from_matrix(current_pose[:3,:3]).inv()*requested).magnitude()),
            accepted_tcp_step_mm=((result_pose[:3, 3]-current_pose[:3, 3])*1000).tolist(),
            accepted_rotation_step_deg=math.degrees(Rotation.from_matrix(result_pose[:3,:3] @ current_pose[:3,:3].T).magnitude()))
        self.velocity = (new-self.target)/dt
        self.target = new
        return Output('ACTIVE', self._legal_target(new), reason or gripper_action)

    def _legal_target(self, values):
        return {n: float(np.clip(values[i], *self.limits[n])) for i, n in enumerate(NAMES)}
