"""Joy-Con controller tests use a distinct name alongside the existing suite."""
from dataclasses import replace
import math
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from piper_dualsense.core import NAMES
from piper_dualsense.host import profile_and_limits
from piper_joycon.core import Config, Controller
from piper_joycon.hid_input import Frame
from piper_joycon.kinematics import PiperKinematics, IKResult


class Harness:
    def __init__(self, scale=1.):
        self.limits = profile_and_limits()[1]
        self.model = PiperKinematics(self.limits)
        self.controller = Controller(self.model, self.limits, Config(speed_scale=scale))
        self.measured = dict(zip(NAMES, [0., .65, -.9, .1, .35, 0., .025]))
        self.now, self.seq = 0., 0
        self.rotation = Rotation.identity()

    def tick(self, buttons=(), stick=(0., 0.), follow=True, **overrides):
        self.now += .02
        self.seq += 1
        frame = Frame(self.now, self.seq, tuple(self.rotation.as_quat()), stick, frozenset(buttons))
        frame = replace(frame, **overrides)
        out = self.controller.tick(frame, self.measured, .02, self.now)
        if follow and out.target:
            self.measured = dict(out.target)
        return out

    def engage(self):
        assert self.tick(['plus']).state == 'READY'
        assert self.tick().state == 'READY'
        assert self.tick(['zr']).state == 'ACTIVE'


def test_no_automatic_unlock_and_no_initial_pose_jump():
    h = Harness()
    before = dict(h.measured)
    assert h.tick(['zr']).target is None
    h.engage()
    assert h.measured == before


def test_offcentre_clutch_requires_release():
    h = Harness()
    h.tick(['plus'])
    assert h.tick(['zr'], (.5, 0)).state == 'READY'
    assert h.tick(['zr']).state == 'READY'
    h.tick()
    assert h.tick(['zr']).state == 'ACTIVE'


def test_plus_hold_does_not_repeat_toggle():
    h = Harness()
    assert h.tick(['plus']).state == 'READY'
    assert h.tick(['plus']).state == 'READY'
    h.tick()
    out = h.tick(['plus'])
    assert out.state == 'LOCKED' and out.close_gate


def test_release_holds_measured_and_reanchors_rotation():
    h = Harness()
    h.engage()
    h.tick(['zr'], (0, .8))
    before = dict(h.measured)
    assert h.tick().target == before
    h.rotation = Rotation.from_euler('xyz', [1., .5, -.5])
    assert h.tick().target is None
    assert h.tick(['zr']).target == before
    assert not h.tick(['zr']).stop


def test_rotation_pose_target_is_not_lost_when_hand_stops():
    h = Harness(3.)
    h.engage()
    h.rotation = Rotation.from_rotvec([0., .2, 0.])
    assert not h.tick(['zr']).stop
    for _ in range(15):
        assert not h.tick(['zr']).stop
    first = h.model.fk([h.measured[n] for n in NAMES[:6]])
    for _ in range(15):
        assert not h.tick(['zr']).stop
    second = h.model.fk([h.measured[n] for n in NAMES[:6]])
    # With ZR held, a fixed hand pose remains a target until reached. Releasing
    # ZR (tested above) cancels it and holds current feedback immediately.
    assert Rotation.from_matrix(first[:3, :3].T @ second[:3, :3]).magnitude() > 1e-5


@pytest.mark.parametrize('axis', range(3))
def test_each_base_rotation_axis_moves_robot(axis):
    h = Harness()
    h.engage()
    start = h.model.fk([h.measured[n] for n in NAMES[:6]])
    for _ in range(30):
        v = np.zeros(3)
        v[axis] = .002
        h.rotation = h.rotation*Rotation.from_rotvec(v)
        out = h.tick(['zr'])
        assert not out.stop
    end = h.model.fk([h.measured[n] for n in NAMES[:6]])
    change = Rotation.from_matrix(end[:3, :3] @ start[:3, :3].T).as_rotvec()
    # A near-singular seed can require large wrist motion for a small TCP
    # rotation; the capped output must still follow the requested sign.
    assert change[axis] > .0002


@pytest.mark.parametrize('scale', [.25, 1., 10.])
def test_output_speed_limits_and_complete_joint_actions(scale):
    h = Harness(scale)
    h.engage()
    last = np.array([h.measured[n] for n in NAMES])
    for i in range(180):
        out = h.tick(['zr', 'a'] if i == 0 else ['zr'], (.8, .8))
        assert not out.stop
        assert set(out.target) == set(NAMES)
        new = np.array([out.target[n] for n in NAMES])
        ceilings = np.r_[np.full(6, h.controller.config.joint_speed), h.controller.config.gripper_speed]*.02
        assert np.all(np.abs(new-last) <= ceilings+1e-10)
        last = new


@pytest.mark.parametrize('button', ['b', 'home'])
def test_stop_is_latched(button):
    h = Harness()
    h.engage()
    out = h.tick([button])
    assert out.stop and out.target is None
    assert h.tick(['plus']).state == 'FAULT'


def test_stale_reversed_and_invalid_input_is_rejected():
    for override in ({'stamp': -1}, {'seq': 0}, {'orientation': (0., 0., 0., float('nan'))}):
        h = Harness()
        h.engage()
        assert h.tick(['zr'], **override).stop


def test_ik_failure_never_releases_candidate_but_gripper_remains_independent():
    h = Harness()
    h.engage()
    original = [h.measured[n] for n in NAMES[:6]]
    h.model.servo_step = lambda *args, **kwargs: IKResult(np.ones(6)*2, False, 1., 1., 1)
    out = h.tick(['zr', 'a'], (0, .8))
    assert [out.target[n] for n in NAMES[:6]] == original
    assert out.target['gripper'] > .025


@pytest.mark.parametrize(('start', 'first'), [(.02, 'OPEN'), (.06, 'CLOSE')])
def test_a_latches_endpoint_and_reverses_midstroke(start, first):
    h = Harness()
    h.measured['gripper'] = start
    h.tick(['plus'])
    h.tick()
    for buttons in (['a'], ['a'], [], []):
        out = h.tick(buttons)
        assert h.controller.gripper_phase == first
        assert (out.target['gripper'] - start) * (1 if first == 'OPEN' else -1) > 0
    h.tick(['a'])
    assert h.controller.gripper_phase == ('CLOSE' if first == 'OPEN' else 'OPEN')
    h.tick()
    assert h.controller.gripper_goal == (0. if first == 'OPEN' else .07)


def test_gripper_keeps_endpoint_at_rest_until_relocked():
    h = Harness()
    h.measured['gripper'] = .0692
    h.tick(['plus'])
    h.tick()
    h.tick(['a'])  # Starts open; close.
    h.tick()
    h.tick(['a'])  # Reverse to open during travel.
    for _ in range(35):
        h.tick()
    assert h.controller.state == 'READY'
    assert h.controller.gripper_goal == pytest.approx(.07)
    h.measured['gripper'] = .0698
    h.tick()
    assert h.controller.gripper_goal == pytest.approx(.07)
    assert h.tick(['plus']).close_gate
    assert h.controller.gripper_phase == 'HOLD'


def test_feedback_tracking_error_stops():
    h = Harness()
    h.engage()
    h.measured['joint1'] += math.radians(4)
    assert h.tick(['zr']).stop


def test_lead_bound_with_delayed_feedback():
    h = Harness(10)
    h.engage()
    measured = np.array([h.measured[n] for n in NAMES[:6]])
    for _ in range(120):
        out = h.tick(['zr'], (1., 0), follow=False)
        assert not out.stop
        target = np.array([out.target[n] for n in NAMES[:6]])
        assert np.max(np.abs(target-measured)) <= math.radians(1)+1e-10


@pytest.mark.parametrize('scale', [0, 10.01, float('inf'), float('nan'), True])
def test_invalid_speed_scale(scale):
    with pytest.raises(ValueError):
        Config(speed_scale=scale)
