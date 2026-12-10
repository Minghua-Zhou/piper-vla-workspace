"""Task-space checks from actual 2026-11-25 starting poses, without robot I/O.

Assertions concern observable TCP direction/heading, not merely joint changes.
"""
import math
from pathlib import Path
import json
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from piper_joycon.core import Controller, Config, NAMES
from piper_joycon.hid_input import Frame, ReportProcessor
from piper_joycon.kinematics import PiperKinematics
from piper_dualsense.host import profile_and_limits

FIELD_SEEDS = [
    [-.22636920398366456, .1334653279000064, -.3041759820375718, .15393804002589986, .7130019060247236, .33407347212423466],
    [.07904596182282318, .6884451234491633, -.44526839876879337, -.09147270609702282, .7366336640967268, .03698352684975985],
]


def drive(seed, axis, rotation=False, jitter=False, steps=150, sign=1):
    limits = profile_and_limits()[1]
    model = PiperKinematics(limits)
    config = Config(speed_scale=2.)
    controller = Controller(model, limits, config)
    measured = dict(zip(NAMES, seed+[.025]))
    for i, buttons in enumerate(({'plus'}, set(), {'zr'})):
        controller.tick(Frame(i*.02, i+1, buttons=frozenset(buttons)), measured, .02, i*.02)
    initial = model.fk(seed)
    trajectory = []
    for i in range(steps):
        stamp = (i+3)*.02
        rv = np.zeros(3)
        buttons, stick = {'zr'}, (0., 0.)
        if rotation:
            rv[axis] = .12*min(1., (i+1)/50.)
        else:
            if axis == 0:
                stick = (0., .8*sign)
            elif axis == 1:
                stick = (-.8*sign, 0.)
            else:
                buttons.add('r' if sign > 0 else 'stick')
            if jitter:
                rv = [.12*math.sin(i*.1), .1*math.sin(i*.15), .06*math.cos(i*.17)]
        out = controller.tick(Frame(stamp, i+4, tuple(Rotation.from_rotvec(rv).as_quat()), stick,
                                    frozenset(buttons)), measured, .02, stamp)
        assert not out.stop, out.reason
        assert out.target is not None
        before = np.array([measured[n] for n in NAMES])
        after = np.array([out.target[n] for n in NAMES])
        bound = np.r_[np.full(6, config.joint_speed), config.gripper_speed]*.02
        assert np.all(np.abs(after-before) <= bound+1e-10)
        assert all(limits[n][0] <= out.target[n] <= limits[n][1] for n in NAMES)
        measured = out.target
        trajectory.append(after)
    return model, initial, model.fk(trajectory[-1][:6]), np.array(trajectory)


@pytest.mark.parametrize('seed', FIELD_SEEDS)
@pytest.mark.parametrize('axis', range(3))
def test_real_starting_poses_have_visible_cartesian_translation(seed, axis):
    _, initial, final, _ = drive(seed, axis)
    displacement = final[:3, 3]-initial[:3, 3]
    assert displacement[axis] > .005  # More than 5 mm along the requested base axis in 3s.
    assert displacement[axis]/np.linalg.norm(displacement) > .8
    assert Rotation.from_matrix(final[:3, :3] @ initial[:3, :3].T).magnitude() < math.radians(3)


@pytest.mark.parametrize('seed', FIELD_SEEDS)
@pytest.mark.parametrize('axis', range(3))
def test_real_poses_rotate_heading_using_wrist_without_base_spin(seed, axis):
    _, initial, final, trajectory = drive(seed, axis, rotation=True)
    change = Rotation.from_matrix(final[:3, :3] @ initial[:3, :3].T).as_rotvec()
    requested = .12-math.radians(2)
    assert change[axis] > .8*requested
    assert np.linalg.norm(np.delete(change, axis)) < .15*requested
    assert np.max(np.abs(trajectory[:, 0]-seed[0])) < math.radians(3)
    if axis == 1:
        assert abs(trajectory[-1, 4]-seed[4]) > math.radians(2)


@pytest.mark.parametrize('axis', range(3))
def test_hand_rotation_does_not_steal_stick_translation(axis):
    seed = FIELD_SEEDS[0]
    *_, quiet = drive(seed, axis)
    *_, tilted = drive(seed, axis, jitter=True)
    assert np.allclose(quiet, tilted, atol=1e-12)


@pytest.mark.parametrize('seed', FIELD_SEEDS)
@pytest.mark.parametrize('axis', range(3))
def test_opposite_stick_and_down_directions_are_not_lost(seed, axis):
    _, initial, final, _ = drive(seed, axis, sign=-1)
    displacement = final[:3, 3]-initial[:3, 3]
    assert displacement[axis] < -.005
    assert -displacement[axis]/np.linalg.norm(displacement) > .8


def test_idle_imu_noise_cannot_rearrange_base_and_wrist():
    limits = profile_and_limits()[1]
    seed = FIELD_SEEDS[0]
    model = PiperKinematics(limits)
    controller = Controller(model, limits, Config(speed_scale=2.))
    measured = dict(zip(NAMES, seed+[.025]))
    initial = dict(measured)
    for i, buttons in enumerate(({'plus'}, set(), {'zr'})):
        controller.tick(Frame(i*.02, i+1, buttons=frozenset(buttons)), measured, .02, i*.02)
    for i in range(300):
        stamp = (i+3)*.02
        rv = .005*np.array([math.sin(i), math.cos(i), math.sin(i*.1)])
        out = controller.tick(Frame(stamp, i+4, tuple(Rotation.from_rotvec(rv).as_quat()),
                                    buttons=frozenset({'zr'})), measured, .02, stamp)
        assert not out.stop
        measured = out.target
    assert np.allclose(list(measured.values()), list(initial.values()), atol=1e-12)
