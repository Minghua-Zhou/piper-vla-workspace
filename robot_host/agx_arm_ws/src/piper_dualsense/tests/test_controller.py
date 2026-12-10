import math

import pytest

from piper_dualsense.core import Config, Controller, NAMES, Pad, demands, neutral, scaled_config


@pytest.fixture
def measured():
    return dict(zip(NAMES, (0.0, 0.6, -0.8, 0.0, 0.2, 0.0, 0.025)))


@pytest.fixture
def limits():
    return dict(zip(NAMES, ((-2.6, 2.6), (0, 3.14), (-2.96, 0), (-1.74, 1.74),
                            (-1.22, 1.22), (-2.96, 2.96), (0, 0.1))))


def pad(*buttons, **axes):
    values = dict(Pad().axes)
    values.update(axes)
    return Pad(values, frozenset(buttons))


def active(limits, measured, config=Config()):
    c = Controller(limits, config)
    assert c.tick(pad(), measured, .02).target is None
    assert c.tick(pad('options'), measured, .02).state == 'READY'
    assert c.tick(pad('l1'), measured, .02).state == 'ACTIVE'
    return c


@pytest.mark.parametrize('kwargs', [dict(joint_speed_deg_s=float('nan')),
    dict(rate_hz=1000), dict(force_n=4), dict(deadzone=0), dict(lead_deg=2, tracking_error_deg=1),
    dict(fine_scale=True)])
def test_invalid_config_rejected(kwargs):
    with pytest.raises(ValueError):
        Config(**kwargs)


def test_options_unlock_ignores_analog_but_never_sends_a_target(limits, measured):
    c = Controller(limits)
    assert c.tick(pad('l1', lx=1), measured, .02).target is None
    unlocked = c.tick(pad('options', lx=1), measured, .02)
    assert unlocked.state == 'READY' and unlocked.target is None
    assert c.tick(pad('l1', lx=1), measured, .02).target is None
    assert c.tick(pad('l1'), measured, .02).target == measured


def test_held_triggers_do_not_cancel_arming():
    assert not neutral(pad(l2=1, r2=1), Config())


def test_clutch_waits_for_neutral_while_held(limits, measured):
    c = Controller(limits)
    c.tick(pad('options'), measured, .02)
    assert c.tick(pad('l1', lx=1), measured, .02).target is None
    assert c.tick(pad('l1'), measured, .02).target == measured


@pytest.mark.parametrize('axis,index,sign', [('lx', 0, 1), ('ly', 1, 1),
    ('dy', 2, 1), ('rx', 3, 1), ('ry', 4, 1), ('dx', 5, 1), ('r2', 6, 1), ('l2', 6, -1)])
def test_each_axis_changes_only_intended_target(limits, measured, axis, index, sign):
    c = active(limits, measured)
    out = c.tick(pad('l1', **{axis: 1}), measured, .02)
    for i, n in enumerate(NAMES):
        if i == index:
            assert (out.target[n] - measured[n]) * sign > 0
        else:
            assert out.target[n] == measured[n]


def test_release_holds_measured_and_reengage_rebases(limits, measured):
    c = active(limits, measured)
    c.tick(pad('l1', lx=1), measured, .02)
    actual = {**measured, 'joint1': .001}
    out = c.tick(pad(), actual, .02)
    assert out.state == 'READY' and out.target == actual
    assert c.tick(pad(), actual, .02).target is None
    assert c.tick(pad('l1'), actual, .02).target == actual


def test_cancel_requires_new_options(limits, measured):
    c = active(limits, measured)
    assert c.tick(pad('l1', 'create'), measured, .02).state == 'DISARMED'
    assert c.tick(pad('l1'), measured, .02).target is None


@pytest.mark.parametrize('button', ['circle', 'ps'])
def test_software_stop_latches_without_recovery(limits, measured, button):
    c = active(limits, measured)
    out = c.tick(pad(button), measured, .02)
    assert out.stop and out.target is None
    assert c.tick(pad('options'), measured, .02).state == 'FAULT'


@pytest.mark.parametrize('dt', [.101, float('nan'), 0, -.1])
def test_scheduler_timeout_latches(limits, measured, dt):
    assert active(limits, measured).tick(pad('l1'), measured, dt).stop


def test_health_loss_cannot_resume_old_target(limits, measured):
    c = active(limits, measured)
    assert c.tick(pad('l1'), measured, .02, 'feedback stale').stop
    assert c.tick(pad('l1'), measured, .02).state == 'FAULT'


@pytest.mark.parametrize('bad', [None, {}, dict(zip(NAMES, (0, -.01, 0, 0, 0, 0, .01))),
    dict(zip(NAMES, (0, 0, 0, 0, 0, float('nan'), .01)))])
def test_invalid_feedback_never_publishes(limits, measured, bad):
    c = active(limits, measured)
    out = c.tick(pad('l1', lx=1), bad, .02)
    assert out.stop and out.target is None


def test_disconnect_no_reconnect(limits, measured):
    c = active(limits, measured)
    assert c.tick(Pad(connected=False), measured, .02).stop
    assert c.tick(pad('l1'), measured, .02).state == 'FAULT'


def test_deadzone_stops_immediately(limits, measured):
    c = active(limits, measured)
    moving = c.tick(pad('l1', lx=1), measured, .02)
    stopped = c.tick(pad('l1', lx=.10), measured, .02)
    assert stopped.target == moving.target
    assert c.velocity[0] == 0


@pytest.mark.parametrize('scale', [1, 10])
def test_integrated_position_speed_accel_and_following_window(limits, measured, scale):
    config = scaled_config(Config(), scale)
    c = active(limits, measured, config)
    previous = dict(measured)
    previous_speed = 0
    max_step = math.radians(config.joint_speed_deg_s) * .02
    accel_step = math.radians(config.joint_accel_deg_s2) * .02
    for _ in range(500):
        out = c.tick(pad('l1', lx=1), measured, .02)
        assert not out.stop
        step = out.target['joint1'] - previous['joint1']
        assert 0 <= step <= max_step + 1e-12
        assert abs(out.target['joint1'] - measured['joint1']) <= math.radians(config.lead_deg) + 1e-12
        speed = step / .02
        # On clipping the speed is allowed to stop immediately for safety.
        assert speed - previous_speed <= accel_step + 1e-10
        previous_speed = speed
        previous = out.target


def test_motion_accumulates_not_fixed_measured_plus_offset(limits, measured):
    c = active(limits, measured)
    start = measured['joint1']
    for _ in range(100):
        out = c.tick(pad('l1', lx=.5), measured, .02)
        measured = dict(out.target)
    assert measured['joint1'] - start > .01


@pytest.mark.parametrize('name,axis', [('joint1', 'lx'), ('gripper', 'r2')])
def test_upper_limits_no_windup(limits, measured, name, axis):
    measured[name] = limits[name][1] - 0.0001
    starting_value = measured[name]
    c = active(limits, measured)
    for _ in range(100):
        out = c.tick(pad('l1', **{axis: 1}), measured, .02)
        assert not out.stop
        assert out.target[name] <= limits[name][1]
        measured = dict(out.target)
    assert measured[name] == (limits[name][1] if name == 'gripper' else starting_value)
    assert c.velocity[NAMES.index(name)] == 0


def test_precision_reduces_sustained_speed(limits, measured):
    config = Config()
    c = active(limits, measured)
    old = measured['joint1']
    for _ in range(100):
        out = c.tick(pad('l1', 'r1', lx=1), measured, .02)
        old = measured['joint1']
        measured = dict(out.target)
    assert measured['joint1'] - old == pytest.approx(math.radians(3) * .25 * .02)


def test_tracking_jump_faults(limits, measured):
    c = active(limits, measured)
    measured['joint1'] += math.radians(4)
    assert c.tick(pad('l1'), measured, .02).stop


def test_invalid_pad_axis_faults(limits, measured):
    c = active(limits, measured)
    assert c.tick(pad('l1', lx=float('nan')), measured, .02).stop


def test_options_with_l1_still_requires_release(limits, measured):
    c = Controller(limits)
    assert c.tick(pad('l1', 'options'), measured, .02).state == 'DISARMED'


def test_tiny_feedback_overshoot_does_not_expand_target_limits(limits, measured):
    measured['joint2'] = -math.radians(.008)
    measured['joint3'] = math.radians(.020)
    c = Controller(limits)
    assert c.tick(pad('options'), measured, .02).state == 'READY'
    start = c.tick(pad('l1'), measured, .02)
    assert start.state == 'ACTIVE'
    assert start.target['joint2'] == 0 and start.target['joint3'] == 0
    for _ in range(20):
        out = c.tick(pad('l1', ly=-1, dy=1), measured, .02)
        assert not out.stop
        assert out.target['joint2'] == out.target['joint3'] == 0
    measured['joint2'] = -math.radians(.101)
    assert c.tick(pad('l1'), measured, .02).stop


def test_soft_guard_stops_before_hard_boundary(limits, measured):
    measured['joint2'] = math.radians(1)
    c = active(limits, measured)
    for _ in range(150):
        out = c.tick(pad('l1', ly=-1), measured, .02)
        assert not out.stop
        measured = dict(out.target)
    assert measured['joint2'] == pytest.approx(math.radians(.25))
