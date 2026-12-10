import math

import pytest

from piper_dualsense.core import NAMES, boundary_recovery


def fixture():
    limits = dict(zip(NAMES, ((-2.6, 2.6), (0, 3.14), (-2.96, 0), (-1.74, 1.74),
                              (-1.22, 1.22), (-2.96, 2.96), (0, 0.1))))
    measured = dict(zip(NAMES, (-.366414423, -.001989675, .000349066,
                                -.158440989, .600847048, -.014556046, .0009)))
    return measured, limits


def test_real_host_readback_builds_only_small_inward_j2_j3_changes():
    measured, limits = fixture()
    original_limits = dict(limits)
    target, changes = boundary_recovery(measured, limits)
    assert set(changes) == {'joint2', 'joint3'}
    assert target['joint2'] == math.radians(.2)
    assert target['joint3'] == -math.radians(.2)
    assert all(abs(v['delta_deg']) <= .5 for v in changes.values())
    for n in NAMES:
        assert limits[n][0] <= target[n] <= limits[n][1]
        if n not in changes:
            assert target[n] == measured[n]
    assert limits == original_limits


@pytest.mark.parametrize('joint,value', [('joint2', -math.radians(.251)),
    ('joint3', math.radians(1)), ('gripper', -.0001), ('joint1', float('nan'))])
def test_large_or_invalid_excursions_cannot_use_boundary_recovery(joint, value):
    measured, limits = fixture()
    measured[joint] = value
    with pytest.raises(ValueError):
        boundary_recovery(measured, limits)


def test_already_legal_does_not_generate_an_action():
    measured, limits = fixture()
    measured['joint2'] = .1
    measured['joint3'] = -.1
    target, changes = boundary_recovery(measured, limits)
    assert not changes and target == measured
