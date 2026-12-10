import importlib.util
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from piper_dualsense.host import profile_and_limits
from piper_joycon.kinematics import PiperKinematics


@pytest.fixture
def model():
    return PiperKinematics(profile_and_limits()[1])


def test_urdf_fk_agrees_with_independent_sdk_mdh(model):
    spec = importlib.util.spec_from_file_location('sdk_constants', '/home/minghuaz/pan1/pyAgxArm/pyAgxArm/api/constants.py')
    sdk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sdk)
    rng = np.random.default_rng(20)
    for q in rng.uniform(model.lower, model.upper, (40, 6)):
        t = np.eye(4)
        for angle, (d, a, alpha, off) in zip(q, sdk.ROBOT_MDH_PRESET['piper']):
            tx = np.eye(4)
            tx[:3, :3] = Rotation.from_rotvec([alpha, 0, 0]).as_matrix()
            tx[0, 3] = a
            rz = np.eye(4)
            rz[:3, :3] = Rotation.from_rotvec([0, 0, angle+off]).as_matrix()
            rz[2, 3] = d
            t = t @ tx @ rz
        t = t @ model.tool
        actual = model.fk(q)
        # URDF has an 88.259 um link6 X offset absent in the SDK MDH table.
        assert np.linalg.norm(actual[:3, 3]-t[:3, 3]) < .0001
        assert Rotation.from_matrix(actual[:3, :3] @ t[:3, :3].T).magnitude() < 1e-6


def test_geometric_jacobian_against_finite_difference(model):
    q = np.array([.1, .7, -1., .2, .4, .1])
    j = model.jacobian(q)
    start = model.fk(q)
    eps = 1e-7
    for i in range(6):
        perturbed = q.copy()
        perturbed[i] += eps
        t = model.fk(perturbed)
        column = np.r_[(t[:3, 3]-start[:3, 3])/eps,
                       Rotation.from_matrix(t[:3, :3] @ start[:3, :3].T).as_rotvec()/eps]
        assert np.allclose(j[:, i], column, atol=1e-6)


def test_local_ik_roundtrip(model):
    rng = np.random.default_rng(4)
    seed = np.array([.1, .7, -1., .2, .4, .1])
    for _ in range(30):
        q = seed+rng.normal(0, .01, 6)
        desired = model.fk(q)
        result = model.ik(desired, seed)
        assert result.success
        final = model.fk(result.q)
        assert np.linalg.norm(final[:3, 3]-desired[:3, 3]) <= 1e-5
        assert Rotation.from_matrix(final[:3, :3] @ desired[:3, :3].T).magnitude() <= 1e-4


def test_unreachable_ik_returns_original_seed(model):
    seed = np.array([.1, .7, -1., .2, .4, .1])
    desired = model.fk(seed)
    desired[:3, 3] = 10
    result = model.ik(desired, seed)
    assert not result.success
    assert np.array_equal(result.q, seed)


def test_invalid_transform_and_tcp_are_rejected(model):
    with pytest.raises(ValueError):
        model.ik(np.zeros((4, 4)), np.zeros(6))
    with pytest.raises(ValueError):
        PiperKinematics(profile_and_limits()[1], [0, 0, .5])
