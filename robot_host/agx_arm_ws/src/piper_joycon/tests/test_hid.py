import struct
import numpy as np
import pytest

from piper_joycon.hid_input import unpack_report, ReportProcessor


def report(timer=0, button3=0, button4=0, stick=(2000, 2000), accel=(0, 0, 4096), gyro=(0, 0, 0)):
    data = bytearray(49)
    data[0:2] = bytes([0x30, timer % 256])
    data[3:5] = bytes([button3, button4])
    x, y = stick
    data[9:12] = bytes([x & 255, (x >> 8) | ((y & 15) << 4), y >> 4])
    for i in range(3):
        struct.pack_into('<6h', data, 13+12*i, *accel, *gyro)
    return bytes(data)


def calibrated():
    p = ReportProcessor()
    for i in range(140):
        p.accept(report(i, gyro=(10, 0, 0)), i*.015)
    assert p.calibrated
    return p


def test_report_layout_and_nominal_sensor_units():
    _, buttons, stick, accel, gyro = unpack_report(report(1, 0xff, 0x16, (1500, 2500), gyro=(100, 0, 0)))
    assert buttons == {'y', 'x', 'b', 'a', 'sr', 'sl', 'r', 'zr', 'plus', 'stick', 'home'}
    assert np.array_equal(stick, [1500, 2500])
    assert np.allclose(accel, [0, 0, 1])
    assert np.isclose(gyro[0, 0], np.deg2rad(6.103))


def test_still_calibration_removes_bias_and_keeps_identity():
    p = calibrated()
    assert np.allclose(p.bias, [np.deg2rad(.6103), 0, 0])
    assert np.allclose(p.frame.orientation, [0, 0, 0, 1])


def test_repeat_report_does_not_refresh_freshness():
    p = calibrated()
    seq, stamp = p.frame.seq, p.frame.stamp
    assert not p.accept(report(139), stamp+.1)
    assert p.frame.seq == seq and p.frame.stamp == stamp


def test_sensor_gap_cannot_play_back_old_motion():
    p = calibrated()
    with pytest.raises(ValueError, match='间隔异常'):
        p.accept(report(140), 3.)


def test_buttons_during_calibration_restart_still_window_without_arming():
    p = ReportProcessor()
    p.accept(report(button3=0x80), 0.)
    assert not p.calibrated and '松开' in p.calibration_problem


def test_motion_during_calibration_retries_then_accepts_a_still_window():
    p = ReportProcessor()
    for i in range(140):
        p.accept(report(i, gyro=(200 if i % 2 else -200, 0, 0)), i*.015)
    assert not p.calibrated and '静止' in p.calibration_problem
    for i in range(140, 420):
        p.accept(report(i), i*.015)
    assert p.calibrated


def test_negative_sensor_gravity_is_levelled_to_positive_base_up():
    p = ReportProcessor()
    for i in range(140):
        p.accept(report(i, accel=(0, 0, -4096)), i*.015)
    assert p.calibrated
    assert np.allclose(p.sensor_to_base @ p.gravity, [0, 0, 1])
    assert np.isclose(np.linalg.det(p.sensor_to_base), 1)
    for i in range(140, 240):
        p.accept(report(i, accel=(0, 0, -4096), gyro=(0, 0, -164)), i*.015)
    from scipy.spatial.transform import Rotation
    yaw = Rotation.from_quat(p.frame.orientation).as_rotvec()[2]
    assert np.deg2rad(13) < yaw < np.deg2rad(17)
    assert p.frame.raw_report_hex is not None


@pytest.mark.parametrize('data', [b'', bytes(49), b'\x30'+bytes(30)])
def test_invalid_report(data):
    with pytest.raises(ValueError):
        unpack_report(data)
