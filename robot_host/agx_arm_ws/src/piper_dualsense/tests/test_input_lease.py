import errno
import json
from pathlib import Path
import struct

import pytest

from piper_dualsense.core import AXES, BUTTONS
from piper_dualsense.linux_input import DualSense, centered, trigger, discover, ior
from piper_dualsense.lease import Lease


def test_kernel_axis_normalization():
    assert centered(0, 0, 255) == -1
    assert abs(centered(128, 0, 255)) < .004
    assert centered(255, 0, 255) == 1
    assert trigger(0, 0, 255) == 0
    assert trigger(255, 0, 255) == 1
    with pytest.raises(ValueError):
        trigger(3, 0, 0)


def test_discovery_excludes_motion_and_touchpad(tmp_path):
    for i, suffix in enumerate(('', ' Motion Sensors', ' Touchpad', ' Headset Jack')):
        root = tmp_path / f'event{i}' / 'device'
        (root / 'id').mkdir(parents=True)
        (root / 'id/vendor').write_text('054c\n')
        (root / 'id/product').write_text('0ce6\n')
        (root / 'name').write_text('Sony Interactive Entertainment DualSense Wireless Controller' + suffix)
    assert [x['path'] for x in discover(tmp_path)] == ['/dev/input/event0']


def test_ioctl_layout_matches_linux_abi():
    assert ior(0x02, 8) == 0x80084502
    assert ior(0x40, 24) == 0x80184540


def test_polled_snapshot_maps_buttons_and_resynchronizes(monkeypatch):
    values = {0: 255, 1: 0, 2: 0, 3: 128, 4: 255, 5: 255, 16: 1, 17: -1}
    keys = bytearray(96)
    for code in (310, 315):
        keys[code // 8] |= 1 << (code % 8)

    def fake_ioctl(fd, number, length):
        if number == 0x18:
            return keys
        code = number - 0x40
        lo, hi = (-1, 1) if code >= 16 else (0, 255)
        return struct.pack('6i', values[code], lo, hi, 0, 0, 0)

    monkeypatch.setattr('piper_dualsense.linux_input.ioctl_bytes', fake_ioctl)
    device = object.__new__(DualSense)
    device.fd = 999
    pad = device.sample()
    assert pad.buttons == frozenset(('l1', 'options'))
    assert pad.axes['lx'] == 1 and pad.axes['ly'] == 1
    assert pad.axes['ry'] == -1 and pad.axes['dy'] == 1
    assert pad.axes['l2'] == 0 and pad.axes['r2'] == 1
    keys[:] = bytes(96)
    assert device.sample().buttons == frozenset()  # No cached held L1.


def test_unplug_propagates_without_cached_input(monkeypatch):
    def fail(*args):
        raise OSError(errno.ENODEV, 'device disconnected')
    monkeypatch.setattr('piper_dualsense.linux_input.ioctl_bytes', fail)
    device = object.__new__(DualSense)
    device.fd = 999
    with pytest.raises(OSError):
        device.sample()


def test_watchdog_lease_rejects_replays_other_sessions_and_old_source():
    lease = Lease('abc')
    message = dict(session='abc', seq=1, stamp_ns=10**9, engaged=True)
    assert lease.accept(json.dumps(message), 1, 10**9)
    assert lease.fresh(1.29) and not lease.fresh(1.31)
    assert not lease.accept(json.dumps(message), 1.1, 10**9)
    assert not lease.accept(json.dumps({**message, 'seq': 2, 'session': 'other'}), 1.1, 10**9)
    assert not lease.accept(json.dumps({**message, 'seq': 2}), 1.4, 14*10**8)
    assert lease.accept(json.dumps({**message, 'seq': 2, 'stamp_ns': 14*10**8}), 1.4, 14*10**8)


@pytest.mark.parametrize('data', ['{}', 'not json', 'null', '[]',
    '{"session":"abc","seq":true,"stamp_ns":1000000000}',
    '{"session":"abc","seq":1,"stamp_ns":NaN}'])
def test_malformed_lease_never_refreshes(data):
    lease = Lease('abc')
    assert not lease.accept(data, 1, 10**9)
    assert not lease.fresh(1)
