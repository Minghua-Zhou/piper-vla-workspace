"""Read Sony's Linux evdev gamepad using the standard library (no pip driver)."""
import fcntl
import os
from pathlib import Path
import struct

from .core import Pad, AXES, BUTTONS

AXIS_CODES = dict(zip(AXES, (0, 1, 3, 4, 2, 5, 16, 17)))
BUTTON_CODES = dict(zip(BUTTONS, (304, 305, 308, 307, 310, 311, 314, 315, 316, 317, 318)))


def ior(number, length):
    # Linux asm-generic _IOR('E', number, length), as used on x86_64/aarch64.
    return (2 << 30) | (length << 16) | (ord('E') << 8) | number


def ioctl_bytes(fd, number, length):
    data = bytearray(length)
    fcntl.ioctl(fd, ior(number, length), data, True)
    return data


def centered(value, lo, hi):
    if hi <= lo or not lo <= value <= hi:
        raise ValueError('手柄轴范围异常')
    center = (lo + hi) / 2
    return (value - center) / ((hi - lo) / 2)


def trigger(value, lo, hi):
    if hi <= lo or not lo <= value <= hi:
        raise ValueError('扳机范围异常')
    return (value - lo) / (hi - lo)


def discover(sysroot=Path('/sys/class/input')):
    found = []
    for path in sorted(sysroot.glob('event*')):
        device = path / 'device'
        try:
            vendor = (device / 'id/vendor').read_text().strip()
            product = (device / 'id/product').read_text().strip()
            name = (device / 'name').read_text().strip()
            if vendor == '054c' and product in ('0ce6', '0df2') and not any(
                    suffix in name for suffix in ('Motion Sensors', 'Touchpad', 'Headset')):
                found.append({'path': f'/dev/input/{path.name}', 'name': name,
                              'vendor': vendor, 'product': product})
        except OSError:
            continue
    return found


class DualSense:
    def __init__(self, path=None, grab=False):
        found = discover()
        if path is None:
            if len(found) != 1:
                raise ValueError(f'需要唯一 DualSense 主游戏设备，找到 {found}；可用 --device 指定')
            path = found[0]['path']
        self.path = str(Path(path).resolve())
        if not any(str(Path(x['path']).resolve()) == self.path for x in found):
            raise ValueError('指定设备不是已识别的 Sony DualSense 主游戏输入节点')
        self.fd = os.open(self.path, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
        self.grabbed = False
        try:
            ident = struct.unpack('4H', ioctl_bytes(self.fd, 0x02, 8))
            if ident[1] != 0x054c or ident[2] not in (0x0ce6, 0x0df2):
                raise ValueError('设备打开后的 USB 身份不匹配')
            capabilities = ioctl_bytes(self.fd, 0x20 + 1, 96)
            if not all(capabilities[code // 8] & (1 << (code % 8)) for code in BUTTON_CODES.values()):
                raise ValueError('设备缺少预期游戏按键，拒绝使用陀螺仪/触摸板接口')
            if grab:
                # EVIOCGRAB avoids Steam/other apps consuming the same controller.
                fcntl.ioctl(self.fd, (1 << 30) | (4 << 16) | (ord('E') << 8) | 0x90, 1)
                self.grabbed = True
            self.sample()
        except BaseException:
            self.close()
            raise

    def sample(self):
        # Poll current kernel state, never reuse a cached button after a missed
        # release/SYN_DROPPED. USB removal makes these ioctls fail with ENODEV.
        axes = {}
        for name, code in AXIS_CODES.items():
            value, lo, hi, _, _, _ = struct.unpack('6i', ioctl_bytes(self.fd, 0x40 + code, 24))
            axes[name] = trigger(value, lo, hi) if name in ('l2', 'r2') else centered(value, lo, hi)
        axes['ly'] *= -1
        axes['ry'] *= -1
        axes['dy'] *= -1
        keys = ioctl_bytes(self.fd, 0x18, 96)
        buttons = frozenset(n for n, c in BUTTON_CODES.items() if keys[c // 8] & (1 << (c % 8)))
        pad = Pad(axes, buttons)
        pad.validate()
        return pad

    def close(self):
        if getattr(self, 'fd', None) is not None:
            os.close(self.fd)
            self.fd = None
