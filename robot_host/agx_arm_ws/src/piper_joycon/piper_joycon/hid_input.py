"""Nintendo right Joy-Con 0x30 reports via the kernel's hidraw stream.

Open read-only. The in-tree hid-nintendo driver configures the device and IMU.
No kernel patch, pyglm, MAC-prefix check, SPI write, or duplicate HID handles.
Packet layout and nominal units are checked against Linux hid-nintendo and
the reviewed upstream driver; IMU bias/stick centre are measured at startup.
"""
from dataclasses import dataclass
import math
import os
from pathlib import Path
import select
import struct
import threading
import time

import numpy as np
from scipy.spatial.transform import Rotation
from .input_policy import INPUT_HOLD_S, DEFAULT_INPUT_TIMEOUT_S, input_timeout


@dataclass(frozen=True)
class Frame:
    stamp: float
    seq: int
    orientation: tuple = (0., 0., 0., 1.)  # scipy xyzw quaternion
    stick: tuple = (0., 0.)  # raw right/up, normalized
    buttons: frozenset = frozenset()
    calibrated: bool = True
    raw_report_hex: str | None = None
    # Cumulative raw-reader gap events survive intervening reports between
    # controller polls. None preserves conservative handling of legacy frames.
    gap_count: int | None = None


def discover(sysroot=Path('/sys/class/hidraw'), devroot=Path('/dev')):
    devices = []
    for item in sorted(sysroot.glob('hidraw*')):
        try:
            values = dict(l.split('=', 1) for l in (item/'device/uevent').read_text().splitlines() if '=' in l)
            bus, vendor, product = (int(s, 16) for s in values['HID_ID'].split(':'))
            if (vendor, product) != (0x057e, 0x2007):
                continue
            path = devroot/item.name
            devices.append({'path': str(path), 'name': values.get('HID_NAME', ''),
                            'bus': bus, 'vendor': vendor, 'product': product,
                            'serial': values.get('HID_UNIQ', ''),
                            'driver': (item/'device/driver').resolve().name,
                            'readable': os.access(path, os.R_OK)})
        except (OSError, KeyError, ValueError):
            continue
    return devices


def unpack_report(data):
    if len(data) < 49 or data[0] != 0x30:
        raise ValueError('需要至少 49 字节的 Joy-Con 0x30 IMU 报告')
    b = frozenset(name for byte, bit, name in (
        (3, 0, 'y'), (3, 1, 'x'), (3, 2, 'b'), (3, 3, 'a'),
        (3, 4, 'sr'), (3, 5, 'sl'), (3, 6, 'r'), (3, 7, 'zr'),
        (4, 1, 'plus'), (4, 2, 'stick'), (4, 4, 'home')) if data[byte] & (1 << bit))
    stick = (data[9] | ((data[10] & 15) << 8), (data[10] >> 4) | (data[11] << 4))
    samples = np.array([struct.unpack_from('<6h', data, 13+12*i) for i in range(3)], dtype=float)
    accel = samples[:, :3] / 4096.  # +-8 g setting, nominal units
    gyro = samples[:, 3:] * np.deg2rad(.06103)  # +-2000 deg/s, nominal units
    return data[1], b, np.array(stick, dtype=float), accel, gyro


class ReportProcessor:
    def __init__(self, calibration_seconds=2., input_timeout_s=DEFAULT_INPUT_TIMEOUT_S):
        self.calibration_seconds = calibration_seconds
        self.input_timeout_s = input_timeout(input_timeout_s)
        self.started = None
        self.samples = []
        self.bias = np.zeros(3)
        self.center = np.array([2000., 2000.])
        self.gravity = np.array([0., 0., 1.])
        self.rotation = Rotation.identity()
        self.calibrated = False
        self.sequence = 0
        self.timer = None
        self.last_stamp = None
        self.gap_count = 0
        self.frame = None
        self.sensor_to_base = np.eye(3)
        self.calibration_problem = ''

    def accept(self, data, now):
        timer, buttons, stick, accel, gyro = unpack_report(data)
        if timer == self.timer:
            return False  # repeated data is not fresh input
        self.timer = timer
        if self.started is None:
            self.started = now
        if not self.calibrated:
            if buttons:
                self.calibration_problem = '请松开全部按键后静放手柄'
                self.samples.clear()
                self.started = now
            else:
                self.samples.append((stick, accel.mean(axis=0), gyro.mean(axis=0)))
            if self.samples and now-self.started >= self.calibration_seconds:
                # Stick has 2 entries, vectors have 3: keep separate arrays.
                if not self._finish_calibration():
                    self.samples.clear()
                    self.started = now
        else:
            # Each normal report contains 3 samples roughly 5 ms apart.
            # No double integration of acceleration into a fictitious position.
            elapsed = now-self.last_stamp
            if not math.isfinite(elapsed) or elapsed < 0:
                raise ValueError('Joy-Con 原始输入时间间隔无效')
            if elapsed > self.input_timeout_s:
                raise ValueError(f'Joy-Con 原始报告间隔 {elapsed:.2f} 秒，超过 {self.input_timeout_s:g} 秒超时')
            if elapsed > INPUT_HOLD_S:
                self.gap_count += 1
            # Integrate only these three hardware samples, never the missing
            # interval. Controller detects a long report gap and reanchors
            # after a neutral report before accepting more motion.
            dt = .005  # 3 hardware IMU samples per ~15 ms report, not ROS tick dt
            still = (np.linalg.norm(gyro.mean(axis=0)-self.bias) < .006 and
                     np.max(gyro.std(axis=0)) < .004 and .95 < np.linalg.norm(accel.mean(axis=0)) < 1.05)
            if still:
                self.bias += .0005*(gyro.mean(axis=0)-self.bias)
            for acceleration, omega in zip(accel, gyro-self.bias):
                if still and np.linalg.norm(omega) < .004:
                    omega = np.zeros(3)
                norm = np.linalg.norm(acceleration)
                correction = np.zeros(3)
                if .9 < norm < 1.1:
                    predicted = self.rotation.inv().apply(self.gravity)
                    correction = .8*np.cross(acceleration/norm, predicted)
                self.rotation = self.rotation * Rotation.from_rotvec((omega+correction)*dt)
        self.sequence += 1
        self.last_stamp = now
        normalized = np.clip((stick-self.center)/1500., -1., 1.)
        aligned = self.sensor_to_base @ self.rotation.as_matrix() @ self.sensor_to_base.T
        self.frame = Frame(now, self.sequence, tuple(Rotation.from_matrix(aligned).as_quat()), tuple(normalized), buttons,
                           self.calibrated, data.hex(), self.gap_count)
        return True

    def _finish_calibration(self):
        if len(self.samples) < 50:
            self.calibration_problem = '标定收到的 IMU 报告不足 50；检查蓝牙链路'
            return False
        sticks = np.array([s[0] for s in self.samples])
        accel = np.array([s[1] for s in self.samples])
        gyro = np.array([s[2] for s in self.samples])
        if (np.max(sticks.std(axis=0)) > 25 or np.max(gyro.std(axis=0)) > .02 or
                np.max(accel.std(axis=0)) > .025 or np.max(np.abs(gyro.mean(axis=0))) > .2 or
                np.any(sticks.mean(axis=0) < 1200) or np.any(sticks.mean(axis=0) > 2800) or
                not .75 < np.linalg.norm(accel.mean(axis=0)) < 1.25):
            self.calibration_problem = 'Joy-Con 尚未满足连续 2 秒静止/居中条件，正在重新计时'
            return False
        self.center = sticks.mean(axis=0)
        self.bias = gyro.mean(axis=0)
        self.gravity = accel.mean(axis=0)/np.linalg.norm(accel.mean(axis=0))
        # Level the initial sensor frame using measured proper acceleration.
        # Sensor X projected onto the desk is base X; base Y completes a right
        # handed frame. Unlike a TCP mapping, wrist orientation cannot swap a
        # hand pitch gesture into a yaw command.
        up = self.gravity
        front = np.array([1., 0., 0.])
        if abs(np.dot(front, up)) > .9:
            front = np.array([0., 1., 0.])
        front -= np.dot(front, up)*up
        front /= np.linalg.norm(front)
        self.sensor_to_base = np.vstack([front, np.cross(up, front), up])
        self.calibrated = True
        self.samples.clear()
        self.calibration_problem = ''
        return True


class JoyConInput:
    def __init__(self, device=None, input_timeout_s=DEFAULT_INPUT_TIMEOUT_S):
        found = discover()
        if device:
            found = [d for d in found if d['path'] == str(device)]
        if len(found) != 1:
            raise RuntimeError(f'需要唯一的右 Joy-Con (057e:2007)，当前 {len(found)} 个；多个时用 --device /dev/hidrawN')
        self.info = found[0]
        if self.info['driver'] != 'nintendo':
            raise RuntimeError('要求内核自带 hid-nintendo 驱动，不运行上游 DKMS 安装脚本')
        self.path = self.info['path']
        try:
            self.fd = os.open(self.path, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
        except PermissionError:
            raise RuntimeError('没有 hidraw 读取权限；参见 README 的 Joy-Con 专用 uaccess 规则，禁止 chmod 666') from None
        self.processor = ReportProcessor(input_timeout_s=input_timeout_s)
        self.stopping = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self._read_loop, name='joycon_raw_hid', daemon=True)
        self.thread.start()

    def poll(self):
        if self.error:
            raise RuntimeError(self.error)
        return self.processor.frame

    def _read_loop(self):
        try:
            while not self.stopping.is_set():
                if not select.select([self.fd], [], [], .02)[0]:
                    continue
                data = os.read(self.fd, 512)
                if not data:
                    raise RuntimeError('Joy-Con HID 设备已断开')
                if data[0] == 0x30:
                    self.processor.accept(data, time.monotonic())
        except Exception as e:
            if not self.stopping.is_set():
                self.error = f'{type(e).__name__}: {e}'

    def wait_calibrated(self, timeout=12):
        deadline = time.monotonic()+timeout
        while time.monotonic() < deadline:
            f = self.poll()
            if f and f.calibrated:
                self.info['calibration'] = dict(gyro_bias_rad_s=self.processor.bias.tolist(),
                    stick_center=self.processor.center.tolist(), gravity_g_direction=self.processor.gravity.tolist(),
                    sensor_to_base=self.processor.sensor_to_base.tolist(),
                    orientation_frame='gravity_levelled_base_axes')
                return f
            time.sleep(.005)
        raise RuntimeError('等待完整 IMU 报告/2 秒静止标定超时：'+self.processor.calibration_problem+'；不发送任何机械臂目标')

    def close(self):
        if self.fd is not None:
            self.stopping.set()
            self.thread.join(timeout=.3)
            os.close(self.fd)
            self.fd = None
