"""CLI and ROS console entry point; no hardware operations on import."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

from . import __version__
from .core import Config, Controller, NAMES
from .hid_input import Frame, JoyConInput, discover
from .input_policy import INPUT_HOLD_S, DEFAULT_INPUT_TIMEOUT_S
from .kinematics import PiperKinematics, URDF

ROOT = Path('/home/minghuaz/pan1')
LOGS = ROOT/'piper_joycon_logs'


class Log:
    def __init__(self, directory, name):
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+name+'_'+uuid.uuid4().hex[:8]+'.jsonl')
        self.handle = self.path.open('x')
        self.write('metadata', version=__version__, program='piper_joycon', hardware_motion_verified=False,
                   source_sha256={name: hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
                                  for name in ('core.py', 'kinematics.py', 'hid_input.py', 'input_policy.py', 'homing.py', 'takeover.py',
                                               'ros_node.py', 'supervisor.py', 'cli.py')})

    def write(self, event, **data):
        self.handle.write(json.dumps(dict(event=event, wall_ns=time.time_ns(), **data), ensure_ascii=False, allow_nan=False)+'\n')
        self.handle.flush()

    def close(self):
        self.handle.close()


def arguments(argv):
    p = argparse.ArgumentParser(description='右 Joy-Con 体感/摇杆 → PiPER 末端遥操作；默认不运动')
    p.add_argument('--version', action='version', version=__version__)
    sub = p.add_subparsers(dest='command', required=True)
    for name, help_text in (('doctor', '只读环境检查'), ('monitor', '只读输入和 IMU 标定'),
                            ('status', '复用现有只读 PiPER 状态'), ('prepare', '复用现有使能/当前位置保持'),
                            ('run', '运行遥操作，--execute 才控制真机'),
                            ('mode', '查看当前模式，--execute 切回 CAN'),
                            ('init', '六轴与夹爪移动至随机初始姿态'),
                            ('home', '六轴缓慢回零，保持夹爪；--execute 才运动'),
                            ('simulate', '离线运动学与控制回放'), ('watchdog', argparse.SUPPRESS)):
        q = sub.add_parser(name, help=help_text)
        q.add_argument('--log-dir', type=Path, default=LOGS)
        if name in ('run', 'prepare', 'home', 'init', 'mode'):
            q.add_argument('--execute', '-x', action='store_true')
        if name in ('run', 'monitor'):
            q.add_argument('--device', help='唯一右 Joy-Con hidraw 路径；默认自动识别')
            q.add_argument('--seconds', '--duration', '-d', type=float, default=0.)
        if name in ('run', 'monitor', 'simulate'):
            q.add_argument('--input-timeout', type=float, default=DEFAULT_INPUT_TIMEOUT_S,
                           help='连续无新手柄报告的故障超时，秒，0.5..60，默认 30；150ms 后先保持，恢复居中后继续')
        if name in ('run', 'simulate'):
            q.add_argument('--speed-scale', '--speed', '-s', type=float, default=1., help='0.25..10 倍，仍受绝对上限约束')
            q.add_argument('--tcp-offset', nargs=3, type=float, default=[0., 0., .1425], metavar=('X', 'Y', 'Z'), help='link6 下模型 TCP 偏移，单位 m，长度不超过 0.3m')
            q.add_argument('--gripper-open', type=float, default=.07, help='A 单击切换开合的张开宽度，m，0.005..0.1')
            q.add_argument('--orientation-gain', type=float, default=1., help='角度映射比例 0.25..4，默认 1（1:1，不放大）；与跟随速率不同')
            q.add_argument('--joint-margin-deg', type=float, default=1., help='六轴相对硬限位向内留量，度，0.1..5，默认 1')
            q.add_argument('--translation-frame', choices=('hand', 'base'), default='hand', help='默认 hand 每次 ZR 配对并随手柄相对转动；base 为固定基座轴')
            q.add_argument('--hand-reference', choices=('arm', 'tool'), default='arm',
                           help='hand 模式 ZR 接管时前向参考：arm 机械臂从基座向外（默认）；tool 夹爪局部 +Z 指向')
            q.add_argument('--translation-attitude', choices=('free', 'hold'), default='free',
                           help='纯平移姿态：free 默认随臂自然变化；hold 严格保持并允许必要的腕部补偿')
        if name == 'init':
            q.add_argument('--seed', type=int, help='重现随机候选顺序；起点和限位相同时目标相同')
        if name in ('home', 'init'):
            q.add_argument('--speed-deg-s', type=float, default=3., help='关节速度上限，度/秒，0.25..15，默认 3')
            q.add_argument('--timeout', type=float, default=180. if name == 'init' else 90., help='运动阶段超时秒数，5..600')
        if name in ('run', 'home', 'watchdog', 'init'):
            q.add_argument('--session', help=argparse.SUPPRESS)
            q.add_argument('--supervisor-pid', type=int, help=argparse.SUPPRESS)
        if name in ('run', 'home', 'init'):
            q.add_argument('--control-lock-fd', type=int, help=argparse.SUPPRESS)
        if name == 'run':
            q.add_argument('--capture-episode', help=argparse.SUPPRESS)
            q.add_argument('--switch-mode', action='store_true', help='单独 run 时也先切回 CAN；record 默认自动执行')
            q.add_argument('--record', '-r', action='store_true')
            q.add_argument('--save-dir', '--output', '-o', type=Path, default=ROOT/'piper_data/joycon')
            q.add_argument('--episode-id', '--episode', '-n')
            q.add_argument('--task', '-t', default='')
            q.add_argument('--record-format', '--format', '-f', choices=('compact', 'mcap', 'aligned', 'lerobot-v3', 'openpi-v21'), default='compact')
            from piper_capture.storage_options import add_live_storage_options
            add_live_storage_options(q)
            q.set_defaults(dataset=ROOT/"piper_data/datasets/piper_pi05_capture", dataset_format="v3.0", repo_id="local/piper_pi05_capture")
            q.add_argument("--home", action="store_true", help="采集前回到准备姿态")
            q.add_argument('--manual-episodes', '--no-auto-start', dest='auto_start', action='store_false',
                           help='解锁后用 episode start 开始，stop 或 discard 结束')
            q.add_argument('--image-mode', choices=('video', 'image'))
            q.add_argument('--start-cameras', '--cameras', action='store_true')
            q.add_argument('--no-camera-preview', action='store_true')
            q.set_defaults(home=False, home_timeout=90)
    return p, p.parse_args(argv)


def doctor(log):
    from piper_dualsense.cli import network_checks
    from piper_dualsense.host import profile_and_limits
    import numpy
    import scipy
    profile, limits = profile_and_limits()
    model = PiperKinematics(limits)
    module = subprocess.run(['modinfo', '-F', 'filename', 'hid_nintendo'], text=True, capture_output=True)
    result = dict(python=sys.executable, python_version=sys.version, numpy=numpy.__version__, scipy=scipy.__version__,
                  kernel=os.uname().release, kernel_nintendo_module=module.stdout.strip(),
                  joycons=discover(), profile_model=profile['model'],
                  kinematics_sha256=hashlib.sha256(URDF.read_bytes()).hexdigest(),
                  tcp_model_offset_m=model.tool[:3, 3].tolist(), network=network_checks(),
                  hardware_motion_verified=False,
                  note='只读枚举与依赖检查；未连接手柄时不能确认 IMU/蓝牙/真机闭环')
    log.write('doctor', **result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def monitor(args, log):
    device = JoyConInput(args.device, input_timeout_s=args.input_timeout)
    try:
        print('静置手柄并松开所有按键，开始 2 秒标定；本命令不连接 ROS。', flush=True)
        device.wait_calibrated()
        start = time.monotonic()
        while not args.seconds or time.monotonic()-start < args.seconds:
            f = device.poll()
            age = time.monotonic()-f.stamp if f is not None else math.inf
            if not math.isfinite(age) or age < 0 or age > args.input_timeout:
                raise RuntimeError(f'Joy-Con 无新报告或时间戳无效；超时 {args.input_timeout:g} 秒')
            row = dict(seq=f.seq, stick=f.stick, orientation_xyzw=f.orientation, buttons=sorted(f.buttons),
                       input_age_s=age, input_fresh=age <= INPUT_HOLD_S)
            print(json.dumps(row), flush=True)
            log.write('input', **row)
            time.sleep(.1)
        return 0
    finally:
        device.close()


def simulate(args, config, log):
    import numpy as np
    from scipy.spatial.transform import Rotation
    from piper_dualsense.host import profile_and_limits
    _, limits = profile_and_limits()
    model = PiperKinematics(limits, args.tcp_offset)
    controller = Controller(model, limits, config)
    measured = dict(zip(NAMES, (0., .65, -.9, .1, .35, 0., .025)))
    initial = dict(measured)
    states, reasons = set(), set()
    movement = np.zeros(7)
    rotation = Rotation.identity()
    previous = np.array([measured[n] for n in NAMES])
    steps = 600
    for i in range(steps):
        buttons, stick = set(), (0., 0.)
        if i == 2:
            buttons.add('plus')
        if 5 <= i < 560:
            buttons.add('zr')
        if 10 <= i < 95:
            stick = (0., .7)
        if 100 <= i < 185:
            stick = (.7, 0.)
        if 190 <= i < 270:
            buttons.add('r')
        if 275 <= i < 355:
            buttons.add('stick')
        if 360 <= i < 480:
            axis = (i-360)//40
            v = np.zeros(3)
            v[axis] = .003
            rotation = rotation*Rotation.from_rotvec(v)
        if i == 490:
            buttons.add('a')
        stamp = i/config.rate_hz
        frame = Frame(stamp, i+1, tuple(rotation.as_quat()), stick, frozenset(buttons))
        out = controller.tick(frame, measured, 1/config.rate_hz, stamp)
        if out.stop:
            raise RuntimeError('离线回放故障：'+out.reason)
        states.add(out.state)
        if out.reason:
            reasons.add(out.reason)
        if out.target:
            values = np.array([out.target[n] for n in NAMES])
            movement += np.abs(values-previous)
            if out.reason != '松开 ZR，保持并重置体感参考':
                ceilings = np.r_[np.full(6, config.joint_speed), config.gripper_speed]/config.rate_hz
                if np.any(np.abs(values-previous) > ceilings+1e-9):
                    raise AssertionError('输出超过速度上限')
            previous = values
            measured = {n: measured[n]+.8*(out.target[n]-measured[n]) for n in NAMES}
        log.write('tick', backend='kinematic_replay', execute=False, state=out.state, target=out.target,
                  input_seq=frame.seq, reason=out.reason, published=False)
    result = dict(backend='kinematic_replay', steps=steps, states=sorted(states),
                  reasons=sorted(reasons), initial=initial, final=measured,
                  cumulative_joint_motion_deg=np.rad2deg(movement[:6]).tolist(), gripper_travel_m=float(movement[6]),
                  hardware_motion_verified=False, collision_simulation=False)
    log.write('simulation_result', **result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser, args = arguments(argv)
    if args.command in ('status', 'prepare'):
        from piper_dualsense.cli import main as existing
        delegated = [args.command, '--log-dir', str(args.log_dir)]
        if getattr(args, 'execute', False):
            delegated.append('--execute')
        return existing(delegated)
    try:
        config = Config(speed_scale=getattr(args, 'speed_scale', 1.), gripper_open_m=getattr(args, 'gripper_open', .07),
                        orientation_gain=getattr(args, 'orientation_gain', 1.),
                        joint_margin_deg=getattr(args, 'joint_margin_deg', 1.),
                        translation_frame=getattr(args, 'translation_frame', 'hand'),
                        hand_reference=getattr(args, 'hand_reference', 'arm'),
                        translation_attitude=getattr(args, 'translation_attitude', 'free'),
                        input_timeout_s=getattr(args, 'input_timeout', DEFAULT_INPUT_TIMEOUT_S))
        if hasattr(args, 'seconds') and (not math.isfinite(args.seconds) or args.seconds < 0):
            raise ValueError('--seconds 必须是有限非负数')
        if hasattr(args, 'tcp_offset'):
            from piper_dualsense.host import profile_and_limits
            _, limits = profile_and_limits()
            PiperKinematics(limits, args.tcp_offset)
        if args.command == 'run':
            from piper_dualsense.capture_session import validate_options
            validate_options(args)
            if args.switch_mode and not args.execute:
                raise ValueError('--switch-mode 需要 --execute')
            if args.execute and not args.session:
                from .supervisor import run
                return run(args, argv)
        if args.command in ('home', 'init'):
            if not math.isfinite(args.speed_deg_s) or not .25 <= args.speed_deg_s <= 15.:
                raise ValueError('--speed-deg-s 必须在 [0.25, 15] 内')
            if not math.isfinite(args.timeout) or not 5. <= args.timeout <= 600.:
                raise ValueError('--timeout 必须在 [5, 600] 内')
            if args.execute and not args.session:
                from .supervisor import run
                return run(args, argv)
        if args.command == 'watchdog':
            if not args.session:
                raise ValueError('watchdog 需要由 supervisor 启动')
            from .watchdog import run
            return run(args.session, args.supervisor_pid)
    except (ValueError, TypeError, OSError, RuntimeError) as e:
        print('ERROR: '+str(e), file=sys.stderr)
        return 4
    log = Log(args.log_dir, args.command)
    if not getattr(args, 'capture_episode', None):
        print('LOG='+str(log.path), flush=True)
    lock = None
    try:
        if args.command == 'mode':
            from .supervisor import acquire_lock
            from .takeover import switch_mode
            lock = acquire_lock()
            return switch_mode(args.execute)
        if args.command == 'doctor':
            return doctor(log)
        if args.command == 'monitor':
            return monitor(args, log)
        if args.command == 'simulate':
            return simulate(args, config, log)
        if args.command in ('run', 'home', 'init'):
            from piper_dualsense.cli import ensure_host_access
            from .supervisor import acquire_lock, validate_inherited_lock
            ensure_host_access()
            if args.execute:
                if args.supervisor_pid != os.getppid():
                    raise RuntimeError('supervisor 父进程不存在或不匹配')
                validate_inherited_lock(args.control_lock_fd)
            else:
                lock = acquire_lock()
            if args.command in ('home', 'init'):
                from .homing import run
                return run(args, log)
            from .ros_node import run
            return run(args, config, log)
    except KeyboardInterrupt:
        return 130
    except Exception as e:
        log.write('error', error=f'{type(e).__name__}: {e}')
        print('ERROR: '+str(e), file=sys.stderr, flush=True)
        return 4
    finally:
        if lock:
            lock.close()
        log.close()
    return 0
