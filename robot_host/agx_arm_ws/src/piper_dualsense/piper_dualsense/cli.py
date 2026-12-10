"""Local launch, inspection, preview, simulation and evidence reporting."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import math
from pathlib import Path
import socket
import sys
import time
import uuid

from . import __version__
from .core import Config, Controller, NAMES, Pad, boundary_recovery, scaled_config, MAX_SPEED_SCALE, MAX_JOINT_SPEED_DEG_S
from .linux_input import DualSense, discover

DEFAULT_LOGS = Path('/home/minghuaz/pan1/piper_dualsense_logs')


class Log:
    def __init__(self, directory, name):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.started = time.monotonic()
        self.path = directory / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') +
                                 '_' + name + '_' + uuid.uuid4().hex[:8] + '.jsonl')
        self.file = self.path.open('x')
        self.write('metadata', version=__version__, name=name)

    def elapsed(self):
        return time.monotonic() - self.started

    def write(self, event, **fields):
        row = dict(event=event, wall_ns=time.time_ns(), elapsed_s=self.elapsed(), **fields)
        self.file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        self.file.flush()

    def close(self):
        self.file.close()


def arguments(argv=None):
    parser = argparse.ArgumentParser(description='Sony DualSense → PiPER 六轴/夹爪遥操作；默认预览')
    parser.add_argument('--version', action='version', version=__version__)
    sub = parser.add_subparsers(dest='command', required=True)
    for name, text in (
        ('doctor', '只读硬件/环境检查，不初始化 ROS'),
        ('pad', '只读摇杆和按钮，不连接 ROS'),
        ('status', '只读机械臂反馈'),
        ('prepare', '检查，或显式使能并发送当前位置保持目标'),
        ('recover', '预览/执行不超过 0.5° 的合法边界内移，非回零'),
        ('run', '手柄控制；无 --execute 时只发布预览'),
        ('simulate', '无 ROS/硬件的确定性控制场景'),
        ('audit', '审计遥操作 JSONL，拒绝把模拟当真机'),
        ('watchdog', '由 start.sh 启动的独立软件看门狗')):
        p = sub.add_parser(name, help=text)
        if name not in ('audit', 'watchdog'):
            p.add_argument('--log-dir', type=Path, default=DEFAULT_LOGS)
        if name in ('run', 'prepare', 'recover', 'simulate'):
            p.add_argument('--config', type=Path)
        if name in ('run', 'prepare', 'recover'):
            p.add_argument('--execute', '-x', action='store_true', help='允许真实使能/运动；现场确认工作空间后使用')
        if name in ('pad', 'run'):
            p.add_argument('--device', help='可选 /dev/input/eventN；自动校验 Sony 身份')
            p.add_argument('--seconds', '--duration', '-d', type=float, default=0, help='0 持续运行，正数为运行秒数')
        if name in ('run', 'watchdog'):
            p.add_argument('--session', help=argparse.SUPPRESS)
        if name == 'run':
            p.add_argument('--speed-scale', '--speed', '-s', type=float, default=1.0,
                           help=f'速度/加速度倍率 0.25..{MAX_SPEED_SCALE:g}，默认 1；关节目标速度上限 {MAX_JOINT_SPEED_DEG_S:g}°/s')
            p.add_argument('--record', '-r', action='store_true', help='启用现有 piper_capture 同步录制；默认关闭')
            p.add_argument('--save-dir', '--output', '-o', type=Path, default=Path('/home/minghuaz/pan1/piper_data/teleop'),
                           help='录制会话的保存根目录，每次新建子目录')
            p.add_argument('--episode-id', '--episode', '-n', help='可选会话名，不能覆盖已有目录')
            p.add_argument('--task', '-t', default='', help='开启录制时必填的任务描述')
            p.add_argument('--record-format', '--format', '-f', choices=('compact', 'mcap', 'aligned', 'lerobot-v3', 'openpi-v21'),
                           default='compact', help='默认 compact：官方 LeRobot 视频+独立深度；旧格式显式选择时保留原始 bag')
            from piper_capture.storage_options import add_live_storage_options
            add_live_storage_options(p)
            p.add_argument('--image-mode', choices=('video', 'image'),
                           help='LeRobot RGB 存储；v3 默认 video，OpenPI v2.1 默认 image')
            p.add_argument('--start-cameras', '--cameras', action='store_true',
                           help='录制时启动缺少的 D405/C960；已有发布者时复用，只关闭本次启动的相机')
            p.add_argument('--no-camera-preview', '--no-preview', action='store_true',
                           help='显式关闭录制的双 RGB 桌面窗口；默认开启，需本机图形桌面')
            p.add_argument('--home', '-H', action='store_true',
                           help='可选：录制前六轴回零并从反馈确认到位；默认不回零，夹爪开口保持')
            p.add_argument('--home-timeout', type=float, default=90,
                           help='启用 --home 时的回零反馈确认超时（秒，默认 90）')
            p.add_argument('--capture-episode', help=argparse.SUPPRESS)
        if name == 'audit':
            p.add_argument('file', type=Path)
            p.add_argument('--require-motion', action='store_true', help='要求六轴和夹爪均有测得运动')
            p.add_argument('--output', type=Path)
    return parser, parser.parse_args(argv)


def network_checks():
    result = {}
    for name, family, kind, protocol in (
        ('udp_socket', socket.AF_INET, socket.SOCK_DGRAM, 0),
        ('can_socket', socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)):
        try:
            with socket.socket(family, kind, protocol):
                pass
            result[name] = {'ok': True}
        except OSError as e:
            result[name] = {'ok': False, 'error': str(e)}
    return result


def ensure_host_access():
    checks = network_checks()
    if not checks['udp_socket']['ok']:
        raise RuntimeError('执行环境禁止 UDP/ROS 通信；请在本机普通终端运行 scripts/start.sh。' +
                           checks['udp_socket']['error'])


def doctor(log):
    from .host import profile_and_limits
    devices = discover()
    checks = network_checks()
    checks['python'] = {'version': sys.version, 'executable': sys.executable}
    checks['devices'] = devices
    checks['input_readable'] = bool(devices) and all(Path(x['path']).exists() and
        __import__('os').access(x['path'], __import__('os').R_OK) for x in devices)
    canpath = Path('/sys/class/net/can0')
    checks['can0'] = {}
    for key in ('operstate', 'flags', 'statistics/rx_packets', 'statistics/tx_packets',
                'statistics/rx_errors', 'statistics/tx_errors'):
        path = canpath / key
        checks['can0'][key] = path.read_text().strip() if path.exists() else None
    try:
        profile, limits = profile_and_limits()
        checks['profile'] = {'ok': True, 'model': profile['model'], 'limits': limits}
    except Exception as e:
        checks['profile'] = {'ok': False, 'error': str(e)}
    # Enumeration/counters are NOT proof of feedback, bitrate or robot motion.
    checks['hardware_motion_verified'] = False
    checks['note'] = '此命令不读 CAN 帧、不发送命令；枚举成功不等于真机闭环验收成功'
    log.write('doctor', **checks)
    print(json.dumps(checks, ensure_ascii=False, indent=2))
    return 0 if checks['input_readable'] and checks['udp_socket']['ok'] and checks['profile']['ok'] else 3


def pad_monitor(args, log):
    device = DualSense(args.device)
    previous = None
    try:
        while not args.seconds or log.elapsed() < args.seconds:
            pad = device.sample()
            display = (tuple(round(pad.axes[n], 2) for n in pad.axes), tuple(sorted(pad.buttons)))
            if display != previous:
                print(json.dumps({'axes': pad.axes, 'buttons': sorted(pad.buttons)}, ensure_ascii=False), flush=True)
                previous = display
            log.write('pad', axes=pad.axes, buttons=sorted(pad.buttons), device=device.path)
            time.sleep(0.02)
    except KeyboardInterrupt:
        pass
    finally:
        device.close()
    return 0


def prepare_or_status(args, config, log):
    from .host import HostRos
    ensure_host_access()
    executing = args.command == 'prepare' and args.execute
    host = HostRos('piper_dualsense_prepare' if executing else 'piper_dualsense_status', command=executing)
    try:
        if executing:
            host.wait_ready(enabled=False, graph=True, stationary=True, allow_mode_transition=True)
        else:
            host.observe()
        snapshot = host.snapshot()
        log.write('before', execute=executing, snapshot=snapshot)
        if not executing:
            print(json.dumps(snapshot, ensure_ascii=False, indent=2))
            print('只读完成。prepare --execute 会使能六轴、打开控制门、按当前位置使能夹爪。')
            return 0
        # No home/exit_teach command: those callbacks can move to zero.
        log.write('service', topic='/enable_agx_arm', value=True)
        host.call('/enable_agx_arm', True)
        # Motor diagnostics may take a full 2 Hz period to reflect the enable.
        end = time.monotonic() + 4
        while True:
            host.spin(0.01)
            problem = host.health_problem(False, allow_mode_transition=True)
            for name in NAMES[:6]:
                motor = host.store.fresh_diagnostic('motor', name, time.monotonic(), host.ros_ns())
                if host.core.boolean(motor.values.get('enabled')) is not True:
                    problem += f'; {name} 尚未确认使能'
            if not problem:
                break
            if time.monotonic() > end:
                raise RuntimeError('六轴使能未得到反馈确认：' + problem)
        if host.graph_issues():
            raise RuntimeError('; '.join(host.graph_issues()))
        host.call('/control_enable', True)
        current = host.measured()
        current = {n: max(host.limits[n][0], min(host.limits[n][1], current[n])) for n in NAMES}
        # Complete seven-position snapshot; this also enables the gripper using
        # the audited official callback. No guessed/zero initial targets.
        host.publish(current, config.force_n)
        log.write('prepare_hold', execute=True, target=current, force_n=config.force_n)
        print('已发送完整当前位置保持目标以请求 CAN 位置控制；等待 ctrl_mode=1 的真实反馈。', flush=True)
        host.wait_ready(enabled=True, stationary=True)
        log.write('prepared', execute=True, snapshot=host.snapshot())
        print('已从新鲜反馈确认 CAN 模式、六轴与夹爪使能且无故障。下一步启动 run。')
        return 0
    except BaseException:
        if executing:
            host.best_effort_stop()
            host.drain()
        raise
    finally:
        host.close()


def simulate(config, log):
    from .host import profile_and_limits
    _, limits = profile_and_limits()
    controller = Controller(limits, config)
    measured = dict(zip(NAMES, (0.0, 0.6, -0.8, 0.0, 0.2, 0.0, 0.025)))
    steps = 0
    states = set()
    last_target = dict(measured)
    for i in range(350):
        axes = dict(Pad().axes)
        buttons = set()
        if i == 1:
            buttons.add('options')
        if 5 <= i < 330:
            buttons.add('l1')
        if 10 <= i < 320:
            segment = min(6, (i - 10) // 44)
            key = ('lx', 'ly', 'dy', 'rx', 'ry', 'dx', 'r2')[segment]
            axes[key] = 0.7
        pad = Pad(axes, frozenset(buttons))
        out = controller.tick(pad, measured, 1 / config.rate_hz)
        if out.stop:
            raise RuntimeError('模拟异常：' + out.reason)
        states.add(out.state)
        log.write('tick', backend='deterministic_simulation', execute=False, state=out.state,
                  reason=out.reason, axes=axes, buttons=sorted(buttons), measured=dict(measured),
                  target=out.target, published=False, limited=out.limited, dt_s=1 / config.rate_hz)
        if out.target:
            for n in NAMES[:6]:
                if out.reason != '松手保持':
                    assert abs(out.target[n] - last_target[n]) <= math.radians(config.joint_speed_deg_s) / config.rate_hz + 1e-10
            last_target = dict(out.target)
            measured = {n: measured[n] + 0.6 * (out.target[n] - measured[n]) for n in NAMES}
        steps += 1
    result = {'backend': 'deterministic_simulation', 'hardware_motion_verified': False,
              'steps': steps, 'states': sorted(states), 'final_positions': measured,
              'purpose': '验证映射/状态机/控制限速；没有物理动力学或碰撞仿真'}
    log.write('simulation_result', **result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def recover(args, config, log):
    from .host import HostRos
    ensure_host_access()
    host = HostRos('piper_dualsense_recover', command=args.execute)
    sent = False
    success = False
    try:
        current = host.wait_ready(enabled=args.execute, stationary=True, validate_limits=False)
        target, changes = boundary_recovery(current, host.limits)
        plan = {'changes_deg': changes, 'full_target_rad_or_m': target,
                'execute': args.execute, 'note': '小幅向合法范围内移动；不是回零，也不修改限位'}
        print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
        log.write('recovery_plan', **plan)
        if not args.execute or not changes:
            if changes:
                print('仅预览。现场确认路径无障碍后用 recover --execute；执行时会重新读取并计算。')
            else:
                print('反馈均在合法范围，无需恢复。')
            return 0
        # This command never enables motors: execution requires existing healthy
        # CAN control and all seven actuators enabled, as observed on this host.
        problem = host.health_problem(True)
        if problem or host.graph_issues():
            raise RuntimeError(problem + '; '.join(host.graph_issues()))
        host.call('/control_enable', True)
        # Recalculate from current feedback after service processing.
        current = host.measured(validate_limits=False)
        target, changes = boundary_recovery(current, host.limits)
        sequence = host.store.sequence
        host.publish(target, config.force_n)
        sent = True
        log.write('recovery_sent', execute=True, target=target, changes_deg=changes, source_sequence=sequence)
        end = time.monotonic() + 8
        stable_since = None
        while time.monotonic() < end:
            host.spin(.005)
            measured = host.measured(validate_limits=False)
            problem = host.health_problem(True)
            if problem or host.graph_issues():
                raise RuntimeError(problem + '; '.join(host.graph_issues()))
            if host.store.sequence <= sequence:
                continue
            sequence = host.store.sequence
            legal = all(host.limits[n][0] <= measured[n] <= host.limits[n][1] for n in NAMES)
            reached = all(abs(measured[n] - target[n]) <=
                          (0.0005 if n == 'gripper' else math.radians(.05)) for n in NAMES)
            if legal and reached:
                stable_since = stable_since or time.monotonic()
                if time.monotonic() - stable_since >= .25:
                    success = True
                    log.write('recovery_reached', execute=True, measured=measured, target=target)
                    print('已由连续新反馈确认：七维均在合法范围，目标误差满足容差并稳定 0.25 秒。')
                    return 0
            else:
                stable_since = None
        raise RuntimeError('恢复目标已发送，但 8 秒内未确认到位；没有重发')
    finally:
        if args.execute and sent and not success:
            host.best_effort_stop()
            host.drain()
        host.close()


def audit(args):
    rows = [json.loads(line) for line in args.file.read_text().splitlines() if line.strip()]
    starts = [r for r in rows if r.get('event') == 'start']
    ticks = [r for r in rows if r.get('event') == 'tick']
    simulated = any(r.get('backend') == 'deterministic_simulation' for r in rows)
    execute = bool(starts) and all(r.get('execute') is True for r in starts) and not simulated
    measured = [r['measured'] for r in ticks if r.get('measured')]
    ranges = {n: max(p[n] for p in measured) - min(p[n] for p in measured) for n in NAMES} if measured else {}
    thresholds = {n: (0.0005 if n == 'gripper' else math.radians(0.1)) for n in NAMES}
    observed = [n for n in NAMES if ranges.get(n, 0) >= thresholds[n]]
    errors = [r for r in rows if r.get('event') == 'error']
    faults = [r.get('reason') for r in ticks if r.get('state') == 'FAULT']
    result = {'source': str(args.file.resolve()), 'simulated': simulated, 'execute_session': execute,
              'tick_count': len(ticks), 'published_target_count': sum(r.get('published') is True for r in ticks),
              'measured_range_rad_or_m': ranges, 'motion_observed_axes': observed,
              'states': sorted(set(r['state'] for r in ticks)), 'faults': faults, 'errors': errors,
              'max_loop_dt_s': max((r['dt_s'] for r in ticks), default=None),
              'all_seven_axes_motion_observed': execute and len(observed) == 7,
              'note': '运动范围只证明反馈变化；不证明碰撞安全、抓取成功、跟踪精度或完整现场验收'}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if not args.require_motion or result['all_seven_axes_motion_observed'] else 4


def main(argv=None):
    parser, args = arguments(argv)
    if hasattr(args, 'seconds') and (not math.isfinite(args.seconds) or args.seconds < 0):
        parser.error('--seconds 必须为有限非负数')
    try:
        config = Config(**json.loads(args.config.read_text())) if getattr(args, 'config', None) else Config()
        if args.command == 'run':
            config = scaled_config(config, args.speed_scale)
            from .capture_session import validate_options
            validate_options(args)
    except (ValueError, TypeError, OSError) as e:
        parser.error(str(e))
    if args.command == 'audit':
        return audit(args)
    if args.command == 'watchdog':
        if not args.session:
            parser.error('watchdog 必须由 start.sh 传入 session')
        ensure_host_access()
        from .watchdog import run
        return run(args.session)
    log = Log(args.log_dir, args.command)
    print('LOG=' + str(log.path), flush=True)
    lock_file = None
    try:
        if (args.command in ('prepare', 'recover') and args.execute) or args.command == 'run':
            DEFAULT_LOGS.mkdir(parents=True, exist_ok=True)
            lock_file = (DEFAULT_LOGS / '.control.lock').open('a')
            try:
                fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError('已有遥操作/准备程序持有本机控制锁，请先停止它') from None
        if args.command == 'doctor':
            return doctor(log)
        if args.command == 'pad':
            return pad_monitor(args, log)
        if args.command in ('status', 'prepare'):
            return prepare_or_status(args, config, log)
        if args.command == 'simulate':
            return simulate(config, log)
        if args.command == 'recover':
            return recover(args, config, log)
        if args.command == 'run':
            ensure_host_access()
            from .ros_node import run
            return run(args, config, log)
    except KeyboardInterrupt:
        return 130
    except Exception as e:
        log.write('error', error=f'{type(e).__name__}: {e}')
        print(f'ERROR: {e}', file=sys.stderr, flush=True)
        return 4
    finally:
        if lock_file:
            lock_file.close()
        log.close()
