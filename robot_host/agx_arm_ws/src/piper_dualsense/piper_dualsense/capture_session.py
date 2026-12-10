"""Orchestrate the existing piper_capture; never implement a second recorder."""
from datetime import datetime
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import time
import uuid

from .homing import home_before_recording

WS = Path('/home/minghuaz/pan1/agx_arm_ws')
STREAMS = ('/piper/global/image_raw', '/piper/wrist/color/image_raw',
           '/piper/wrist/depth/image_rect_raw', '/feedback/joint_states')
REQUIRED_SUBSCRIPTIONS = STREAMS + ('/control/joint_states', '/piper/global/camera_info',
    '/piper/wrist/color/camera_info', '/piper/wrist/depth/camera_info')


def validate_options(args):
    if args.record:
        if not args.execute:
            raise ValueError('--record 要求 --execute；预览不能作为真实动作示范录制')
        if not args.task.strip():
            raise ValueError('--record 必须配合 --task 指定任务描述')
    elif (args.start_cameras or args.image_mode or args.record_format not in ('mcap', 'compact') or
          args.episode_id or args.task or getattr(args, 'no_camera_preview', False) or
          getattr(args, 'home', False) or getattr(args, 'home_timeout', 90) != 90):
        raise ValueError('录制相关参数需要同时指定 --record')
    if not math.isfinite(getattr(args, 'home_timeout', 90)) or not 1 <= getattr(args, 'home_timeout', 90) <= 300:
        raise ValueError('--home-timeout 必须是 1..300 的有限秒数')
    if getattr(args, 'home_timeout', 90) != 90 and not getattr(args, 'home', False):
        raise ValueError('--home-timeout 需要同时指定 --home；默认不回零')
    if args.image_mode and args.record_format not in ('lerobot-v3', 'openpi-v21'):
        raise ValueError('--image-mode 只适用于 lerobot-v3 / openpi-v21')
    if args.episode_id and (not re.fullmatch(r'[\w.-]+', args.episode_id) or args.episode_id in ('.', '..')):
        raise ValueError('--episode-id 只能是单个目录名，不能含路径或覆盖已有会话')
    if args.record and args.record_format == 'compact':
        if not 1 <= args.fps <= 60:
            raise ValueError('--fps 必须是 1..60 的整数')
        for field in ('max_dt_ms', 'max_action_age_ms', 'max_gap_ms', 'max_clock_offset_ms', 'global_fps'):
            value = getattr(args, field)
            if not math.isfinite(value) or value <= 0:
                raise ValueError('--' + field.replace('_', '-') + ' 必须是正有限数')
        if any(v <= 0 or v % 2 for v in (args.global_width, args.global_height)):
            raise ValueError('全景分辨率必须是正偶数')
        if not re.fullmatch(r'[1-9]\d*x[1-9]\d*x[1-9]\d*', args.wrist_profile):
            raise ValueError('--wrist-profile 格式为 WIDTHxHEIGHTxFPS')
        if args.depth_scale_m is not None and (not math.isfinite(args.depth_scale_m) or args.depth_scale_m <= 0):
            raise ValueError('--depth-scale-m 必须是已确认的正有限数')


def capture_environment():
    """Same process-local paths as the existing piper_capture/scripts/env.sh."""
    env = os.environ.copy()
    vendor = WS / 'vendor/usb_cam/opt/ros/jazzy'
    for name, prefix in (
        ('AMENT_PREFIX_PATH', str(vendor)), ('LD_LIBRARY_PATH', str(vendor / 'lib')),
        ('PYTHONPATH', str(WS / 'src/piper_capture') + ':/home/minghuaz/pan1/openpi/packages/openpi-client/src')):
        env[name] = prefix + (':' + env[name] if env.get(name) else '')
    env.setdefault('HF_HOME', '/home/minghuaz/pan1/piper_data/huggingface')
    env.setdefault('HF_DATASETS_CACHE', env['HF_HOME'] + '/datasets')
    env['HF_HUB_OFFLINE'] = '1'
    env['HF_DATASETS_OFFLINE'] = '1'
    return env


def camera_snapshot():
    from piper_capture.record import graph_snapshot
    return graph_snapshot(wait=1)


def stop_process(proc, timeout=60):
    if proc is None:
        return None
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGINT)
        except ProcessLookupError:
            pass
    try:
        return proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            return proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            return proc.wait(timeout=5)


class CaptureSession:
    def default_session_id(self, directory):
        return 'teleop_' + datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:6]

    def __init__(self, args):
        validate_options(args)
        self.args = args
        directory = args.save_dir.expanduser().resolve()
        self.session_id = args.episode_id or self.default_session_id(directory)
        self.root = directory / self.session_id
        self.raw = self.root / 'raw'
        self.environment = capture_environment()
        self.recorder = None
        self.preview = None
        self.created = False
        self.displayed_episode_problem = None
        self.camera_processes = []
        self.handles = []
        self.meta = dict(schema_version=1, session_id=self.session_id, task=args.task,
                         speed_scale=args.speed_scale, format=args.record_format,
                         image_mode=args.image_mode, root=str(self.root), raw_episode=str(self.raw),
                         home_before_recording=getattr(args, 'home', False),
                         camera_preview=not getattr(args, 'no_camera_preview', False),
                         status='created', cameras_started=[], commands=[])
        if args.record_format == 'compact':
            self.meta['dataset'] = str(args.dataset.expanduser().resolve())

    def write_meta(self, **fields):
        self.meta.update(fields)
        path = self.root / 'session.json'
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(self.meta, ensure_ascii=False, indent=2) + '\n')
        tmp.replace(path)

    def spawn(self, command, logfile):
        handle = logfile.open('x')
        self.handles.append(handle)
        self.meta['commands'].append(command)
        self.write_meta()
        return subprocess.Popen(command, env=self.environment, stdout=handle,
                                stderr=subprocess.STDOUT, start_new_session=True)

    def start(self):
        # Exclusive creation is the final no-overwrite check, including races.
        self.root.mkdir(parents=True, exist_ok=False)
        self.created = True
        self.write_meta()
        print('RECORD_SESSION=' + str(self.root), flush=True)
        if self.meta['camera_preview']:
            from piper_capture.camera_preview import require_display
            require_display()
        snapshot = camera_snapshot()
        compact_mode = self.args.record_format == 'compact'
        streams = STREAMS
        pi05_capture = (compact_mode and self.args.dataset_format == 'v3.0' and
                        self.meta.get('teleoperator') == 'piper_joycon')
        wrist_reused = False
        for name, topics, launch in (
            ('wrist', [t for t in streams if '/wrist/' in t], 'wrist_existing.launch.py'),
            ('global', STREAMS[:1], 'c960.launch.py')):
            counts = [len(snapshot.get(t, {}).get('publishers', [])) for t in topics]
            if any(n > 1 for n in counts):
                raise RuntimeError(f'{name} 相机存在重复发布者，请先处理')
            if pi05_capture and name == 'wrist':
                from piper_capture.wrist_settings import apply_wrist_settings, local_wrist_drivers
                drivers = local_wrist_drivers()
                if len(drivers) > 1:
                    raise RuntimeError(f'D405 已有多个腕部驱动 PID {drivers}，请关闭重复的相机 launch')
                if drivers or counts[0] == 1:
                    try:
                        settings = apply_wrist_settings(self.args.wrist_profile)
                    except RuntimeError as exc:
                        if drivers:
                            raise RuntimeError(f'已有 D405 驱动 PID {drivers[0]}，复用失败：{exc}。'
                                               '请在原相机终端按 Ctrl+C 停止旧 launch 后重试') from exc
                        raise
                    self.write_meta(wrist_settings=settings)
                    wrist_reused = True
                    continue
            if all(n == 1 for n in counts):
                continue
            if any(counts):
                raise RuntimeError(f'{name} 相机仅部分流正常；不会再启动一个竞争进程')
            if not self.args.start_cameras:
                raise RuntimeError('相机话题缺失：' + ', '.join(topics) +
                    '；先启动相机，或加 --start-cameras 自动启动缺少的相机')
            camera_args = ['enable_depth:=true'] if name == 'wrist' else []
            if self.args.record_format == 'compact':
                camera_args = ([f'depth_module.color_profile:={self.args.wrist_profile}'] if name == 'wrist' else
                    [f'width:={self.args.global_width}', f'height:={self.args.global_height}', f'fps:={self.args.global_fps}'])
            if pi05_capture and name == 'wrist':
                # Avoid disconnecting and re-enumerating the D405 on each new recording.
                camera_args.append('initial_reset:=false')
            proc = self.spawn([sys.executable, '/opt/ros/jazzy/bin/ros2', 'launch',
                               'piper_capture', launch] + camera_args, self.root / (name + '_camera.log'))
            self.camera_processes.append((name, proc))
            self.meta['cameras_started'].append(name)
            self.write_meta(status='starting_cameras')
        if self.camera_processes or wrist_reused:
            end = time.monotonic() + 45
            while True:
                for name, proc in self.camera_processes:
                    if proc.poll() is not None:
                        raise RuntimeError(f'{name} 相机启动失败，请查看 {self.root / (name + "_camera.log")}')
                snapshot = camera_snapshot()
                if all(len(snapshot.get(t, {}).get('publishers', [])) == 1 for t in streams):
                    break
                if time.monotonic() > end:
                    raise RuntimeError('等待相机/机械臂反馈超时；未启动遥操作，请查看会话相机日志')
                time.sleep(.2)
        if pi05_capture:
            from rclpy.qos import ReliabilityPolicy
            global_publishers = snapshot.get(STREAMS[0], {}).get('publishers', [])
            if (len(global_publishers) != 1 or
                    global_publishers[0]['reliability'] != str(ReliabilityPolicy.RELIABLE)):
                raise RuntimeError(f'C960 {STREAMS[0]} 需要一个 RELIABLE 发布端；'
                                   '请用 piper overview 启动本机 usb_cam 配置')
            self.write_meta(global_image_publisher_qos='RELIABLE')
            if not wrist_reused:
                from piper_capture.wrist_settings import apply_wrist_settings
                self.write_meta(wrist_settings=apply_wrist_settings(self.args.wrist_profile))
            if 'global' not in self.meta['cameras_started']:
                from piper_capture.c960_settings import apply_controls, parameters
                _, _, actual = apply_controls(parameters())
                self.write_meta(c960_locked_controls=actual)
        if self.meta['camera_preview']:
            self.start_preview()
        if self.meta['home_before_recording']:
            self.set_preview_phase('HOMING - recording has not started')
            self.write_meta(status='homing')
            try:
                home_before_recording(timeout=self.args.home_timeout,
                    alive_check=self.require_processes, report=self.home_report, lock_fd=getattr(self, "control_lock_fd", None))
            except BaseException:
                self.write_meta(status='home_failed')
                raise
        else:
            self.home_report(status='skipped', reason='--home not supplied; recording from current pose')
        self.set_preview_phase('STARTING RECORDER')
        if self.args.record_format == 'compact':
            command = [sys.executable, '-m', 'piper_capture.cli', 'compact-record',
                '--dataset', str(self.args.dataset), '--repo-id', self.args.repo_id,
                '--format', self.args.dataset_format, '--task', self.args.task,
                '--status-file', str(self.root / 'compact_status.json')]
            for field in ('fps', 'max_dt_ms', 'max_action_age_ms', 'max_gap_ms', 'max_clock_offset_ms',
                          'time_base', 'depth_scale_m', 'codec', 'crf', 'video_preset', 'writer_queue'):
                if getattr(self.args, field) is not None:
                    command += ['--' + field.replace('_', '-'), str(getattr(self.args, field))]
            if self.meta.get('teleoperator') == 'piper_joycon':
                command += ['--joycon-session']
            elif self.args.auto_start:
                command += ['--auto-start']
        else:
            command = [sys.executable, '-m', 'piper_capture.cli', 'record',
                       '--data-root', str(self.root), '--episode-id', 'raw', '--task', self.args.task]
        self.recorder = self.spawn(command, self.root / 'capture.log')
        self.write_meta(status='starting_recorder')
        end = time.monotonic() + 90
        while time.monotonic() < end:
            self.require_processes()
            if self.args.record_format == 'compact':
                path = self.root / 'compact_status.json'
                try:
                    compact = json.loads(path.read_text())
                except (FileNotFoundError, ValueError):
                    compact = {}
                if compact.get('ready'):
                    self.write_meta(status='recording', recording_ready_ns=time.time_ns())
                    episode_command = getattr(self, 'episode_command', 'piperepisode')
                    dataset_argument = shlex.quote(self.meta['dataset'])
                    if self.args.auto_start and self.meta.get('teleoperator') != 'piper_joycon':
                        self.set_preview_phase('RECORDING - Options then L1 to operate')
                        print('紧凑数据集已就绪并自动开始采集：' + self.meta['dataset'] + '\n'
                              '按原来的手柄方式操作；完成后 Ctrl+C，等待保存完成。', flush=True)
                    else:
                        self.set_preview_phase(f'READY - use {episode_command} start / stop / discard')
                        default = os.environ.get('JOYCON_DATASET')
                        same_dataset = (episode_command == 'joycon episode' and default and
                                        Path(default).expanduser().resolve() == Path(self.meta['dataset']))
                        suffix = '' if same_dataset else ' --dataset ' + dataset_argument
                        print(f'解锁后在另一终端开始示范  {episode_command} start{suffix}\n'
                              f'保存示范  {episode_command} stop{suffix}   丢弃  {episode_command} discard{suffix}',
                              flush=True)
                    return
                time.sleep(.1)
                continue
            path = self.raw / 'recorder.log'
            text = path.read_text(errors='replace') if path.exists() else ''
            subscribed = set(re.findall(r"Subscribed to topic '([^']+)'", text))
            if 'Recording...' in text and set(REQUIRED_SUBSCRIPTIONS).issubset(subscribed):
                self.write_meta(status='recording', recording_ready_ns=time.time_ns())
                self.set_preview_phase('RECORDING - Options then L1 to operate')
                print('录制已就绪，开始启动手柄遥操作。', flush=True)
                return
            time.sleep(.1)
        raise RuntimeError('录制订阅就绪超时；没有启动遥操作，请查看 ' + str(path))

    def home_report(self, **fields):
        self.meta.setdefault('homing', {}).update(fields)
        self.write_meta()
        path = self.root / 'homing.json'
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(self.meta['homing'], ensure_ascii=False, indent=2) + '\n')
        temporary.replace(path)

    def set_preview_phase(self, phase):
        temporary = self.root / 'camera_preview_phase.tmp'
        temporary.write_text(json.dumps({'phase': phase}) + '\n')
        temporary.replace(self.root / 'camera_preview_phase.json')

    def start_preview(self):
        self.set_preview_phase('PREPARING - waiting for both RGB streams')
        self.preview = self.spawn([sys.executable, '-m', 'piper_capture.camera_preview',
            '--status-file', str(self.root / 'camera_preview_status.json'),
            '--phase-file', str(self.root / 'camera_preview_phase.json')], self.root / 'camera_preview.log')
        self.write_meta(status='starting_preview')
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            if self.preview.poll() is not None:
                raise RuntimeError('双相机预览窗口启动失败；未回零，请查看 camera_preview.log')
            status = self.preview_status()
            if status.get('status') == 'ready':
                problem = self.preview_problem(status)
                if problem:
                    raise RuntimeError(problem)
                return
            time.sleep(.05)
        raise RuntimeError('等待双相机预览超时；未回零或录制，请查看 camera_preview.log')

    def preview_status(self):
        try:
            return json.loads((self.root / 'camera_preview_status.json').read_text())
        except (FileNotFoundError, ValueError):
            return {}

    @staticmethod
    def preview_problem(status, ignore_stale_rgb=False):
        if status.get('status') != 'ready':
            return '相机预览未就绪或窗口已关闭'
        now = time.monotonic()
        if now - status.get('updated_monotonic', 0) > 2:
            return '相机预览进程停止更新'
        if not ignore_stale_rgb:
            stale = [name for key, name in (('wrist_rgb', '腕部 D405'), ('global_rgb', '全局 C960'))
                     if now - (status.get('streams', {}).get(key, {}).get('received_monotonic') or 0) > 2]
            if stale:
                return '相机预览超过 2 秒未收到 RGB：' + '、'.join(stale)
        return None

    def require_processes(self):
        problem = self.failure()
        if problem:
            raise RuntimeError(problem)

    def failure(self):
        if self.recorder is not None and self.recorder.poll() is not None:
            phase = '启动时' if self.meta['status'] == 'starting_recorder' else '遥操作期间'
            return f'piper_capture 在{phase}退出，请查看 {self.root / "capture.log"}'
        if self.args.record_format == 'compact':
            path = self.root / 'compact_status.json'
            try:
                compact = json.loads(path.read_text())
                issue = compact.get('episode_problem')
                if issue and issue != self.displayed_episode_problem:
                    print(f'当前示范无法保存（{issue}），请执行 discard。', flush=True)
                self.displayed_episode_problem = issue
                if compact.get('error'):
                    return '紧凑存储错误：' + compact['error']
            except (FileNotFoundError, ValueError):
                pass
        # A lost RGB stream during a demo is reported by compact-record; keep discard available.
        recording_rgb = self.args.record_format == 'compact' and self.meta['status'] == 'recording'
        for name, proc in self.camera_processes:
            if proc.poll() is not None and not recording_rgb:
                return name + ' 相机在遥操作期间退出'
        if self.preview is not None:
            if self.preview.poll() is not None:
                return '相机预览窗口已关闭或进程退出'
            # During recording the recorder handles RGB loss and keeps discard available.
            return self.preview_problem(self.preview_status(), ignore_stale_rgb=recording_rgb)
        return None

    def stop(self, control_return_code=None):
        if not self.created:
            return False
        try:
            self.set_preview_phase('STOPPING - closing capture session')
            rc = stop_process(self.recorder)
        finally:
            if self.preview is not None:
                stop_process(self.preview, timeout=5)
            for _, proc in reversed(self.camera_processes):
                stop_process(proc, timeout=15)
            for handle in self.handles:
                handle.close()
        metadata = (self.root / 'compact_status.json' if self.args.record_format == 'compact' else self.raw / 'episode.json')
        raw_status = json.loads(metadata.read_text()).get('status') if metadata.exists() else 'not_created'
        complete = rc == 0 and raw_status == 'complete'
        if self.args.record_format == 'compact' and self.meta.get('teleoperator') == 'piper_joycon':
            complete = complete and control_return_code == 0
        self.write_meta(status='recorded' if complete else ('home_failed' if self.meta['status'] == 'home_failed' else 'record_failed'), recorder_return_code=rc,
                        raw_status=raw_status, control_return_code=control_return_code)
        return complete

    def convert(self):
        if self.args.record_format == 'compact':
            self.write_meta(status='complete', raw_status='not_applicable_no_bag', dataset=self.meta['dataset'])
            status = json.loads((self.root / 'compact_status.json').read_text())
            if status.get('outcome') == 'discard':
                print('本条示范已丢弃。', flush=True)
            else:
                print('原始集合 ' + self.meta['dataset'], flush=True)
            return Path(self.meta['dataset'])
        return convert_session(self.root, self.args.record_format, self.args.image_mode, self.environment)


def conversion_commands(root, format_name, image_mode=None):
    root = Path(root)
    prefix = [sys.executable, '-m', 'piper_capture.cli']
    if format_name == 'mcap':
        return []
    if format_name not in ('aligned', 'lerobot-v3', 'openpi-v21'):
        raise ValueError('未知录制格式')
    commands = [prefix + ['export', str(root / 'raw'), '--output', str(root / 'aligned'),
                         '--fps', '15', '--allow-sparse-actions', '--max-action-age-ms', '250']]
    if format_name != 'aligned':
        version = 'v3.0' if format_name == 'lerobot-v3' else 'openpi-v2.1'
        mode = image_mode or ('video' if format_name == 'lerobot-v3' else 'image')
        output = root / ('lerobot_v3' if format_name == 'lerobot-v3' else 'openpi_v21')
        commands += [prefix + ['lerobot', str(root / 'aligned'), '--output', str(output),
                               '--repo-id', 'local/' + root.name, '--format', version, '--image-mode', mode],
                     prefix + ['check', str(output), '--repo-id', 'local/' + root.name]]
    return commands


def convert_session(root, format_name, image_mode=None, environment=None):
    root = Path(root)
    commands = conversion_commands(root, format_name, image_mode)
    meta_path = root / 'session.json'
    meta = json.loads(meta_path.read_text())
    meta['postprocess_commands'] = commands
    meta['status'] = 'exporting' if commands else 'complete'
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + '\n')
    try:
        with (root / 'postprocess.log').open('x') as handle:
            for cmd in commands:
                print('离线处理：' + cmd[3] + '；详情 ' + str(root / 'postprocess.log'), flush=True)
                result = subprocess.run(cmd, env=environment or capture_environment(), stdout=handle, stderr=subprocess.STDOUT)
                if result.returncode:
                    raise RuntimeError(f'{cmd[3]} 失败；原始数据已保留，请查看 {root / "postprocess.log"}')
        meta['status'] = 'complete'
    except BaseException as e:
        meta.update(status='export_failed', export_error=f'{type(e).__name__}: {e}')
        raise
    finally:
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + '\n')
    print('保存完成：' + str(root), flush=True)
    return root
