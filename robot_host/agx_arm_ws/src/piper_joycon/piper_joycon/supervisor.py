"""Python owns the shared lock, recording, controller and independent watchdog."""
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

from piper_dualsense.capture_session import CaptureSession
from .hid_input import discover

CONTROL_LOCK = Path('/home/minghuaz/pan1/piper_dualsense_logs/.control.lock')


def acquire_lock():
    CONTROL_LOCK.parent.mkdir(parents=True, exist_ok=True)
    handle = CONTROL_LOCK.open('a')
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise RuntimeError('DualSense/Joy-Con/准备程序已持有 PiPER 控制锁') from None
    return handle


def validate_inherited_lock(fd):
    if fd is None:
        raise ValueError('缺少 supervisor 传入的控制锁')
    expected, actual = CONTROL_LOCK.stat(), os.fstat(fd)
    if (expected.st_dev, expected.st_ino) != (actual.st_dev, actual.st_ino):
        raise ValueError('继承的控制锁路径不匹配')
    # The inherited open file description already owns this flock.
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


class JoyConCapture(CaptureSession):
    episode_command = 'joycon episode'

    def default_session_id(self, directory):
        # The supervisor holds the shared control lock until recording ends.
        minute = time.strftime('%Y%m%d%H%M')
        name = minute
        suffix = 0
        while os.path.lexists(directory / name):
            suffix += 1
            name = f'{minute}{suffix:02d}'
        return name

    def __init__(self, args):
        super().__init__(args)
        if args.record_format == 'compact' and args.dataset_format == 'v3.0':
            if (args.fps != 15 or (args.global_width, args.global_height) != (640, 480)
                    or args.global_fps < 30 or args.wrist_profile != '640x480x30'):
                raise ValueError('pi05 采集要求双路 640×480 RGB，腕部 30 Hz，全景至少 30 Hz，输出 15 Hz')
            from piper_capture.common import canonical_task
            args.task = canonical_task(args.task)
            self.meta['task'] = args.task
        self.meta.update(teleoperator='piper_joycon', input_source='right Joy-Con raw HID + IMU',
                         action='absolute 6 joint radians + gripper width metres',
                         tcp_offset_m=args.tcp_offset,
                         orientation_gain=getattr(args, 'orientation_gain', 1.),
                         orientation_deadzone_policy='threshold_only; no_angle_subtraction',
                         joint_margin_deg=getattr(args, 'joint_margin_deg', 1.),
                         translation_frame=getattr(args, 'translation_frame', 'hand'),
                         hand_reference=getattr(args, 'hand_reference', 'arm'),
                         translation_attitude=getattr(args, 'translation_attitude', 'free'),
                         translation_mapping='clutch_local_hand_to_robot_travel_basis',
                         orientation_mapping='intent_gated_clutch_local_hand_to_tool_forward_left_up',
                         attitude_quiet_s=.35,
                         input_timeout_s=getattr(args, 'input_timeout', 30.), input_hold_s=.15,
                         input_gap_policy='hold_then_neutral_rearm; no_cached_stick_replay',
                         ik_policy='position_only_without_secondary_posture_for_free_translation; full_pose_for_active_rotation',
                         interaction='ZR_stick_XY_and_intent_gated_IMU_simultaneous; X_B_base_X_forward_backward_no_ZR; HOME_stop; A_toggle_open_close; SL_SR_joint6')

    def set_preview_phase(self, phase):
        super().set_preview_phase(phase.replace('Options then L1', '+ unlock; hold ZR for stick/rotation'))


def stop_child(process, timeout=4):
    if process is None or process.poll() is not None:
        return
    process.send_signal(signal.SIGINT)
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=2)


def run(args, argv):
    from piper_dualsense.cli import ensure_host_access
    ensure_host_access()
    if args.command == 'run':
        devices = [d for d in discover() if args.device is None or d['path'] == args.device]
        if len(devices) != 1 or not devices[0]['readable'] or devices[0]['driver'] != 'nintendo':
            raise RuntimeError('未找到唯一可读、使用内核 Nintendo 驱动的右 Joy-Con；不会启动采集/运动')
    lock = acquire_lock()
    session = uuid.uuid4().hex
    prefix = [sys.executable, '-m', 'piper_joycon']
    control = watchdog = capture = None
    stopping = False
    result, error = 4, None
    old_signals = {}

    def interrupt(signum, frame):
        nonlocal stopping
        stopping = True
        if control is None or control.poll() is not None:
            raise KeyboardInterrupt

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        old_signals[sig] = signal.signal(sig, interrupt)
    try:
        extra = []
        recording = getattr(args, 'record', False)
        if args.command == 'init' or recording or getattr(args, 'switch_mode', False):
            from .takeover import switch_mode
            switch_mode(True, show_status=False)
        if recording:
            capture = JoyConCapture(args)
            capture.control_lock_fd = lock.fileno()
            capture.start()
            extra += ['--capture-episode', str(capture.root), '--log-dir', str(capture.root/'joycon_logs')]
        parent = ['--supervisor-pid', str(os.getpid())]
        watchdog = subprocess.Popen(prefix+['watchdog', '--session', session]+parent, start_new_session=True)
        control = subprocess.Popen(prefix+list(argv)+['--session', session, '--control-lock-fd', str(lock.fileno())]+parent+extra,
                                   start_new_session=True, pass_fds=(lock.fileno(),))
        episode_finished = False
        while control.poll() is None:
            if watchdog.poll() is not None:
                raise RuntimeError('独立看门狗退出')
            if capture is not None and (message := capture.failure()):
                if args.record_format == 'compact' and capture.recorder.poll() == 0:
                    final = json.loads((capture.root / 'compact_status.json').read_text())
                    if final['status'] == 'complete' and final.get('outcome') in ('stop', 'discard'):
                        episode_finished = True
                        break
                raise RuntimeError('录制/预览进程异常：'+message)
            if stopping:
                break
            time.sleep(.05)
        result = 0 if episode_finished else (130 if stopping else control.returncode)
    except KeyboardInterrupt:
        result = 130
    except Exception as e:
        error = str(e)
        print('ERROR: '+error, file=sys.stderr, flush=True)
        result = 4
    finally:
        stop_child(control)
        # Keep the watchdog alive long enough for lease expiry after a hard kill.
        time.sleep(.4)
        stop_child(watchdog, timeout=2)
        try:
            if capture is not None:
                if error and capture.created:
                    capture.write_meta(orchestration_error=error)
                if capture.stop(control_return_code=result):
                    capture.convert()
                else:
                    result = 4
        except Exception as e:
            print('ERROR: 录制收尾/导出失败：'+str(e), file=sys.stderr, flush=True)
            result = 4
        finally:
            lock.close()
            for sig, old in old_signals.items():
                signal.signal(sig, old)
    return result
