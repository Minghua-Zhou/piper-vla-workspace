"""Keep watchdog and teleop as separate processes, with bounded cleanup."""
import signal
import subprocess
import sys
import time
import uuid
import json

from .cli import arguments, ensure_host_access, DEFAULT_LOGS
from .core import Config, scaled_config
from .capture_session import CaptureSession, validate_options


def main():
    parser, args = arguments(sys.argv[1:])
    if args.command != 'run' or not args.execute:
        parser.error('launcher 仅用于 run --execute')
    try:
        base = Config(**json.loads(args.config.read_text())) if args.config else Config()
        scaled_config(base, args.speed_scale)
        validate_options(args)
    except (ValueError, TypeError, OSError) as e:
        parser.error(str(e))
    ensure_host_access()
    session = uuid.uuid4().hex
    prefix = [sys.executable, '-m', 'piper_dualsense']
    watchdog = None
    control = None
    capture = None
    stopping = False
    result = 4
    capture_error = None

    def interrupt(signum, frame):
        nonlocal stopping
        stopping = True
        if control is not None and control.poll() is None:
            control.send_signal(signal.SIGINT)
        elif control is None:
            raise KeyboardInterrupt

    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    try:
        extra = []
        if args.record:
            capture = CaptureSession(args)
            capture.start()
            extra += ['--capture-episode', str(capture.root)]
            if args.log_dir == DEFAULT_LOGS:
                extra += ['--log-dir', str(capture.root / 'teleop_logs')]
        watchdog = subprocess.Popen(prefix + ['watchdog', '--session', session], start_new_session=True)
        control = subprocess.Popen(prefix + sys.argv[1:] + ['--session', session] + extra, start_new_session=True)
        while control.poll() is None:
            if watchdog.poll() is not None:
                print('ERROR: 独立看门狗退出，停止遥操作。', file=sys.stderr, flush=True)
                control.send_signal(signal.SIGINT)
                stopping = True
            if capture is not None and (capture_error := capture.failure()):
                print('ERROR: ' + capture_error + '，停止遥操作并保存已有录制。', file=sys.stderr, flush=True)
                control.send_signal(signal.SIGINT)
                stopping = True
            if stopping:
                try:
                    result = control.wait(timeout=4) or 130
                    break
                except subprocess.TimeoutExpired:
                    # Watchdog is still alive and will expire the engaged lease.
                    control.kill()
                    control.wait(timeout=2)
                    result = 4
                    break
            time.sleep(0.05)
        else:
            result = control.returncode
    except KeyboardInterrupt:
        result = 130
    except Exception as e:
        capture_error = str(e)
        print('ERROR: ' + capture_error, file=sys.stderr, flush=True)
        result = 4
    finally:
        if control is not None and control.poll() is None:
            control.send_signal(signal.SIGINT)
            try:
                control.wait(timeout=4)
            except subprocess.TimeoutExpired:
                control.kill()
                control.wait(timeout=2)
        # Allow the watchdog to observe an expired lease if the main died hard.
        time.sleep(0.4)
        if watchdog is not None and watchdog.poll() is None:
            watchdog.send_signal(signal.SIGINT)
            try:
                watchdog.wait(timeout=2)
            except subprocess.TimeoutExpired:
                watchdog.kill()
                watchdog.wait(timeout=2)
        if capture is not None:
            if capture_error:
                result = 4
            complete = capture.stop(control_return_code=result)
            if capture_error and capture.created:
                capture.write_meta(orchestration_error=capture_error)
            if complete:
                # Conversion takes place only after arm control has stopped.
                try:
                    capture.convert()
                except Exception as e:
                    print('ERROR: ' + str(e), file=sys.stderr, flush=True)
                    result = 4
            else:
                result = 4
    return result


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except RuntimeError as e:
        print('ERROR: ' + str(e), file=sys.stderr)
        raise SystemExit(4)
