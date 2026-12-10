import fcntl
import os
import subprocess
import sys
import pytest

from piper_dualsense.capture_session import conversion_commands, validate_options
from piper_joycon.cli import arguments
from piper_joycon.supervisor import JoyConCapture, acquire_lock, validate_inherited_lock
import piper_joycon.supervisor as supervisor


def test_shared_lock_excludes_dualsense_and_is_inheritable(tmp_path, monkeypatch):
    path = tmp_path/'shared.lock'
    monkeypatch.setattr(supervisor, 'CONTROL_LOCK', path)
    lock = acquire_lock()
    try:
        with pytest.raises(RuntimeError, match='控制锁'):
            acquire_lock()
        validate_inherited_lock(lock.fileno())
        code = 'import fcntl,sys; fcntl.flock(int(sys.argv[1]),fcntl.LOCK_EX|fcntl.LOCK_NB)'
        result = subprocess.run([sys.executable, '-c', code, str(lock.fileno())], pass_fds=(lock.fileno(),))
        assert result.returncode == 0
    finally:
        lock.close()
    with acquire_lock():
        pass


@pytest.mark.parametrize('format_name', ['mcap', 'aligned', 'lerobot-v3', 'openpi-v21'])
def test_capture_reuses_existing_pipeline_with_task_and_destination(tmp_path, format_name):
    _, args = arguments(['run', '--execute', '--record', '--task', 'Pick up the cube',
                         '--save-dir', str(tmp_path), '--episode-id', 'joy_demo', '--format', format_name])
    validate_options(args)
    capture = JoyConCapture(args)
    assert capture.root == tmp_path/'joy_demo'
    assert capture.meta['teleoperator'] == 'piper_joycon'
    assert capture.meta['task'] == 'Pick up the cube'
    assert capture.meta['home_before_recording'] is False
    commands = conversion_commands(capture.root, format_name)
    assert not commands if format_name == 'mcap' else commands[0][3] == 'export'
    if format_name == 'openpi-v21':
        assert 'openpi-v2.1' in commands[1]
        assert 'image' in commands[1]


def test_preview_and_taskless_sessions_cannot_be_recorded():
    for argv in (['run', '--record', '--task', 'pick cube'], ['run', '--execute', '--record']):
        _, args = arguments(argv)
        with pytest.raises(ValueError):
            validate_options(args)


def test_invalid_save_name_cannot_escape_session_directory():
    _, args = arguments(['run', '--execute', '--record', '--task', 'pick cube', '--episode', '../override'])
    with pytest.raises(ValueError):
        validate_options(args)


@pytest.mark.parametrize("home_args", [[], ["--home"]])
def test_compact_is_default_and_preserves_joycon_control_configuration(tmp_path, home_args):
    _, args = arguments(['run', '--execute', '--record', '--task', 'Pick up the cube',
                         '--save-dir', str(tmp_path), '--dataset', str(tmp_path / 'dataset'), *home_args])
    validate_options(args)
    capture = JoyConCapture(args)
    assert args.record_format == "compact" and args.dataset_format == "v3.0"
    assert args.fps == 15 and args.tcp_offset == [0., 0., .1425]
    assert capture.meta['teleoperator'] == 'piper_joycon'
    assert capture.meta['home_before_recording'] == bool(home_args)
    assert not capture.raw.exists() and not (tmp_path / 'dataset').exists()
