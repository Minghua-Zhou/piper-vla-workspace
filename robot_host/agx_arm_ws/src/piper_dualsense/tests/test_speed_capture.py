from dataclasses import replace
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from piper_dualsense.cli import arguments
from piper_dualsense.core import Config, scaled_config
from piper_dualsense.capture_session import (
    CaptureSession, REQUIRED_SUBSCRIPTIONS, STREAMS, capture_environment,
    conversion_commands, convert_session, validate_options)


@pytest.mark.parametrize('factor', [.25, 1, 2, 3, 5, 10])
def test_speed_scale_changes_only_motion_rates(factor):
    base = Config()
    result = scaled_config(base, factor)
    assert result.joint_speed_deg_s == 3 * factor
    assert result.joint_accel_deg_s2 == 15 * factor
    assert result.gripper_speed_m_s == pytest.approx(.005 * factor)
    assert result.gripper_accel_m_s2 == pytest.approx(.025 * factor)
    assert result.force_n == base.force_n
    assert result.lead_deg == base.lead_deg
    assert result.feedback_tolerance_deg == base.feedback_tolerance_deg
    assert result.joint_guard_deg == base.joint_guard_deg


@pytest.mark.parametrize('factor', [0, .249, 10.001, -1, float('nan'), float('inf'), True])
def test_illegal_multipliers_rejected(factor):
    with pytest.raises(ValueError):
        scaled_config(Config(), factor)


def test_absolute_speed_ceiling_survives_custom_config():
    with pytest.raises(ValueError, match='joint_speed'):
        scaled_config(replace(Config(), joint_speed_deg_s=30), 2)


def options(tmp_path, *extra):
    _, args = arguments(['run', '--execute', '--record', '--task', 'Pick the block.',
                         '--save-dir', str(tmp_path), '--episode-id', 'demo', '--no-camera-preview', '--format', 'mcap', *extra])
    return args


@pytest.fixture(autouse=True)
def simulated_home_only(monkeypatch):
    # Lifecycle tests mock motion; actual homing transport is tested separately
    # on the in-memory ROS bus. Never contact DDS/CAN from these tests.
    def home(**kwargs):
        kwargs['report'](status='reached', synthetic=True, target_rad=[0.] * 6)
    monkeypatch.setattr('piper_dualsense.capture_session.home_before_recording', home)


def snapshot():
    return {t: {'publishers': [{'node': 'existing'}]} for t in STREAMS}


@pytest.mark.parametrize('argv', [
    ['run', '--record', '--task', 'test'],
    ['run', '--execute', '--record'],
    ['run', '--execute', '--record-format', 'aligned'],
    ['run', '--execute', '--record', '--task', 'test', '--image-mode', 'video'],
    ['run', '--execute', '--record', '--task', 'test', '--episode-id', '../bad'],
])
def test_invalid_record_choices_reject_before_side_effects(argv):
    _, args = arguments(argv)
    with pytest.raises(ValueError):
        validate_options(args)


def test_no_record_is_default_and_has_no_filesystem_side_effect(tmp_path):
    _, args = arguments(['run', '--execute', '--speed-scale', '2'])
    validate_options(args)
    assert not args.record and args.speed_scale == 2
    assert list(tmp_path.iterdir()) == []


def test_capture_refuses_overwrite_even_during_cleanup(tmp_path):
    args = options(tmp_path)
    original = tmp_path / 'demo'
    original.mkdir()
    (original / 'session.json').write_text('{"original":true}')
    session = CaptureSession(args)
    with pytest.raises(FileExistsError):
        session.start()
    assert session.stop() is False
    assert (original / 'session.json').read_text() == '{"original":true}'


@pytest.mark.parametrize('kind', ['mcap', 'aligned', 'lerobot-v3', 'openpi-v21'])
def test_export_plans_use_existing_capture_and_separate_output_dirs(tmp_path, kind):
    root = tmp_path / 'space in path'
    cmds = conversion_commands(root, kind)
    assert len(cmds) == {'mcap': 0, 'aligned': 1, 'lerobot-v3': 3, 'openpi-v21': 3}[kind]
    for cmd in cmds:
        assert cmd[1:3] == ['-m', 'piper_capture.cli']
    if cmds:
        assert cmds[0][3:5] == ['export', str(root / 'raw')]
        assert '--max-action-age-ms' in cmds[0] and cmds[0][-1] == '250'
    if kind == 'lerobot-v3':
        assert cmds[1][-1] == 'video'
    if kind == 'openpi-v21':
        assert cmds[1][-1] == 'image'
        assert 'openpi-v2.1' in cmds[1]


def test_video_image_modes_are_separate_from_dataset_versions(tmp_path):
    cmds = conversion_commands(tmp_path / 'demo', 'lerobot-v3', 'image')
    assert cmds[1][-2:] == ['--image-mode', 'image']
    assert cmds[2][3] == 'check'


class FakeProcess:
    pid = 12345
    def __init__(self):
        self.code = None
    def poll(self):
        return self.code
    @property
    def returncode(self):
        return self.code
    def wait(self, **kw):
        self.code = 0
        return 0


def attach_fake_recorder(monkeypatch, session, subscriptions=REQUIRED_SUBSCRIPTIONS):
    spawned = []
    def spawn(command, path):
        spawned.append(command)
        path.touch()
        if 'record' in command:
            session.raw.mkdir()
            (session.raw / 'episode.json').write_text('{"status":"recording"}')
            text = 'Recording...\n' + '\n'.join("Subscribed to topic '" + t + "'" for t in subscriptions)
            (session.raw / 'recorder.log').write_text(text)
        return FakeProcess()
    monkeypatch.setattr(session, 'spawn', spawn)
    return spawned


def test_recording_reuses_existing_cameras_and_waits_for_command_subscription(tmp_path, monkeypatch):
    session = CaptureSession(options(tmp_path))
    monkeypatch.setattr('piper_dualsense.capture_session.camera_snapshot', snapshot)
    spawned = attach_fake_recorder(monkeypatch, session)
    session.start()
    assert session.meta['status'] == 'recording'
    assert session.camera_processes == []
    assert len(spawned) == 1
    assert spawned[0][1:4] == ['-m', 'piper_capture.cli', 'record']
    assert session.failure() is None
    session.recorder.code = 2
    assert 'piper_capture' in session.failure()


def test_recording_will_not_claim_ready_with_no_action_topic(tmp_path, monkeypatch):
    session = CaptureSession(options(tmp_path))
    monkeypatch.setattr('piper_dualsense.capture_session.camera_snapshot', snapshot)
    attach_fake_recorder(monkeypatch, session, subscriptions=STREAMS)
    ticks = iter(range(0, 1000, 10))
    monkeypatch.setattr('piper_dualsense.capture_session.time.monotonic', lambda: next(ticks))
    monkeypatch.setattr('piper_dualsense.capture_session.time.sleep', lambda s: None)
    with pytest.raises(RuntimeError, match='订阅就绪超时'):
        session.start()
    assert session.meta['status'] != 'recording'


def test_optional_camera_start_and_only_owned_camera_cleanup(tmp_path, monkeypatch):
    session = CaptureSession(options(tmp_path, '--start-cameras'))
    snapshots = iter([{}, snapshot()])
    monkeypatch.setattr('piper_dualsense.capture_session.camera_snapshot', lambda: next(snapshots))
    spawned = attach_fake_recorder(monkeypatch, session)
    session.start()
    assert len(spawned) == 3
    assert session.meta['cameras_started'] == ['wrist', 'global']
    stopped = []
    def stop(proc, **kwargs):
        stopped.append(proc)
        if proc is session.recorder:
            (session.raw / 'episode.json').write_text('{"status":"complete"}')
        return 0
    monkeypatch.setattr('piper_dualsense.capture_session.stop_process', stop)
    assert session.stop(4)
    assert len(stopped) == 3
    assert stopped[0] is session.recorder
    assert session.meta['control_return_code'] == 4


def test_conversion_failure_retains_raw_and_detailed_state(tmp_path, monkeypatch):
    root = tmp_path / 'failed_export'
    (root / 'raw').mkdir(parents=True)
    raw = root / 'raw/keep.mcap'
    raw.write_bytes(b'SYNTHETIC_TEST_PLACEHOLDER')
    (root / 'session.json').write_text('{"synthetic":true}')
    monkeypatch.setattr('piper_dualsense.capture_session.subprocess.run',
                        lambda *a, **kw: SimpleNamespace(returncode=2))
    with pytest.raises(RuntimeError, match='原始数据已保留'):
        convert_session(root, 'aligned')
    assert raw.read_bytes() == b'SYNTHETIC_TEST_PLACEHOLDER'
    assert json.loads((root / 'session.json').read_text())['status'] == 'export_failed'


def test_launcher_without_record_does_not_start_recorder(monkeypatch):
    from piper_dualsense import launcher
    monkeypatch.setattr(launcher.sys, 'argv', ['launcher', 'run', '--execute', '--speed-scale', '2'])
    monkeypatch.setattr(launcher, 'ensure_host_access', lambda: None)
    monkeypatch.setattr(launcher.time, 'sleep', lambda s: None)
    monkeypatch.setattr(launcher.signal, 'signal', lambda *a: None)
    commands = []
    class Proc(FakeProcess):
        def __init__(self, command, **kw):
            super().__init__()
            commands.append(command)
            self.code = 0 if 'run' in command else None
        def send_signal(self, sig):
            self.code = 0
    monkeypatch.setattr(launcher.subprocess, 'Popen', Proc)
    def fail(*a, **kw):
        raise AssertionError('recording must not start')
    monkeypatch.setattr(launcher, 'CaptureSession', fail)
    assert launcher.main() == 0
    assert len(commands) == 2 and 'watchdog' in commands[0] and 'run' in commands[1]


@pytest.mark.parametrize('record_failure', [False, True])
def test_integrated_launcher_records_before_control_and_finalizes_after_stop(tmp_path, monkeypatch, record_failure):
    from piper_dualsense import launcher
    monkeypatch.setattr(launcher.sys, 'argv', ['launcher', 'run', '--execute', '--record',
        '--task', 'test task', '--save-dir', str(tmp_path), '--record-format', 'lerobot-v3'])
    monkeypatch.setattr(launcher, 'ensure_host_access', lambda: None)
    monkeypatch.setattr(launcher.time, 'sleep', lambda s: None)
    monkeypatch.setattr(launcher.signal, 'signal', lambda *a: None)
    events = []
    commands = []
    class Proc(FakeProcess):
        def __init__(self, command, **kw):
            super().__init__()
            self.kind = 'watchdog' if 'watchdog' in command else 'control'
            commands.append(command)
            events.append('start_' + self.kind)
            self.code = None if self.kind == 'watchdog' or record_failure else 0
        def send_signal(self, sig):
            events.append('stop_' + self.kind)
            self.code = 0
    class Recording:
        created = True
        root = tmp_path / 'session'
        def __init__(self, args):
            pass
        def start(self):
            events.append('recording_ready')
        def failure(self):
            return 'synthetic recorder failure' if record_failure else None
        def stop(self, control_return_code=None):
            events.append('recording_flush')
            return True
        def write_meta(self, **fields):
            events.append('recording_error_metadata')
        def convert(self):
            events.append('offline_convert')
    monkeypatch.setattr(launcher.subprocess, 'Popen', Proc)
    monkeypatch.setattr(launcher, 'CaptureSession', Recording)
    assert launcher.main() == (4 if record_failure else 0)
    assert events.index('recording_ready') < events.index('start_control')
    assert events.index('stop_watchdog') < events.index('recording_flush') < events.index('offline_convert')
    assert '--capture-episode' in commands[1] and '--log-dir' in commands[1]
    if record_failure:
        assert 'stop_control' in events and 'recording_error_metadata' in events
