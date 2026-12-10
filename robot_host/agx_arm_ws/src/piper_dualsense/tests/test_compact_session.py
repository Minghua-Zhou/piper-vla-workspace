"""Mocked launcher lifecycle only: never enables the arm or creates a ROS node."""
import json

import pytest

from piper_dualsense.cli import arguments
from piper_dualsense.capture_session import CaptureSession, STREAMS, validate_options


def test_default_compact_uses_same_launcher_without_a_raw_bag(tmp_path, monkeypatch):
    _, args = arguments(['run', '-x', '--record', '--task', 'Put the carrot in the bowl.',
        '--no-preview', '--save-dir', str(tmp_path), '--episode-id', 'trial', '--dataset', str(tmp_path / 'dataset')])
    assert args.record_format == 'compact' and not args.home
    session = CaptureSession(args)
    commands = []
    monkeypatch.setattr('piper_dualsense.capture_session.camera_snapshot',
        lambda: {topic: {'publishers': [{'node': 'existing'}]} for topic in STREAMS})

    class Process:
        def poll(self):
            return None

    def spawn(command, logfile):
        commands.append(command)
        (session.root / 'compact_status.json').write_text(json.dumps({'ready': True, 'status': 'waiting'}))
        return Process()

    monkeypatch.setattr(session, 'spawn', spawn)
    session.start()
    assert len(commands) == 1 and 'compact-record' in commands[0]
    assert '--data-root' not in commands[0]
    assert not session.raw.exists()
    assert commands[0][commands[0].index('--format') + 1] == 'openpi-v2.1'
    assert session.meta['homing']['status'] == 'skipped'
    (session.root / 'compact_status.json').write_text('{"ready":true,"status":"complete"}')
    monkeypatch.setattr('piper_dualsense.capture_session.stop_process', lambda *a, **kw: 0)
    assert session.stop(0)
    assert session.convert() == tmp_path / 'dataset'
    assert session.meta['raw_status'] == 'not_applicable_no_bag'


def test_invalid_storage_options_reject_before_optional_home_or_files(tmp_path):
    _, args = arguments(['run', '-x', '--record', '--home', '--task', 'Pick.',
        '--save-dir', str(tmp_path), '--max-dt-ms', 'nan'])
    with pytest.raises(ValueError, match='max-dt-ms'):
        validate_options(args)
    assert not list(tmp_path.iterdir())
