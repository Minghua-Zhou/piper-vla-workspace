"""Recording lifecycle/GUI tests: no DDS, CAN, camera devices or real motion."""
import json
import math
import time
from types import SimpleNamespace

import numpy as np
import pytest

from piper_dualsense.cli import arguments
from piper_dualsense.capture_session import CaptureSession, REQUIRED_SUBSCRIPTIONS, STREAMS, validate_options
from piper_dualsense.core import NAMES
from piper_dualsense.homing import ZeroPoseCheck


def zero(**changes):
    return {**dict.fromkeys(NAMES, 0.0), 'gripper': .031, **changes}


def test_zero_pose_requires_all_six_measured_axes_settled_and_new_feedback():
    check = ZeroPoseCheck()
    assert not check.update(zero(joint5=.01), 1, 0, True)
    assert not check.update(zero(), 2, .1, False)
    assert not check.update(zero(), 3, .2, True)
    assert not check.update(zero(), 3, 2., True)  # Repeated header is not evidence.
    assert check.update(zero(), 4, 2.1, True)
    assert not ZeroPoseCheck().update(zero(joint6=float('nan')), 1, 0, True)


@pytest.mark.parametrize('timeout', ['nan', 'inf', '0', '301'])
def test_bad_home_timeout_rejects_without_side_effects(timeout):
    _, args = arguments(['run', '--execute', '--record', '--task', 'test', '--home-timeout', timeout])
    with pytest.raises(ValueError, match='home-timeout'):
        validate_options(args)


class Process:
    pid = 1234
    def __init__(self):
        self.code = None
    def poll(self):
        return self.code


def make_session(tmp_path, *extra):
    _, args = arguments(['run', '--execute', '--record', '--task', 'Move the carrot.',
                         '--episode-id', 'trial', '--save-dir', str(tmp_path), '--format', 'mcap', *extra])
    return CaptureSession(args)


def fresh_preview():
    now = time.monotonic()
    return {'status': 'ready', 'updated_monotonic': now, 'streams': {
        k: {'received_monotonic': now, 'frames': 3} for k in ('wrist_rgb', 'global_rgb')}}


def wire_session(monkeypatch, session, events):
    monkeypatch.setattr('piper_capture.camera_preview.require_display', lambda: None)
    monkeypatch.setattr('piper_dualsense.capture_session.camera_snapshot',
                        lambda: {t: {'publishers': [{}]} for t in STREAMS})
    monkeypatch.setattr(session, 'preview_status', fresh_preview)

    def spawn(command, logfile):
        if 'piper_capture.camera_preview' in command:
            events.append('two_windows_ready')
        elif 'record' in command:
            events.append('recorder_start')
            session.raw.mkdir()
            (session.raw / 'episode.json').write_text('{"status":"recording"}')
            (session.raw / 'recorder.log').write_text('Recording...\n' + '\n'.join(
                "Subscribed to topic '" + topic + "'" for topic in REQUIRED_SUBSCRIPTIONS))
        return Process()
    monkeypatch.setattr(session, 'spawn', spawn)


def test_every_session_goes_preview_home_then_record_before_teleop(tmp_path, monkeypatch):
    events = []
    session = make_session(tmp_path, '--home')
    wire_session(monkeypatch, session, events)
    def home(**kw):
        assert not session.raw.exists()
        kw['alive_check']()
        events.append('home_verified')
        kw['report'](status='reached', target_rad=[0.] * 6, gripper='unchanged', synthetic=True)
    monkeypatch.setattr('piper_dualsense.capture_session.home_before_recording', home)
    session.start()
    assert events == ['two_windows_ready', 'home_verified', 'recorder_start']
    assert session.meta['status'] == 'recording'
    assert session.meta['homing']['status'] == 'reached'
    assert json.loads((session.root / 'homing.json').read_text())['gripper'] == 'unchanged'
    assert 'RECORDING' in (session.root / 'camera_preview_phase.json').read_text()


def test_home_failure_never_creates_bag_and_cleanup_closes_preview(tmp_path, monkeypatch):
    events = []
    session = make_session(tmp_path, '--home')
    wire_session(monkeypatch, session, events)
    def fail(**kw):
        kw['report'](status='failed', error='SYNTHETIC timeout')
        raise RuntimeError('not at zero')
    monkeypatch.setattr('piper_dualsense.capture_session.home_before_recording', fail)
    with pytest.raises(RuntimeError, match='not at zero'):
        session.start()
    assert not session.raw.exists() and 'recorder_start' not in events
    stopped = []
    monkeypatch.setattr('piper_dualsense.capture_session.stop_process',
                        lambda proc, **kw: stopped.append(proc))
    assert not session.stop(4)
    assert session.preview in stopped
    assert session.meta['status'] == 'home_failed'


def test_default_recording_does_not_request_any_home_motion(tmp_path, monkeypatch):
    events = []
    session = make_session(tmp_path)
    wire_session(monkeypatch, session, events)
    def forbidden(**kw):
        raise AssertionError('Default recording must not home')
    monkeypatch.setattr('piper_dualsense.capture_session.home_before_recording', forbidden)
    session.start()
    assert events == ['two_windows_ready', 'recorder_start']
    assert session.meta['home_before_recording'] is False
    assert session.meta['homing']['status'] == 'skipped'


def test_no_desktop_rejects_before_home_or_recording(tmp_path, monkeypatch):
    monkeypatch.delenv('DISPLAY', raising=False)
    monkeypatch.delenv('WAYLAND_DISPLAY', raising=False)
    session = make_session(tmp_path)
    with pytest.raises(RuntimeError, match='图形桌面'):
        session.start()
    assert session.recorder is None and not session.raw.exists()


def test_closed_preview_or_stale_rgb_is_not_silently_ignored(tmp_path, monkeypatch):
    session = make_session(tmp_path)
    session.preview = Process()
    monkeypatch.setattr(session, 'preview_status', fresh_preview)
    assert session.failure() is None
    session.preview.code = 0
    assert '窗口已关闭' in session.failure()
    session.preview.code = None
    stale = fresh_preview()
    stale['streams']['wrist_rgb']['received_monotonic'] -= 3
    monkeypatch.setattr(session, 'preview_status', lambda: stale)
    assert '2 秒' in session.failure()


@pytest.fixture(scope='module')
def qt_app():
    import os
    os.environ['QT_QPA_PLATFORM'] = 'offscreen'
    from PyQt5.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    yield app


def test_two_rgb_windows_decode_distinct_roles_and_resize_without_cropping(qt_app):
    from cv_bridge import CvBridge
    from piper_capture.camera_preview import window_type, CAMERAS
    Window = window_type()
    windows = [Window(title) for _, title in CAMERAS]
    bridge = CvBridge()
    try:
        for i, window in enumerate(windows):
            a = np.full((48, 64, 3), [200, 10, 40] if i == 0 else [10, 160, 90], dtype=np.uint8)
            message = bridge.cv2_to_imgmsg(a, encoding='rgb8')
            message.header.stamp.sec = 10 + i
            window.show()
            qt_app.processEvents()
            window.show_message(message)
            assert window.rendered_stamp == (10 + i) * 10**9
            assert (window.pixmap.width(), window.pixmap.height()) == (64, 48)
            color = window.pixmap.toImage().pixelColor(0, 0)
            assert (color.red(), color.green(), color.blue()) == tuple(a[0, 0])
            window.resize(420, 400)
            qt_app.processEvents()
            displayed = window.picture.pixmap()
            assert abs(displayed.width() / displayed.height() - 64 / 48) < .02
        assert windows[0].windowTitle() != windows[1].windowTitle()
        assert len(windows) == 2
    finally:
        for window in windows:
            window.close()


def test_preview_event_loop_subscribes_both_topics_reports_ready_and_closes(qt_app, tmp_path, monkeypatch):
    import rclpy
    from cv_bridge import CvBridge
    from piper_capture import camera_preview as preview
    from PyQt5.QtCore import QTimer
    bridge = CvBridge()
    messages = [bridge.cv2_to_imgmsg(np.full((48, 64, 3), fill, np.uint8), encoding='rgb8')
                for fill in (30, 170)]
    for i, msg in enumerate(messages):
        msg.header.stamp.sec = i + 1
    class Bus:
        def __init__(self):
            self.subscriptions = {}
            self.qos = []
            self.steps = 0
        def create_subscription(self, kind, topic, callback, qos):
            self.subscriptions[topic] = callback
            self.qos.append(qos)
        def destroy_node(self):
            pass
        def pump(self):
            for (topic, callback), msg in zip(self.subscriptions.items(), messages):
                callback(msg)
            self.steps += 1
            if self.steps > 16:
                QTimer.singleShot(0, qt_app.quit)
    bus = Bus()
    reports = []
    original_write = preview.write_json
    def report(path, value):
        reports.append(value)
        original_write(path, value)
    monkeypatch.setattr(preview, 'require_display', lambda: None)
    monkeypatch.setattr(preview, 'write_json', report)
    monkeypatch.setattr(preview.signal, 'signal', lambda *args: None)
    monkeypatch.setattr(rclpy, 'init', lambda **kw: None)
    monkeypatch.setattr(rclpy, 'create_node', lambda name: bus)
    monkeypatch.setattr(rclpy, 'spin_once', lambda node, **kw: node.pump())
    monkeypatch.setattr(rclpy, 'ok', lambda: True)
    monkeypatch.setattr(rclpy, 'try_shutdown', lambda: None)
    phase = tmp_path / 'phase.json'
    phase.write_text('{"phase":"RECORDING - OFFLINE TEST"}')
    status = tmp_path / 'status.json'
    assert preview.main(['--status-file', str(status), '--phase-file', str(phase)]) == 0
    assert set(bus.subscriptions) == {preview.STREAMS['wrist_rgb'], preview.STREAMS['global_rgb']}
    assert any(r['status'] == 'ready' and len(r['streams']) == 2 for r in reports)
    assert reports[-1]['status'] == 'closed'
    assert all(q.depth == 1 for q in bus.qos)
