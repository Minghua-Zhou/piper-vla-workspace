"""Real Jazzy message types on an in-memory transport, never DDS or real CAN."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import time

import pytest
rclpy = pytest.importorskip('rclpy')

from piper_joycon.core import Config
from piper_joycon.hid_input import Frame
from piper_joycon.cli import Log
from piper_joycon.watchdog import ACK, NAME
from piper_joycon.ros_node import run

# Reuse the existing real-message test bus without touching its source.
path = Path(__file__).resolve().parents[2]/'piper_dualsense/tests/test_ros_in_memory.py'
spec = importlib.util.spec_from_file_location('joycon_memory_support', path)
support = importlib.util.module_from_spec(spec)
spec.loader.exec_module(support)
support.ACK = ACK


class Bus(support.MemoryBus):
    def get_node_names_and_namespaces(self):
        return [('agx_arm_ctrl_single_node', '/'), (self.name, '/'), (NAME, '/')]

    def get_publishers_info_by_topic(self, topic):
        if topic == ACK:
            return [self.endpoint(NAME, 'std_msgs/msg/String')]
        return super().get_publishers_info_by_topic(topic)


@pytest.fixture
def ros(monkeypatch):
    nodes = []
    def create(name):
        bus = Bus(name)
        nodes.append(bus)
        return bus
    monkeypatch.setattr(rclpy, 'init', lambda **kw: None)
    monkeypatch.setattr(rclpy, 'create_node', create)
    monkeypatch.setattr(rclpy, 'spin_once', lambda node, **kw: node.pump())
    monkeypatch.setattr(rclpy, 'ok', lambda: True)
    monkeypatch.setattr(rclpy, 'try_shutdown', lambda: None)
    return nodes


@pytest.mark.parametrize('execute', [False, True])
def test_preview_or_complete_real_message_commands_and_exit_stop(ros, monkeypatch, tmp_path, execute):
    script = [((), (0., 0.)), ((), (0., 0.)), (('plus',), (0., 0.)),
              ((), (0., 0.)), (('zr',), (0., 0.))]
    script += [(('zr',), (0., .8))]*10
    script += [(('zr', 'a'), (0., 0.)), ((), (0., 0.)), (('b',), (0., 0.))]
    states = iter(script)
    devices = []
    class Input:
        def __init__(self, device):
            self.info = dict(path='SYNTHETIC_HID_NOT_HARDWARE')
            self.seq = 0
            self.closed = False
            devices.append(self)
        def wait_calibrated(self):
            pass
        def poll(self):
            buttons, stick = next(states)
            self.seq += 1
            return Frame(time.monotonic(), self.seq, stick=stick, buttons=frozenset(buttons))
        def close(self):
            self.closed = True
    monkeypatch.setattr('piper_joycon.ros_node.JoyConInput', Input)
    args = SimpleNamespace(execute=execute, session='test-session' if execute else None,
                           device=None, seconds=0, tcp_offset=[0, 0, .1425])
    log = Log(tmp_path, 'in_memory')
    try:
        assert run(args, Config(), log) == 4  # deliberate B stop
    finally:
        log.close()
    assert devices[0].closed
    bus = ros[0]
    rows = [json.loads(s) for s in log.path.read_text().splitlines()]
    ticks = [s for s in rows if s['event'] == 'tick']
    assert ticks[0]['published'] is False
    assert ticks[-1]['state'] == 'FAULT'
    if execute:
        assert any(t['published'] for t in ticks)
        assert bus.services[0] == ('/control_enable', True)
        assert ('/control_enable', False) in bus.services
        assert ('/emergency_stop', None) in bus.services
        assert any(abs(t['joint2']-.6) > 1e-5 for t in bus.accepted_targets)
        assert all(len(m.name) == len(m.position) == len(m.effort) == 7 for t, m in bus.sent if t == '/control/joint_states')
    else:
        assert '/control/joint_states' not in bus.pubs
        assert not bus.services


def test_input_exception_still_closes_gate_and_device(ros, monkeypatch, tmp_path):
    class BrokenInput:
        info = {}
        closed = False
        def __init__(self, device):
            pass
        def wait_calibrated(self):
            pass
        def poll(self):
            raise OSError('simulated unplug')
        def close(self):
            BrokenInput.closed = True
    monkeypatch.setattr('piper_joycon.ros_node.JoyConInput', BrokenInput)
    args = SimpleNamespace(execute=True, session='test-session', device=None, seconds=0, tcp_offset=[0, 0, .1425])
    log = Log(tmp_path, 'disconnect')
    try:
        with pytest.raises(OSError, match='unplug'):
            run(args, Config(), log)
    finally:
        log.close()
    assert BrokenInput.closed
    assert ('/emergency_stop', None) in ros[0].services
    assert ('/control_enable', False) in ros[0].services


def test_supervisor_death_stops_orphaned_control(ros, monkeypatch, tmp_path):
    parent = [42]
    class Input:
        info = {}
        def __init__(self, device):
            self.seq = 0
        def wait_calibrated(self):
            pass
        def poll(self):
            self.seq += 1
            if self.seq == 5:
                parent[0] = 1
            buttons = {'plus'} if self.seq == 2 else {'zr'} if self.seq >= 4 else set()
            return Frame(time.monotonic(), self.seq, buttons=frozenset(buttons))
        def close(self):
            pass
    monkeypatch.setattr('piper_joycon.ros_node.JoyConInput', Input)
    monkeypatch.setattr('piper_joycon.ros_node.os.getppid', lambda: parent[0])
    args = SimpleNamespace(execute=True, session='test-session', device=None, seconds=0,
                           tcp_offset=[0, 0, .1425], supervisor_pid=42)
    log = Log(tmp_path, 'parent_death')
    try:
        assert run(args, Config(), log) == 4
    finally:
        log.close()
    rows = [json.loads(s) for s in log.path.read_text().splitlines()]
    tick = [r for r in rows if r['event'] == 'tick'][-1]
    assert tick['published'] is False and 'supervisor' in tick['reason']
    assert ('/control_enable', False) in ros[0].services


@pytest.mark.parametrize('mode,should_stop', [('absent', False), ('idle', False), ('expired', True), ('replay', True)])
def test_watchdog_expiry_and_replayed_heartbeat_cannot_extend_lease(ros, monkeypatch, mode, should_stop):
    from piper_dualsense.lease import packet
    from piper_joycon.watchdog import run as watchdog_run, HEARTBEAT
    from std_msgs.msg import String
    clock, calls = [10.], [0]
    original = packet('wd-session', 1, engaged=mode != 'idle')
    def spin(node, **kw):
        calls[0] += 1
        clock[0] += .05
        if mode != 'absent' and (calls[0] == 1 or mode == 'replay'):
            node.subscriptions[HEARTBEAT](String(data=original))
    monkeypatch.setattr(rclpy, 'spin_once', spin)
    monkeypatch.setattr(rclpy, 'ok', lambda: calls[0] < 16)
    monkeypatch.setattr('piper_joycon.watchdog.time.monotonic', lambda: clock[0])
    assert watchdog_run('wd-session') == (4 if should_stop else 0)
    requested = [topic for topic, value in ros[0].services]
    assert ('/emergency_stop' in requested) is should_stop
    assert ('/control_enable' in requested) is should_stop
    if should_stop:
        assert any('0.3 秒' in text for text in ros[0].errors)
