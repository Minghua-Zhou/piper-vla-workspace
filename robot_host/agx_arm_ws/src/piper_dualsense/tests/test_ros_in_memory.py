"""Real ROS message classes on an IN-MEMORY bus. No DDS, CAN or real arm.

Exercise transport and main-loop glue in this network-restricted environment.
"""
from argparse import Namespace
import json
from types import SimpleNamespace
import time

from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from rcl_interfaces.msg import ParameterValue
from rcl_interfaces.srv import GetParameters
import pytest
import rclpy
from rclpy.time import Time
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from std_srvs.srv import Empty, SetBool

from piper_dualsense.cli import Log, prepare_or_status
from piper_dualsense.core import Config, NAMES, Pad
from piper_dualsense.host import HostRos, PARAMETERS, local_core
from piper_dualsense.lease import packet
from piper_dualsense.watchdog import ACK


class Future:
    def __init__(self, result):
        self.response = result
    def done(self):
        return True
    def result(self):
        return self.response


class MemoryBus:
    def __init__(self, name):
        self.name = name
        self.subscriptions = {}
        self.pubs = {}
        self.sent = []
        self.services = []
        self.other_control = False
        self.duplicate_feedback = False
        self.current = dict(zip(NAMES, (0.0, .6, -.8, 0.0, .2, 0.0, .025)))
        self.seq = 0
        self.errors = []
        self.params = dict(zip(PARAMETERS, ('piper', 'agx_gripper', 'can0', False, 10, False, False)))
        self.enabled = True
        self.gripper_enabled = True
        self.gate_open = False  # Real stop callback leaves this false across runs.
        self.accepted_targets = []
        self.ctrl_mode = '1'
        self.teach_status = '2'

    def get_clock(self):
        return SimpleNamespace(now=lambda: Time(nanoseconds=time.time_ns()))

    def create_subscription(self, kind, topic, callback, qos):
        self.subscriptions[topic] = callback

    def create_publisher(self, kind, topic, qos):
        bus = self
        class Publisher:
            def publish(self, msg):
                assert isinstance(msg, kind)
                bus.sent.append((topic, msg))
                if topic == '/control/joint_states':
                    assert list(msg.name) == list(NAMES)
                    assert len(msg.position) == len(msg.effort) == 7
                    if bus.gate_open:
                        bus.current = dict(zip(msg.name, msg.position))
                        bus.accepted_targets.append(dict(bus.current))
                        bus.gripper_enabled = True
                        bus.ctrl_mode = '1'
                elif topic == '/control/move_j':
                    assert list(msg.name) == list(NAMES[:6]) and len(msg.position) == 6
                    if bus.gate_open and getattr(bus, 'home_moves', True):
                        bus.current.update(zip(msg.name, msg.position))
                        bus.accepted_targets.append(dict(bus.current))
                        bus.ctrl_mode = '1'
            def get_subscription_count(self):
                return 1
        pub = Publisher()
        self.pubs[topic] = pub
        return pub

    def create_client(self, kind, topic):
        bus = self
        class Client:
            def service_is_ready(self):
                return True
            def call_async(self, request):
                assert isinstance(request, kind.Request)
                if kind == GetParameters:
                    values = []
                    for name in request.names:
                        v = bus.params[name]
                        values.append(ParameterValue(type=1, bool_value=v) if type(v) is bool else
                                      ParameterValue(type=2, integer_value=v) if type(v) is int else
                                      ParameterValue(type=4, string_value=v))
                    return Future(GetParameters.Response(values=values))
                bus.services.append((topic, getattr(request, 'data', None)))
                if topic == '/enable_agx_arm':
                    bus.enabled = request.data
                if topic == '/control_enable':
                    bus.gate_open = request.data
                if topic == '/move_home' and getattr(bus, 'home_moves', True):
                    for name in NAMES[:6]:
                        bus.current[name] = 0.0
                return Future(SetBool.Response(success=True, message='in-memory response') if kind == SetBool else Empty.Response())
        return Client()

    def endpoint(self, name, typ='sensor_msgs/msg/JointState'):
        return SimpleNamespace(node_namespace='/', node_name=name, topic_type=typ)

    def get_node_names_and_namespaces(self):
        return [('agx_arm_ctrl_single_node', '/'), (self.name, '/'), ('piper_dualsense_watchdog', '/')]

    def get_publishers_info_by_topic(self, topic):
        if topic.startswith('/feedback/'):
            info = [self.endpoint('agx_arm_ctrl_single_node')]
            if self.duplicate_feedback:
                info.append(self.endpoint('imposter'))
            return info
        if topic == ACK:
            return [self.endpoint('piper_dualsense_watchdog', 'std_msgs/msg/String')]
        result = [self.endpoint(self.name)] if topic in self.pubs else []
        if topic == '/control/move_p' and self.other_control:
            result.append(self.endpoint('another_teleop'))
        return result

    def get_subscriptions_info_by_topic(self, topic):
        return [self.endpoint('agx_arm_ctrl_single_node')]

    def get_service_names_and_types(self):
        return [('/control_enable', ['std_srvs/srv/SetBool']),
                ('/enable_agx_arm', ['std_srvs/srv/SetBool']),
                ('/move_home', ['std_srvs/srv/Empty']),
                ('/emergency_stop', ['std_srvs/srv/Empty'])]

    def get_logger(self):
        return SimpleNamespace(error=self.errors.append, info=lambda s: None)

    def destroy_node(self):
        pass

    def pump(self):
        self.seq += 1
        stamp = self.get_clock().now().to_msg()
        msg = JointState(name=list(NAMES), position=list(self.current.values()))
        msg.header.stamp = stamp
        if '/feedback/joint_states' in self.subscriptions:
            self.subscriptions['/feedback/joint_states'](msg)
        core = local_core()
        for topic, values in (
            ('arm', {'arm': dict(ctrl_mode=self.ctrl_mode, arm_status='0', err_status='0', teach_status=self.teach_status, motion_status='0')}),
            ('motor', {n: dict(enabled=str(self.enabled).lower(), **dict.fromkeys(core.MOTOR_FAULTS, 'false')) for n in NAMES[:6]}),
            ('gripper', {'gripper': dict(driver_enable_status=str(self.gripper_enabled).lower(), **dict.fromkeys(core.GRIPPER_FAULTS, 'false'))})):
            if f'/feedback/{topic}_status' not in self.subscriptions:
                continue
            array = DiagnosticArray()
            array.header.stamp = stamp
            array.status = [DiagnosticStatus(name=n, level=DiagnosticStatus.OK,
                            values=[KeyValue(key=k, value=v) for k, v in fields.items()])
                            for n, fields in values.items()]
            self.subscriptions[f'/feedback/{topic}_status'](array)
        if ACK in self.subscriptions:
            self.subscriptions[ACK](String(data=packet(getattr(self, 'ack_session', 'test-session'), self.seq, healthy=True)))


@pytest.fixture
def ros(monkeypatch):
    nodes = []
    def create(name):
        bus = MemoryBus(name)
        nodes.append(bus)
        return bus
    monkeypatch.setattr(rclpy, 'init', lambda **kw: None)
    monkeypatch.setattr(rclpy, 'create_node', create)
    monkeypatch.setattr(rclpy, 'spin_once', lambda node, **kw: node.pump())
    monkeypatch.setattr(rclpy, 'ok', lambda: True)
    monkeypatch.setattr(rclpy, 'try_shutdown', lambda: None)
    return nodes


def test_real_message_transport_read_only_has_no_command_publisher(ros):
    host = HostRos(command=False)
    measured = host.wait_ready(enabled=True)
    assert set(measured) == set(NAMES)
    assert not host.graph_issues()
    assert host.health_problem() == ''
    with pytest.raises(RuntimeError, match='只读'):
        host.publish(measured)
    assert '/control/joint_states' not in ros[0].pubs
    assert not ros[0].services


def test_complete_seven_target_and_effort_units(ros):
    host = HostRos(command=True)
    current = host.wait_ready(enabled=True)
    target = {**current, 'joint1': .01, 'gripper': .03}
    host.publish(target, 1.0)
    topic, msg = ros[0].sent[-1]
    assert topic == '/control/joint_states'
    assert dict(zip(msg.name, msg.position)) == target
    assert list(msg.effort) == [0.] * 6 + [1.]
    assert msg.header.stamp.sec > 0


def test_other_mode_controller_and_duplicate_feedback_block(ros):
    host = HostRos(command=True)
    host.wait_ready()
    ros[0].other_control = True
    assert any('/control/move_p' in x for x in host.graph_issues())
    ros[0].duplicate_feedback = True
    assert any('反馈源必须唯一' in x for x in host.graph_issues())


def test_jazzy_byte_diagnostic_fault_and_disabled_motor(ros):
    host = HostRos()
    host.wait_ready()
    ros[0].enabled = False
    ros[0].pump()
    assert '未确认使能' in host.health_problem(True)
    assert host.health_problem(False) == ''


def test_prepare_only_explicit_execute_sends_enable_then_full_hold(ros, tmp_path, monkeypatch):
    monkeypatch.setattr('piper_dualsense.cli.ensure_host_access', lambda: None)
    args = Namespace(command='prepare', execute=True)
    log = Log(tmp_path, 'memory_prepare')
    try:
        assert prepare_or_status(args, Config(), log) == 0
    finally:
        log.close()
    assert ros[0].services[:2] == [('/enable_agx_arm', True), ('/control_enable', True)]
    sent = [(t, m) for t, m in ros[0].sent if t.startswith('/control/')]
    assert len(sent) == 1
    assert list(sent[0][1].name) == list(NAMES)


def test_run_live_glue_on_memory_bus_and_fault_cleanup(ros, tmp_path, monkeypatch):
    from piper_dualsense.ros_node import run
    pad_list = [Pad(), Pad(buttons=frozenset(('options',))), Pad(buttons=frozenset(('l1',)))]
    axes = {**Pad().axes, 'lx': .7, 'r2': .5}
    pad_list += [Pad(axes, frozenset(('l1',)))] * 5
    pad_list += [Pad(), Pad(buttons=frozenset(('circle',)))]
    pads = iter(pad_list)
    class FakePad:
        path = 'IN_MEMORY_NOT_HARDWARE'
        def __init__(self, *a, **kw):
            pass
        def sample(self):
            return next(pads)
        def close(self):
            pass
    monkeypatch.setattr('piper_dualsense.ros_node.DualSense', FakePad)
    args = Namespace(execute=True, session='test-session', device=None, seconds=0)
    log = Log(tmp_path, 'memory_run')
    try:
        assert run(args, Config(), log) == 4  # Deliberate Circle stop is a latched fault.
    finally:
        log.close()
    rows = [json.loads(s) for s in log.path.read_text().splitlines()]
    ticks = [r for r in rows if r['event'] == 'tick']
    assert ticks[0]['published'] is False and ticks[1]['published'] is False
    assert any(r['published'] is True for r in ticks[2:])
    release = [r for r in ticks if r['reason'] == '松手保持' and r['target']]
    assert len(release) == 1 and release[0]['target'] == release[0]['measured']
    assert ticks[-1]['state'] == 'FAULT' and ticks[-1]['published'] is False
    assert ('/emergency_stop', None) in ros[0].services
    assert ('/control_enable', False) in ros[0].services
    assert ros[0].services[0] == ('/control_enable', True)
    assert any(abs(t['joint1'] - (-0.0)) > .0001 for t in ros[0].accepted_targets)
    assert any(r['event'] == 'gate_opened' for r in rows)


def test_preview_loop_never_creates_or_sends_motion(ros, tmp_path, monkeypatch):
    from piper_dualsense.ros_node import run
    pads = iter([Pad(), Pad(buttons=frozenset(('options',))),
                 Pad(buttons=frozenset(('l1',))), Pad(buttons=frozenset(('circle',)))])
    class FakePad:
        path = 'IN_MEMORY_NOT_HARDWARE'
        def __init__(self, *a, **kw):
            pass
        def sample(self):
            return next(pads)
        def close(self):
            pass
    monkeypatch.setattr('piper_dualsense.ros_node.DualSense', FakePad)
    log = Log(tmp_path, 'memory_preview')
    try:
        assert run(Namespace(execute=False, session=None, device=None, seconds=0), Config(), log) == 4
    finally:
        log.close()
    assert '/control/joint_states' not in ros[0].pubs
    assert not any(topic.startswith('/control/') for topic, _ in ros[0].sent)
    assert not ros[0].services


@pytest.mark.parametrize('mode,should_stop', [('absent', False), ('idle', False),
                                            ('engaged', True), ('replay', True)])
def test_independent_watchdog_expiry_on_memory_bus(ros, monkeypatch, mode, should_stop):
    from piper_dualsense.watchdog import run, HEARTBEAT
    clock = [10.0]
    counter = [0]
    original = packet('watch-session', 1, engaged=mode != 'idle')
    def spin(node, **kwargs):
        counter[0] += 1
        clock[0] += .05
        if mode != 'absent' and (counter[0] == 1 or mode == 'replay'):
            node.subscriptions[HEARTBEAT](String(data=original))
    monkeypatch.setattr('piper_dualsense.watchdog.time.monotonic', lambda: clock[0])
    monkeypatch.setattr(rclpy, 'spin_once', spin)
    monkeypatch.setattr(rclpy, 'ok', lambda: counter[0] < 20)
    result = run('watch-session')
    if should_stop:
        assert result == 4
        assert any('心跳超过 0.3' in s for s in ros[0].errors)
        assert ros[0].services == [('/emergency_stop', None), ('/control_enable', False)]
        assert any(json.loads(m.data)['healthy'] is False for _, m in ros[0].sent)
    else:
        assert result == 0 and not ros[0].services


def test_prepare_preview_has_no_enable_or_motion(ros, tmp_path, monkeypatch):
    monkeypatch.setattr('piper_dualsense.cli.ensure_host_access', lambda: None)
    log = Log(tmp_path, 'memory_prepare_preview')
    try:
        assert prepare_or_status(Namespace(command='prepare', execute=False), Config(), log) == 0
    finally:
        log.close()
    assert not ros[0].services and '/control/joint_states' not in ros[0].pubs


def test_first_takeover_requires_stationary_observation(ros):
    host = HostRos()
    with pytest.raises(RuntimeError, match='稳定的静止反馈'):
        host.wait_ready(timeout=.02, stationary=True)
    assert not ros[0].services


@pytest.mark.parametrize('execute', [False, True])
def test_near_boundary_recovery_transport_reads_back_actual_target(ros, tmp_path, monkeypatch, execute):
    from piper_dualsense.cli import recover
    original_create = rclpy.create_node
    def create(name):
        node = original_create(name)
        node.current['joint2'] = -.001989675
        node.current['joint3'] = .000349066
        return node
    monkeypatch.setattr(rclpy, 'create_node', create)
    monkeypatch.setattr('piper_dualsense.cli.ensure_host_access', lambda: None)
    log = Log(tmp_path, 'memory_boundary_recovery')
    try:
        assert recover(Namespace(execute=execute), Config(), log) == 0
    finally:
        log.close()
    sent = [m for t, m in ros[0].sent if t.startswith('/control/')]
    if execute:
        assert len(sent) == 1
        assert ros[0].current['joint2'] > 0 and ros[0].current['joint3'] < 0
        assert ros[0].services == [('/control_enable', True)]
        assert 'recovery_reached' in log.path.read_text()
    else:
        assert not sent and not ros[0].services


def test_prepare_switches_ended_teach_to_can_by_current_hold_not_home(ros, tmp_path, monkeypatch):
    original_create = rclpy.create_node
    def create(name):
        node = original_create(name)
        node.ctrl_mode = '2'
        node.teach_status = '2'
        return node
    monkeypatch.setattr(rclpy, 'create_node', create)
    monkeypatch.setattr('piper_dualsense.cli.ensure_host_access', lambda: None)
    log = Log(tmp_path, 'memory_teach_to_can')
    try:
        assert prepare_or_status(Namespace(command='prepare', execute=True), Config(), log) == 0
    finally:
        log.close()
    assert ros[0].ctrl_mode == '1'
    assert len(ros[0].accepted_targets) == 1
    assert ros[0].accepted_targets[0]['joint2'] == .6  # Not zero/home.
    assert not any('teach' in t or 'home' in t for t, _ in ros[0].services)


def test_active_teaching_cannot_use_mode_transition(ros):
    host = HostRos()
    host.wait_ready()
    ros[0].ctrl_mode, ros[0].teach_status = '2', '1'
    ros[0].pump()
    assert host.health_problem(False, allow_mode_transition=True)
    ros[0].teach_status = '2'
    ros[0].pump()
    assert host.health_problem(False, allow_mode_transition=True) == ''
    assert host.health_problem(True)  # Normal run still requires actual CAN mode.


def fake_home_watchdog(ros, monkeypatch):
    from piper_dualsense import homing
    class Watchdog:
        def __init__(self, command, **kw):
            assert command[1:4] == ['-m', 'piper_dualsense', 'watchdog']
            ros[0].ack_session = command[-1]
            self.code = None
        def poll(self):
            return self.code
        def send_signal(self, signal):
            self.code = 0
        def wait(self, **kw):
            return 0
        def kill(self):
            self.code = -9
    monkeypatch.setattr(homing.subprocess, 'Popen', Watchdog)


def test_record_home_uses_explicit_move_j_zero_and_feedback_keeps_gripper(ros, tmp_path, monkeypatch):
    from piper_dualsense.homing import home_before_recording
    monkeypatch.setattr('piper_dualsense.cli.DEFAULT_LOGS', tmp_path)
    fake_home_watchdog(ros, monkeypatch)
    evidence = []
    actual = home_before_recording(timeout=2, report=lambda **kw: evidence.append(kw))
    bus = ros[0]
    assert actual['gripper'] == .025
    assert all(actual[n] == 0 for n in NAMES[:6])
    assert bus.services == [('/control_enable', True), ('/control_enable', False)]
    targets = [msg for topic, msg in bus.sent if topic == '/control/move_j']
    assert len(targets) == 1 and list(targets[0].position) == [0.] * 6
    assert list(targets[0].name) == list(NAMES[:6])
    assert '/control/joint_states' not in bus.pubs
    assert evidence[-1]['status'] == 'reached'
    assert evidence[-1]['max_joint_error_deg'] == 0
    assert all('enable_agx_arm' not in topic for topic, _ in bus.services)


def test_record_home_slow_watchdog_start_refreshes_parameters(ros, tmp_path, monkeypatch):
    from piper_dualsense import homing
    monkeypatch.setattr('piper_dualsense.cli.DEFAULT_LOGS', tmp_path)
    fake_home_watchdog(ros, monkeypatch)
    spawn = homing.subprocess.Popen

    def slow_start(*args, **kwargs):
        time.sleep(2.1)  # Longer than the host parameter cache lifetime.
        return spawn(*args, **kwargs)

    monkeypatch.setattr(homing.subprocess, 'Popen', slow_start)
    homing.home_before_recording(timeout=2)
    assert len(ros[0].accepted_targets) == 1


def test_record_home_lost_ack_stops_motion(ros, tmp_path, monkeypatch):
    from piper_dualsense.homing import home_before_recording
    monkeypatch.setattr('piper_dualsense.cli.DEFAULT_LOGS', tmp_path)
    fake_home_watchdog(ros, monkeypatch)

    def drop_ack_after_motion():
        if ros and ros[0].accepted_targets:
            ros[0].subscriptions.pop(ACK, None)

    with pytest.raises(RuntimeError, match='未及时收到看门狗响应'):
        home_before_recording(timeout=2, alive_check=drop_ack_after_motion)
    assert len(ros[0].accepted_targets) == 1
    assert ('/emergency_stop', None) in ros[0].services
    assert not ros[0].gate_open


def test_home_publication_without_zero_feedback_aborts_and_requests_hold(ros, tmp_path, monkeypatch):
    from piper_dualsense.homing import home_before_recording
    monkeypatch.setattr('piper_dualsense.cli.DEFAULT_LOGS', tmp_path)
    fake_home_watchdog(ros, monkeypatch)
    create = rclpy.create_node
    def no_motion(name):
        node = create(name)
        node.home_moves = False
        return node
    monkeypatch.setattr(rclpy, 'create_node', no_motion)
    evidence = []
    with pytest.raises(RuntimeError, match='未确认到位'):
        home_before_recording(timeout=.05, report=lambda **kw: evidence.append(kw))
    assert evidence[-1]['status'] == 'failed'
    assert sum(topic == '/control/move_j' for topic, msg in ros[0].sent) == 1
    assert ('/emergency_stop', None) in ros[0].services
    assert ros[0].current['joint2'] == .6


def test_homing_interrupt_requests_stop_before_any_recorder(ros, tmp_path, monkeypatch):
    from piper_dualsense.homing import home_before_recording
    monkeypatch.setattr('piper_dualsense.cli.DEFAULT_LOGS', tmp_path)
    fake_home_watchdog(ros, monkeypatch)
    def interrupt_after_command():
        if ros and any(topic == '/control/move_j' for topic, msg in ros[0].sent):
            raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        home_before_recording(alive_check=interrupt_after_command)
    assert ('/emergency_stop', None) in ros[0].services
    assert sum(topic == '/control/move_j' for topic, msg in ros[0].sent) == 1
