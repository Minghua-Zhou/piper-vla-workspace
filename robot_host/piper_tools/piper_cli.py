#!/usr/bin/python3
"""PiPER ROS 2 CLI. Preview by default; never opens CAN or enables motors."""
from __future__ import annotations

import argparse
import fcntl
import json
import math
from pathlib import Path
import shlex
import sys
import time

from piper_core import (
    Diagnostic, FeedbackStore, GRIPPER_FAULTS, JOINTS, MOTOR_FAULTS,
    ToolError, boolean, execute_once, health_issues, load_profile,
    make_plan, parameter_issues, validate_request,
)

ROOT = Path(__file__).resolve().parent
PARAMETERS = (
    'arm_type', 'effector_type', 'can_port', 'auto_enable', 'speed_percent',
    'control_enabled', 'fast_mode', 'use_sim_time', 'fw_version',
)


def positive_float(text):
    try:
        value = float(text)
        if not math.isfinite(value) or not 0 < value <= 60:
            raise ValueError()
        return value
    except ValueError:
        raise argparse.ArgumentTypeError('必须是 0..60 之间的有限正数') from None


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--timeout', type=positive_float, default=5.0,
                        help='等待连接/到位的超时秒数，各阶段有独立期限，默认 5')
    common.add_argument('--json', action='store_true', help='输出 JSON')
    commands = parser.add_subparsers(dest='command', required=True)
    status = commands.add_parser('status', parents=[common], help='持续观察约 1 秒并显示最新反馈')
    status.add_argument('--gripper-enable-command', action='store_true',
                        help='只生成按当前开度手动使能夹爪的 ROS 命令，不执行')
    jog = commands.add_parser('jog', parents=[common], help='相对单轴点动；默认预览')
    jog.add_argument('--joint', required=True, choices=JOINTS)
    jog.add_argument('--deg', type=float, required=True)
    jog.add_argument('--execute', action='store_true', help='会让机械臂运动；只发送一次')
    gripper = commands.add_parser('gripper', parents=[common], help='夹爪开度；默认预览')
    gripper.add_argument('--mm', type=float, required=True)
    gripper.add_argument('--force', type=float, default=1.0, help='夹持力 N，默认 1.0，本机范围 0.5..3')
    gripper.add_argument('--execute', action='store_true', help='会让夹爪运动；只发送一次')
    return parser.parse_args(argv)


def stamp_ns(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


class RosTransport:
    def __init__(self, profile, timeout):
        # Delayed imports allow argument validation without a ROS context.
        import rclpy
        from diagnostic_msgs.msg import DiagnosticArray
        from rcl_interfaces.srv import GetParameters
        from rclpy.node import Node
        from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
        from sensor_msgs.msg import JointState

        self.rclpy = rclpy
        self.JointState = JointState
        self.store = FeedbackStore()
        self.profile = profile
        self.timeout = timeout
        self.parameters = {}
        self.parameter_error = ''
        self.publisher = None
        self.published = False
        self.rclpy.init(args=[])
        self.node = Node('piper_cli', enable_rosout=False)
        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT,
                         durability=DurabilityPolicy.VOLATILE)
        self.node.create_subscription(JointState, '/feedback/joint_states', self._joint, qos)
        for short in ('arm', 'motor', 'gripper'):
            self.node.create_subscription(DiagnosticArray, f'/feedback/{short}_status',
                                          lambda msg, key=short: self._diagnostic(key, msg), qos)
        self.param_client = self.node.create_client(GetParameters, profile['driver_node'] + '/get_parameters')

    def _joint(self, msg):
        self.store.accept_joint(msg.name, msg.position, stamp_ns(msg.header.stamp), time.monotonic())

    def _diagnostic(self, key, msg):
        now = time.monotonic()
        entries = {}
        for item in msg.status:
            if item.name in entries:
                entries.clear()  # Ambiguous duplicated diagnostic names: fail closed.
                break
            level = int.from_bytes(item.level, 'little') if isinstance(item.level, bytes) else int(item.level)
            entries[item.name] = Diagnostic(item.name, level, item.message,
                                            {value.key: value.value for value in item.values},
                                            stamp_ns(msg.header.stamp), now)
        self.store.diagnostics[key] = entries

    @staticmethod
    def monotonic():
        return time.monotonic()

    def ros_ns(self):
        return self.node.get_clock().now().nanoseconds

    def spin(self, seconds=0.02):
        if not self.rclpy.ok():
            raise ToolError('ROS context 已关闭；不会重发动作', 3)
        self.rclpy.spin_once(self.node, timeout_sec=seconds)

    def feedback(self):
        return self.store.fresh_joint(time.monotonic(), self.ros_ns())

    def acquire(self, observe=0.2):
        deadline = time.monotonic() + self.timeout
        first = None
        first_sequence = 0
        while time.monotonic() < deadline:
            self.spin()
            try:
                sample = self.feedback()
            except ToolError:
                first = None
                continue
            if first is None:
                first = time.monotonic()
                first_sequence = sample.sequence
            if time.monotonic() - first >= observe and sample.sequence - first_sequence >= 2:
                return sample
        raise ToolError(f'等待持续 /feedback/joint_states 超时：{self.store.joint_problem or "没有足够的新时间戳反馈"}', 3)

    def read_parameters(self):
        from rcl_interfaces.srv import GetParameters
        deadline = time.monotonic() + self.timeout
        while not self.param_client.service_is_ready() and time.monotonic() < deadline:
            self.spin()
        if not self.param_client.service_is_ready():
            self.parameter_error = '官方节点参数查询服务不可用'
            return
        future = self.param_client.call_async(GetParameters.Request(names=list(PARAMETERS)))
        while not future.done() and time.monotonic() < deadline:
            self.spin()
        if not future.done():
            self.parameter_error = '官方节点参数查询超时'
            return
        response = future.result()
        if response is None or len(response.values) != len(PARAMETERS):
            self.parameter_error = '官方节点参数响应不完整'
            return
        fields = {1: 'bool_value', 2: 'integer_value', 3: 'double_value', 4: 'string_value'}
        self.parameters = {name: getattr(value, fields[value.type]) if value.type in fields else None
                           for name, value in zip(PARAMETERS, response.values)}

    def graph_report(self):
        return {
            'nodes': self.node.get_node_names_and_namespaces(),
            'topics': self.node.get_topic_names_and_types(),
            'services': self.node.get_service_names_and_types(),
            'feedback_publishers': [self._endpoint(x) for x in self.node.get_publishers_info_by_topic('/feedback/joint_states')],
            'move_j_subscribers': [self._endpoint(x) for x in self.node.get_subscriptions_info_by_topic('/control/move_j')],
            'joint_states_subscribers': [self._endpoint(x) for x in self.node.get_subscriptions_info_by_topic('/control/joint_states')],
        }

    @staticmethod
    def _endpoint(info):
        return {'node': info.node_namespace.rstrip('/') + '/' + info.node_name, 'type': info.topic_type}

    def graph_issues(self, topic):
        issues = []
        expected = self.profile['driver_node']
        publishers = [self._endpoint(x) for x in self.node.get_publishers_info_by_topic('/feedback/joint_states')]
        if len(publishers) != 1 or publishers[0] != {'node': expected, 'type': 'sensor_msgs/msg/JointState'}:
            issues.append(f'反馈必须唯一来自官方驱动 {expected}，实际 {publishers}')
        subscribers = [self._endpoint(x) for x in self.node.get_subscriptions_info_by_topic(topic)]
        if len(subscribers) != 1 or subscribers[0] != {'node': expected, 'type': 'sensor_msgs/msg/JointState'}:
            issues.append(f'{topic} 必须有唯一的官方驱动订阅者，实际 {subscribers}')
        services = dict(self.node.get_service_names_and_types())
        for service in ('/enable_agx_arm', '/control_enable'):
            if services.get(service) != ['std_srvs/srv/SetBool']:
                issues.append(f'{service} 缺失或不是 std_srvs/srv/SetBool')
        if self.parameter_error:
            issues.append(self.parameter_error)
        issues.extend(parameter_issues(self.parameters, self.profile))
        return issues

    def check_health(self, kind):
        problems = health_issues(self.store, kind, time.monotonic(), self.ros_ns())
        if problems:
            raise ToolError('执行条件不满足：\n  ' + '\n  '.join(problems), 6)

    def prepare_publisher(self, topic):
        from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.VOLATILE)
        self.publisher = self.node.create_publisher(self.JointState, topic, qos)
        deadline = time.monotonic() + self.timeout
        while self.publisher.get_subscription_count() == 0 and time.monotonic() < deadline:
            self.spin()
            self.feedback()
        if self.publisher.get_subscription_count() != 1:
            raise ToolError('未匹配到唯一驱动订阅者；没有发送目标')

    def check_execution(self, plan):
        self.read_parameters()  # Fresh read immediately before the one publication.
        issues = self.graph_issues(plan.topic)
        other_publishers = [self._endpoint(x) for x in self.node.get_publishers_info_by_topic(plan.topic)
                            if self._endpoint(x)['node'] != '/piper_cli']
        if other_publishers:
            issues.append(f'动作话题存在其他发布者：{other_publishers}；请先停止其他控制源')
        if issues:
            raise ToolError('接口检查未通过：\n  ' + '\n  '.join(issues))
        self.feedback()
        self.check_health(plan.kind)

    def publish_once(self, plan):
        if self.published:
            raise ToolError('拒绝重复发布动作')
        msg = self.JointState()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.name = list(plan.names)
        msg.position = list(plan.positions)
        msg.effort = list(plan.effort)
        self.publisher.publish(msg)
        self.published = True

    def close(self):
        self.node.destroy_node()
        self.rclpy.try_shutdown()


def status_data(transport):
    sample = transport.feedback()
    data = {
        'model': 'piper', 'feedback_sequence': sample.sequence,
        'feedback_age_s': round(time.monotonic() - sample.received, 4),
        'source_stamp_ns': sample.stamp_ns,
        'joints': {name: {'rad': sample.positions[name], 'deg': math.degrees(sample.positions[name])} for name in JOINTS},
        'gripper_mm': sample.positions.get('gripper', float('nan')) * 1000,
        'driver_parameters': transport.parameters, 'parameter_error': transport.parameter_error,
        'diagnostics': {}, 'graph': transport.graph_report(),
        'joint_limits_rad': transport.profile['joint_limits_rad'],
        'outside_limits': [name for name in JOINTS if not
                           transport.profile['joint_limits_rad'][name][0] <= sample.positions[name] <=
                           transport.profile['joint_limits_rad'][name][1]],
    }
    if not math.isfinite(data['gripper_mm']):
        data['gripper_mm'] = None
    for topic, entries in transport.store.diagnostics.items():
        data['diagnostics'][topic] = {}
        for name, item in entries.items():
            data['diagnostics'][topic][name] = {
                'level': item.level, 'message': item.message, 'values': dict(item.values),
                'received_age_s': round(time.monotonic() - item.received, 4),
                'source_age_s': round((transport.ros_ns() - item.stamp_ns) / 1e9, 4),
            }
    return data


def show_status(data):
    print(f'PiPER 最新反馈（观察期间收到 {data["feedback_sequence"]} 条新时间戳消息）')
    for name, value in data['joints'].items():
        flag = ' [当前反馈超出配置限位]' if name in data['outside_limits'] else ''
        print(f'  {name}: {value["rad"]:+.6f} rad  {value["deg"]:+.3f}°{flag}')
    print('  gripper: ' + (f'{data["gripper_mm"]:.3f} mm' if data['gripper_mm'] is not None else '未知/缺失'))
    print('驱动参数:', json.dumps(data['driver_parameters'], ensure_ascii=False))
    print('control_enabled 是启动参数；本机 /control_enable 回调不更新该参数，不能用它查询当前门控。')
    for topic in ('arm', 'motor', 'gripper'):
        entries = data['diagnostics'].get(topic, {})
        if not entries:
            print(f'  {topic}: 状态未知/未收到')
        for name, item in entries.items():
            enabled = item['values'].get('enabled', item['values'].get('driver_enable_status', 'n/a'))
            fields = MOTOR_FAULTS if topic == 'motor' else GRIPPER_FAULTS if topic == 'gripper' else ('err_status', 'arm_status', 'ctrl_mode', 'teach_status')
            values = {field: item['values'].get(field, 'unknown') for field in fields}
            print(f'  {topic}/{name}: enabled={enabled}, level={item["level"]}, age={item["source_age_s"]:.3f}s, {values}')


def manual_gripper_command(transport, profile):
    sample = transport.feedback()
    arm = transport.store.fresh_diagnostic('arm', 'arm', time.monotonic(), transport.ros_ns())
    if json.loads(arm.values.get('ctrl_mode', 'null')) != 1:
        raise ToolError('当前不是 CAN 控制模式；先切回 ctrl_mode=1，再生成夹爪使能命令', 6)
    if 'gripper' not in sample.positions:
        raise ToolError('没有新鲜夹爪开度，不能生成使能命令', 3)
    width = sample.positions['gripper']
    validate_request('gripper', profile, mm=width * 1000, force=1.0)
    status = transport.store.fresh_diagnostic('gripper', 'gripper', time.monotonic(), transport.ros_ns())
    if any(boolean(status.values.get(field)) is not False for field in GRIPPER_FAULTS):
        raise ToolError('夹爪故障或状态不可读，不能生成使能命令', 6)
    payload = json.dumps({'name': ['gripper'], 'position': [width], 'effort': [1.0]}, allow_nan=False)
    print(f'仅生成命令；复制执行会使能夹爪并保持此刻开度 {width*1000:.3f} mm，可能建立夹持力或运动。请先现场使能六轴。', file=sys.stderr)
    print('/usr/bin/python3 /opt/ros/jazzy/bin/ros2 topic pub --once --qos-reliability reliable '
          '/control/joint_states sensor_msgs/msg/JointState ' + shlex.quote(payload))


def main(argv=None):
    args = arguments(argv)
    transport = None
    lock = None
    try:
        profile = load_profile(ROOT / 'piper_model.json')
        request = {name: getattr(args, name, None) for name in ('joint', 'deg', 'mm')}
        request['force'] = getattr(args, 'force', 1.0)
        if args.command != 'status':
            validate_request(args.command, profile, **request)
        if getattr(args, 'execute', False):
            lock = (ROOT / '.execute.lock').open('a')
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ToolError('另一个 CLI 动作尚未结束，拒绝并行动作') from None
        transport = RosTransport(profile, args.timeout)
        transport.acquire(observe=min(1.0, args.timeout * 0.5))
        transport.read_parameters()
        if args.command == 'status':
            if args.gripper_enable_command:
                manual_gripper_command(transport, profile)
            else:
                data = status_data(transport)
                print(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)) if args.json else show_status(data)
            return 0
        # Parameters/discovery are read before this snapshot: preserve the most recent pose.
        sample = transport.feedback()
        plan = make_plan(args.command, sample, profile, **request)
        issues = transport.graph_issues(plan.topic) + health_issues(transport.store, plan.kind, time.monotonic(), transport.ros_ns())
        result = {
            'mode': 'execute' if args.execute else 'preview', 'topic': plan.topic,
            'current': {name: plan.current[name] for name in plan.names},
            'target': {'name': list(plan.names), 'position': list(plan.positions), 'effort': list(plan.effort)},
            'execution_blockers': issues, 'published': 0,
        }
        if not args.json:
            print(('执行准备' if args.execute else '预览：不会发布任何目标') + f'  {plan.topic}')
            for name, target in zip(plan.names, plan.positions):
                current = plan.current[name]
                if name == 'gripper':
                    print(f'  gripper: {current*1000:.3f} -> {target*1000:.3f} mm；force={plan.effort[0]:g} N')
                else:
                    print(f'  {name}: {current:+.6f} -> {target:+.6f} rad ({math.degrees(current):+.3f} -> {math.degrees(target):+.3f}°)')
            for problem in issues:
                print('  执行阻止项:', problem)
        if args.execute:
            if issues:
                raise ToolError('执行前检查未通过：\n  ' + '\n  '.join(issues), 6)
            transport.prepare_publisher(plan.topic)
            actual = execute_once(transport, plan, args.timeout)
            result['published'] = 1
            result['actual'] = {name: actual.positions[name] for name in plan.names}
            if not args.json:
                print('已发送一次，连续反馈确认到位；未重发。')
                for name in plan.names:
                    value = actual.positions[name]
                    print(f'  实际 {name}: {value*1000:.3f} mm' if name == 'gripper' else
                          f'  实际 {name}: {value:+.6f} rad ({math.degrees(value):+.3f}°)')
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except KeyboardInterrupt:
        print('已中断；不会重发或恢复旧动作。', file=sys.stderr)
        return 130
    except (ToolError, OSError, ImportError, ValueError) as exc:
        print(f'错误：{exc}', file=sys.stderr)
        if transport is not None and transport.published:
            print('目标已发布一次；停止等待，不重发。CLI 退出不会撤回控制器已接收的目标，请现场确认状态。', file=sys.stderr)
        return exc.code if isinstance(exc, ToolError) else 7
    finally:
        if transport is not None:
            transport.close()
        if lock is not None:
            lock.close()


if __name__ == '__main__':
    raise SystemExit(main())
