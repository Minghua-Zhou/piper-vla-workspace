"""Reuse the audited local limits and diagnostics; interact only via ROS 2."""
import importlib.util
import json
import math
from pathlib import Path
import sys
import time

from .core import NAMES, positions_checked

HOST_ROOT = Path('/home/minghuaz/pan1')
TOOLS = HOST_ROOT / 'piper_tools'
PROFILE = TOOLS / 'piper_model.json'
CONTROL_TOPICS = ('/control/joint_states', '/control/move_j', '/control/move_js',
                  '/control/move_p', '/control/move_l', '/control/move_c',
                  '/control/move_cpv', '/control/move_mit', '/control/hand',
                  '/control/hand_position_time_cmd')
PARAMETERS = ('arm_type', 'effector_type', 'can_port', 'auto_enable',
              'speed_percent', 'fast_mode', 'use_sim_time')


def local_core():
    name = '_piper_dualsense_audited_core'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, TOOLS / 'piper_core.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def profile_and_limits():
    core = local_core()
    profile = core.load_profile(PROFILE)
    limits = {n: tuple(v) for n, v in profile['joint_limits_rad'].items()}
    limits['gripper'] = tuple(profile['gripper_width_m'])
    return profile, limits


def endpoint(info):
    return info.node_namespace.rstrip('/') + '/' + info.node_name


class HostRos:
    def __init__(self, name='piper_dualsense', command=False):
        import rclpy
        from diagnostic_msgs.msg import DiagnosticArray
        from rcl_interfaces.srv import GetParameters
        from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
        from rclpy.signals import SignalHandlerOptions
        from sensor_msgs.msg import JointState
        from std_srvs.srv import SetBool, Empty

        self.core = local_core()
        self.profile, self.limits = profile_and_limits()
        self.rclpy = rclpy
        self.JointState = JointState
        self.SetBool, self.Empty = SetBool, Empty
        self.GetParameters = GetParameters
        self.store = self.core.FeedbackStore()
        # Let Python raise KeyboardInterrupt while DDS remains alive, so finally
        # can still request hold/gate-close. Default rclpy SIGINT closes context
        # before cleanup and caused a real RCLError in the first field trial.
        rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
        self.node = rclpy.create_node(name)
        self.name = '/' + name
        self.qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                              durability=DurabilityPolicy.VOLATILE)
        sensor_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                               durability=DurabilityPolicy.VOLATILE)
        self.node.create_subscription(JointState, '/feedback/joint_states', self.on_joint, sensor_qos)
        for short in ('arm', 'motor', 'gripper'):
            self.node.create_subscription(DiagnosticArray, f'/feedback/{short}_status',
                                          lambda msg, key=short: self.on_diagnostic(key, msg), sensor_qos)
        self.parameter_client = self.node.create_client(GetParameters, self.profile['driver_node'] + '/get_parameters')
        self.clients = {topic: self.node.create_client(kind, topic) for topic, kind in (
            ('/control_enable', SetBool), ('/enable_agx_arm', SetBool), ('/emergency_stop', Empty))}
        self.parameters = {}
        self.param_received = 0.0
        self.param_future = None
        self.param_requested = 0.0
        self.publisher = self.node.create_publisher(JointState, '/control/joint_states', self.qos) if command else None
        self.update_parameters()

    def ros_ns(self):
        return self.node.get_clock().now().nanoseconds

    def on_joint(self, msg):
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        self.store.accept_joint(msg.name, msg.position, stamp, time.monotonic())

    def on_diagnostic(self, key, msg):
        now = time.monotonic()
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        entries = {}
        for item in msg.status:
            if item.name in entries:
                entries.clear()
                break
            level = int.from_bytes(item.level, 'little') if isinstance(item.level, bytes) else int(item.level)
            entries[item.name] = self.core.Diagnostic(item.name, level, item.message,
                {v.key: v.value for v in item.values}, stamp, now)
        self.store.diagnostics[key] = entries

    def spin(self, timeout=0.0):
        if not self.rclpy.ok():
            raise RuntimeError('ROS context 已关闭')
        self.rclpy.spin_once(self.node, timeout_sec=timeout)

    def update_parameters(self):
        now = time.monotonic()
        if self.param_future is not None:
            if self.param_future.done():
                response = self.param_future.result()
                fields = {1: 'bool_value', 2: 'integer_value', 3: 'double_value', 4: 'string_value'}
                if response and len(response.values) == len(PARAMETERS):
                    self.parameters = {k: getattr(v, fields[v.type]) if v.type in fields else None
                                       for k, v in zip(PARAMETERS, response.values)}
                    self.param_received = now
                self.param_future = None
            elif now - self.param_requested > 2:
                self.param_future.cancel()
                self.param_future = None
        if self.param_future is None and now - self.param_requested >= 0.75 and self.parameter_client.service_is_ready():
            request = self.GetParameters.Request(names=list(PARAMETERS))
            self.param_future = self.parameter_client.call_async(request)
            self.param_requested = now

    def measured(self, validate_limits=True):
        sample = self.store.fresh_joint(time.monotonic(), self.ros_ns(), max_age=0.2)
        if 'gripper' not in sample.positions:
            raise ValueError('缺少夹爪位置反馈')
        values = {n: sample.positions[n] for n in NAMES}
        if validate_limits:
            positions_checked(values, self.limits, feedback_tolerance_deg=0.1)
        return values

    def observe(self, timeout=8):
        """Read-only status must still show out-of-limit/faulted feedback."""
        start = time.monotonic()
        last = ''
        while time.monotonic() - start < timeout:
            self.spin(0.01)
            self.update_parameters()
            try:
                values = self.measured(validate_limits=False)
                if time.monotonic() - start >= 0.8:
                    return values
            except Exception as e:
                last = str(e)
        raise RuntimeError('等待反馈超时：' + last + '；ROS 图：' + '; '.join(self.graph_issues()) +
                           '。请先启动 piper_tools/start_driver.sh，检查 ROS_DOMAIN_ID')

    def graph_issues(self):
        issues = []
        expected = self.profile['driver_node']
        nodes = [ns.rstrip('/') + '/' + n for n, ns in self.node.get_node_names_and_namespaces()]
        if nodes.count(expected) != 1 or nodes.count(self.name) != 1:
            issues.append('驱动或遥操作节点缺失/重名；检查 ROS_DOMAIN_ID，禁止重复驱动')
        for topic in ('/feedback/joint_states', '/feedback/arm_status', '/feedback/motor_status', '/feedback/gripper_status'):
            infos = self.node.get_publishers_info_by_topic(topic)
            if len(infos) != 1 or endpoint(infos[0]) != expected:
                issues.append(f'{topic} 反馈源必须唯一为 {expected}')
        subscribers = self.node.get_subscriptions_info_by_topic('/control/joint_states')
        if sum(endpoint(x) == expected and x.topic_type == 'sensor_msgs/msg/JointState' for x in subscribers) != 1:
            issues.append('没有匹配到唯一官方关节命令订阅者')
        for topic in CONTROL_TOPICS:
            others = [endpoint(x) for x in self.node.get_publishers_info_by_topic(topic) if endpoint(x) != self.name]
            if others:
                issues.append(f'{topic} 存在其他控制源：{others}')
        services = dict(self.node.get_service_names_and_types())
        for topic, typ in (('/control_enable', 'std_srvs/srv/SetBool'),
                           ('/enable_agx_arm', 'std_srvs/srv/SetBool'),
                           ('/emergency_stop', 'std_srvs/srv/Empty')):
            if services.get(topic) != [typ]:
                issues.append(f'{topic} 缺失或类型不匹配')
        return issues

    def health_problem(self, require_enabled=True, allow_mode_transition=False):
        now = time.monotonic()
        self.update_parameters()
        issues = self.core.parameter_issues(self.parameters, self.profile)
        if self.parameters.get('fast_mode') is not False:
            issues.append('要求 fast_mode=false；本程序使用普通位置模式')
        if now - self.param_received > 2:
            issues.append('驱动参数未收到或查询已过期')
        if require_enabled:
            issues += self.core.health_issues(self.store, 'gripper', now, self.ros_ns(),
                                            allow_mode_transition=allow_mode_transition)
        else:
            # Same fault checks, but inspection/prepare may observe disabled motors.
            try:
                arm = self.store.fresh_diagnostic('arm', 'arm', now, self.ros_ns()).values
                if (json.loads(arm.get('err_status', 'null')) != 0 or
                    json.loads(arm.get('arm_status', 'null')) != 0 or
                    json.loads(arm.get('ctrl_mode', 'null')) not in ((0, 1, 2) if allow_mode_transition else (0, 1)) or
                    json.loads(arm.get('teach_status', 'null')) not in (0, 2, 6)):
                    issues.append('机械臂故障或处于活动示教/非待机/CAN 模式')
                for topic, names, faults in (
                    ('motor', NAMES[:6], self.core.MOTOR_FAULTS),
                    ('gripper', ('gripper',), self.core.GRIPPER_FAULTS)):
                    for name in names:
                        diag = self.store.fresh_diagnostic(topic, name, now, self.ros_ns())
                        if any(self.core.boolean(diag.values.get(f)) is not False for f in faults):
                            issues.append(f'{name} 故障标志非正常或未知')
            except (self.core.ToolError, ValueError, TypeError) as e:
                issues.append(str(e))
        return '; '.join(issues)

    def wait_ready(self, enabled=False, timeout=8, graph=True, stationary=False, validate_limits=True,
                   allow_mode_transition=False, require_target_reached=True):
        deadline = time.monotonic() + timeout
        last = ''
        anchor = None
        still_since = None
        previous_stamp = None
        while time.monotonic() < deadline:
            self.spin(0.01)
            try:
                measured = self.measured(validate_limits=validate_limits)
                last = self.health_problem(enabled, allow_mode_transition=allow_mode_transition)
                graph_problems = self.graph_issues() if graph else []
                if graph_problems:
                    last += '; ' + '; '.join(graph_problems)
                if not last:
                    if not stationary:
                        return measured
                    motion = self.store.diagnostics.get('arm', {}).get('arm')
                    ended_teach = (allow_mode_transition and motion is not None and
                                   motion.values.get('ctrl_mode') == '2' and
                                   motion.values.get('teach_status') in ('0', '2', '6'))
                    if motion is None or (require_target_reached and not ended_teach and
                                          motion.values.get('motion_status') != '0'):
                        last = '首次接管要求 motion_status=0，等待机械臂停止'
                        anchor, still_since = None, None
                        continue
                    stamp = self.store.joint.stamp_ns
                    if not require_target_reached and previous_stamp is not None:
                        if stamp == previous_stamp:
                            last = '等待新的关节和夹爪反馈'
                            continue
                        if not 0 < stamp - previous_stamp <= 200_000_000:
                            anchor = None
                    previous_stamp = stamp
                    sample_time = time.monotonic() if require_target_reached else stamp / 1e9
                    if anchor is None or any(abs(measured[n] - anchor[n]) >
                            (0.0005 if n == 'gripper' else math.radians(0.05)) for n in NAMES):
                        anchor = dict(measured)
                        still_since = sample_time
                    elif sample_time - still_since >= 0.25:
                        return measured
                    last = '等待 0.25 秒稳定的静止反馈'
                else:
                    anchor, still_since = None, None
            except Exception as e:
                last = str(e)
                anchor, still_since = None, None
        graph_detail = '; '.join(self.graph_issues())
        nodes = self.node.get_node_names_and_namespaces()
        raise RuntimeError('预检超时：' + last + ('；ROS 图：' + graph_detail if graph_detail else '') +
                           '；发现节点=' + repr(nodes) +
                           '。无反馈时先运行 piper_tools/start_driver.sh，并核对两个终端的 ROS_DOMAIN_ID')

    def call(self, topic, value=None, timeout=7):
        client = self.clients[topic]
        end = time.monotonic() + timeout
        while not client.service_is_ready() and time.monotonic() < end:
            self.spin(0.02)
        if not client.service_is_ready():
            raise RuntimeError(f'{topic} 服务不可用')
        request = self.Empty.Request() if value is None else self.SetBool.Request(data=value)
        future = client.call_async(request)
        while not future.done() and time.monotonic() < end:
            self.spin(0.01)
        if not future.done():
            future.cancel()
            raise RuntimeError(f'{topic} 响应超时；结果未知')
        result = future.result()
        if value is not None and (result is None or not result.success):
            raise RuntimeError(f'{topic} 失败：{getattr(result, "message", "no response")}')
        return getattr(result, 'message', 'response received (not proof of physical stop)')

    def message(self, target, force):
        positions_checked(target, self.limits)
        msg = self.JointState()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.name = list(NAMES)
        msg.position = [float(target[n]) for n in NAMES]
        msg.effort = [0.0] * 6 + [force]
        return msg

    def publish(self, target, force=1.0):
        if self.publisher is None:
            raise RuntimeError('只读实例不能发布运动命令')
        self.publisher.publish(self.message(target, force))

    def best_effort_stop(self):
        # Driver's /emergency_stop holds current SDK position; it is NOT a
        # certified hardware stop and may fail if CAN/driver is unavailable.
        futures = []
        if not self.rclpy.ok():
            return futures
        for topic, request in (('/emergency_stop', self.Empty.Request()),
                               ('/control_enable', self.SetBool.Request(data=False))):
            client = self.clients[topic]
            if client.service_is_ready():
                futures.append((topic, client.call_async(request)))
        return futures

    def drain(self, seconds=0.2):
        end = time.monotonic() + seconds
        while self.rclpy.ok() and time.monotonic() < end:
            self.spin(0.005)

    def snapshot(self):
        values = self.measured(validate_limits=False)
        return {'positions': values,
                'outside_limits': [n for n in NAMES if not self.limits[n][0] <= values[n] <= self.limits[n][1]],
                'parameters': self.parameters,
                'graph_issues': self.graph_issues(), 'health_problem': self.health_problem(True),
                'diagnostics': {key: {n: {'level': d.level, 'values': dict(d.values)}
                                     for n, d in entries.items()}
                                for key, entries in self.store.diagnostics.items()}}

    def close(self):
        self.node.destroy_node()
        self.rclpy.try_shutdown()
