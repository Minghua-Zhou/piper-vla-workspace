"""Independent process, using the existing audited lease format and stop APIs."""
import os
import time
from piper_dualsense.lease import Lease, packet

HEARTBEAT = '/piper/joycon/heartbeat'
ACK = '/piper/joycon/watchdog'
NAME = 'piper_joycon_watchdog'


def run(session, supervisor_pid=None):
    import rclpy
    from rclpy.signals import SignalHandlerOptions
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
    from std_msgs.msg import String
    from std_srvs.srv import Empty, SetBool

    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node(NAME)
    qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE)
    lease = Lease(session)
    pub = node.create_publisher(String, ACK, qos)
    stop_client = node.create_client(Empty, '/emergency_stop')
    gate_client = node.create_client(SetBool, '/control_enable')
    engaged, faulted, sequence = False, False, 0
    futures = []

    def stop(reason):
        nonlocal faulted
        if faulted:
            return
        faulted = True
        node.get_logger().error(reason+'；请求当前位置保持并关闭控制门')
        if stop_client.service_is_ready():
            futures.append(stop_client.call_async(Empty.Request()))
        if gate_client.service_is_ready():
            futures.append(gate_client.call_async(SetBool.Request(data=False)))

    def receive(msg):
        nonlocal engaged
        if lease.accept(msg.data, time.monotonic()):
            if type(lease.payload.get('engaged')) is not bool:
                stop('心跳字段无效')
            else:
                engaged = lease.payload['engaged']

    node.create_subscription(String, HEARTBEAT, receive, qos)
    last_pub = 0.
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=.01)
            now = time.monotonic()
            if supervisor_pid is not None and os.getppid() != supervisor_pid:
                if engaged:
                    stop('supervisor 已退出')
                break
            if engaged and not lease.fresh(now):
                stop('Joy-Con 控制进程心跳超过 0.3 秒未更新')
            if now-last_pub >= .04:
                sequence += 1
                pub.publish(String(data=packet(session, sequence, healthy=not faulted)))
                last_pub = now
    except KeyboardInterrupt:
        if engaged:
            stop('看门狗被终止')
    finally:
        if engaged:
            stop('看门狗退出')
        deadline = time.monotonic()+.25
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.01)
        node.destroy_node()
        rclpy.try_shutdown()
    return 4 if faulted else 0
