"""Independent ROS process: stop and close the gate if the control lease expires."""
import json
import time

from .lease import Lease, packet

HEARTBEAT = '/piper/dualsense/heartbeat'
ACK = '/piper/dualsense/watchdog'


def run(session):
    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
    from rclpy.signals import SignalHandlerOptions
    from std_msgs.msg import String
    from std_srvs.srv import Empty, SetBool

    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node('piper_dualsense_watchdog')
    qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.VOLATILE)
    lease = Lease(session)
    pub = node.create_publisher(String, ACK, qos)
    engaged = False
    faulted = False
    futures = []
    stop_client = node.create_client(Empty, '/emergency_stop')
    gate_client = node.create_client(SetBool, '/control_enable')
    seq = 0

    def stop(reason):
        nonlocal faulted
        if faulted:
            return
        faulted = True
        node.get_logger().error(reason + '；请求软件保持和关闭控制门。需要现场检查。')
        if stop_client.service_is_ready():
            futures.append(stop_client.call_async(Empty.Request()))
        if gate_client.service_is_ready():
            futures.append(gate_client.call_async(SetBool.Request(data=False)))

    def receive(msg):
        nonlocal engaged
        if lease.accept(msg.data, time.monotonic()):
            if type(lease.payload.get('engaged')) is not bool:
                stop('心跳字段无效')
                return
            engaged = lease.payload['engaged']

    node.create_subscription(String, HEARTBEAT, receive, qos)
    last_pub = 0.0
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.01)
            now = time.monotonic()
            if engaged and not lease.fresh(now):
                stop('遥操作进程心跳超过 0.3 秒未更新')
            if now - last_pub >= 0.04:
                seq += 1
                pub.publish(String(data=packet(session, seq, healthy=not faulted, engaged=engaged)))
                last_pub = now
    except KeyboardInterrupt:
        if engaged:
            stop('看门狗被终止')
    finally:
        if engaged:
            stop('看门狗退出')
        end = time.monotonic() + 0.25
        while rclpy.ok() and time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.01)
        node.destroy_node()
        rclpy.try_shutdown()
    return 4 if faulted else 0
