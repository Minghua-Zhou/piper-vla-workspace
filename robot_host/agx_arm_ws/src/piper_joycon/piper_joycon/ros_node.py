"""HostROS transport, true raw-HID freshness, preview, and clutched Cartesian IK."""
import os
import math
import time
from piper_dualsense.host import HostRos, endpoint
from piper_dualsense.lease import Lease, packet

from .core import Controller
from .hid_input import JoyConInput
from .kinematics import PiperKinematics
from .takeover import prepare_can_control
from .watchdog import ACK, HEARTBEAT, NAME


def run(args, config, log):
    from sensor_msgs.msg import Joy
    from std_msgs.msg import String
    from geometry_msgs.msg import PoseStamped

    device = JoyConInput(args.device, input_timeout_s=config.input_timeout_s)
    host = None
    heartbeat = None
    engaged = False
    seq = 0
    faulted = False
    lease = Lease(args.session or 'preview')
    try:
        print('静置右 Joy-Con，松开按键和摇杆，自动测量 2 秒 IMU 零偏……', flush=True)
        device.wait_calibrated()
        host = HostRos(name='piper_joycon', command=args.execute)
        model = PiperKinematics(host.limits, args.tcp_offset)
        controller = Controller(model, host.limits, config)
        driver_tcp = [None]
        def receive_tcp(msg):
            values = [msg.pose.position.x, msg.pose.position.y, msg.pose.position.z,
                      msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w]
            if all(math.isfinite(v) for v in values):
                driver_tcp[0] = dict(received_monotonic=time.monotonic(),
                    stamp_ns=msg.header.stamp.sec*10**9+msg.header.stamp.nanosec,
                    frame_id=msg.header.frame_id, position_m=values[:3], orientation_xyzw=values[3:])
        # Optional diagnostic feedback; no new motion interface and no claim
        # that the driver's TCP offset matches our gripper model reference.
        host.node.create_subscription(PoseStamped, '/feedback/tcp_pose', receive_tcp, host.qos)
        preview = host.node.create_publisher(host.JointState, '/piper/joycon/preview', host.qos)
        joy_pub = host.node.create_publisher(Joy, '/piper/joycon/joy', host.qos)
        status_pub = host.node.create_publisher(String, '/piper/joycon/state', host.qos)
        if args.execute:
            if not args.session:
                raise ValueError('执行模式要求 Python supervisor 和独立看门狗')
            heartbeat = host.node.create_publisher(String, HEARTBEAT, host.qos)
            host.node.create_subscription(String, ACK, lambda msg: lease.accept(msg.data, time.monotonic()), host.qos)

        def handshake_heartbeat():
            nonlocal seq
            if engaged:
                if os.getppid() != args.supervisor_pid:
                    raise RuntimeError('接管期间 supervisor 已退出')
                if not lease.fresh(time.monotonic()) or lease.payload.get('healthy') is not True:
                    raise RuntimeError('接管期间独立看门狗响应失效')
            seq += 1
            heartbeat.publish(String(data=packet(args.session, seq, engaged=engaged)))

        def arm_takeover():
            nonlocal engaged
            infos = host.node.get_publishers_info_by_topic(ACK)
            if len(infos) != 1 or endpoint(infos[0]) != '/'+NAME:
                raise RuntimeError('接管要求唯一独立看门狗响应源')
            if not lease.fresh(time.monotonic()) or lease.payload.get('healthy') is not True:
                raise RuntimeError('接管前未收到健康的独立看门狗响应')
            if os.getppid() != args.supervisor_pid:
                raise RuntimeError('接管前 supervisor 已退出')
            engaged = True
            handshake_heartbeat()

        if args.execute:
            # A temporary ROS timer keeps the independent lease live while
            # readiness/service waits spin ROS. A blocked/dead loop still stops
            # spinning, so this does not create a background lease refresher.
            timer = host.node.create_timer(.04, handshake_heartbeat)
            try:
                measured = prepare_can_control(host, config.force_n, log, arm_takeover)
                # A successful handover has closed the gate. Disarm until +
                # so printing startup help cannot expire a motion lease while
                # no user operation is engaged. Failed handovers stay armed
                # and are stopped by the normal finally/watchdog path.
                engaged = False
                handshake_heartbeat()
                host.drain(.05)
            finally:
                host.node.destroy_timer(timer)
        else:
            measured = host.wait_ready(enabled=False, stationary=True)
        # The above preflight may take seconds. Drain rather than replay old HID.
        device.poll()
        if args.execute:
            deadline = time.monotonic()+5
            while not lease.fresh(time.monotonic()) and time.monotonic() < deadline:
                host.spin(.01)
            if not lease.fresh(time.monotonic()) or lease.payload.get('healthy') is not True:
                raise RuntimeError('没有健康的独立看门狗响应，没有发送目标')
        mode = '真机' if args.execute else '预览'
        print(f'{mode}就绪。按 + 解锁，ZR 配合摇杆和体感，单击 A 切换夹爪开合，HOME 急停。', flush=True)
        log.write('start', execute=args.execute, config=vars(config), device=device.info,
                  tcp_offset_m=args.tcp_offset, snapshot=host.snapshot(),
                  capture_episode=getattr(args, 'capture_episode', None))
        start = last = time.monotonic()
        next_tick = last+1/config.rate_hz
        last_graph = 0.
        graph_problem = ''
        previous_display = None
        while host.rclpy.ok():
            delay = next_tick-time.monotonic()
            if delay > 0:
                time.sleep(delay)
            now = time.monotonic()
            dt, last = now-last, now
            next_tick = now+1/config.rate_hz
            for _ in range(12):
                host.spin()
            if now-last_graph >= .2:
                problems = host.graph_issues()
                if args.execute:
                    infos = host.node.get_publishers_info_by_topic(ACK)
                    if len(infos) != 1 or endpoint(infos[0]) != '/'+NAME:
                        problems.append('看门狗响应源缺失或重复')
                graph_problem, last_graph = '; '.join(problems), now
            problem = graph_problem or host.health_problem(require_enabled=args.execute)
            try:
                measured = host.measured()
            except Exception as e:
                measured, problem = None, str(e)
            if args.execute and (not lease.fresh(time.monotonic()) or lease.payload.get('healthy') is not True):
                problem = '独立看门狗响应失效'
            if args.execute and getattr(args, 'supervisor_pid', None) is not None and os.getppid() != args.supervisor_pid:
                problem = 'supervisor 已退出，停止孤立控制进程'
            # Take the newest immutable HID snapshot after ROS graph/health
            # queries, so their duration cannot age an already superseded one.
            frame = device.poll()
            control_now = time.monotonic()
            previous_state = controller.state
            out = controller.tick(frame, measured, dt, control_now, problem)
            # Protect service handshakes as well as moving control intervals.
            engaged |= args.execute and out.state in ('READY', 'ACTIVE')
            if heartbeat is not None:
                seq += 1
                heartbeat.publish(String(data=packet(args.session, seq, engaged=engaged)))
            if args.execute and previous_state == 'LOCKED' and out.state == 'READY':
                timer = host.node.create_timer(.04, handshake_heartbeat)
                try:
                    handshake_heartbeat()
                    host.call('/control_enable', True, timeout=1.)
                    host.wait_ready(enabled=True, stationary=True, require_target_reached=False, timeout=3.)
                finally:
                    host.node.destroy_timer(timer)
                device.poll()
                last = time.monotonic()
                next_tick = last+1/config.rate_hz
                log.write('gate_opened', execute=True)
            if args.execute and out.close_gate:
                host.best_effort_stop()
                log.write('stop_requested', reason=out.reason, physical_stop_verified=False)
            if out.target is not None:
                preview.publish(host.message(out.target, config.force_n))
                if args.execute:
                    host.publish(out.target, config.force_n)
            if frame:
                joy = Joy()
                joy.header.stamp = host.node.get_clock().now().to_msg()
                joy.axes = list(frame.stick)+list(frame.orientation)
                order = ('plus', 'zr', 'r', 'stick', 'a', 'y', 'b', 'home', 'x', 'sr', 'sl')
                joy.buttons = [int(b in frame.buttons) for b in order]
                joy_pub.publish(joy)
            status_pub.publish(String(data=out.state+': '+out.reason))
            # Routine clutch and idle transitions are already recorded in the tick log.
            message = out.reason
            if message in ('按 + 解锁', '输入松开，保持；ZR 联合摇杆/体感，X/B 固定 X 前后',
                           '体感接管缓冲：以当前握姿归零', 'ZR 已接管：推杆控制平移，主动转柄才控制朝向'):
                message = ''
            if message and message != previous_display:
                print(message, flush=True)
            previous_display = message
            log.write('tick', execute=args.execute, state=out.state, reason=out.reason,
                      input_seq=frame.seq if frame else None,
                      input_stamp=frame.stamp if frame else None,
                      raw_gap_count=getattr(frame, 'gap_count', None),
                      control_monotonic=control_now,
                      input_age_s=control_now-frame.stamp if frame else None,
                      input_paused=controller.input_paused,
                      stick=list(frame.stick) if frame else None,
                      orientation_xyzw=list(frame.orientation) if frame else None,
                      raw_report_hex=getattr(frame, 'raw_report_hex', None),
                      cartesian=controller.diagnostics,
                      driver_tcp=driver_tcp[0],
                      buttons=sorted(frame.buttons) if frame else [], measured=measured,
                      target=out.target, published=args.execute and out.target is not None, dt_s=dt)
            if out.stop:
                faulted = True
                break
            if args.seconds and now-start >= args.seconds:
                break
    except KeyboardInterrupt:
        log.write('interrupted', execute=args.execute)
        raise
    except BaseException as e:
        faulted = True
        log.write('error', execute=args.execute, error=f'{type(e).__name__}: {e}')
        raise
    finally:
        if host is not None:
            if args.execute and engaged:
                host.best_effort_stop()
                host.drain(.25)
                log.write('stop_requested', reason='run exit', physical_stop_verified=False)
            if heartbeat is not None:
                seq += 1
                heartbeat.publish(String(data=packet(args.session, seq, engaged=False)))
                host.drain(.1)
            host.close()
        device.close()
        log.write('end', execute=args.execute, faulted=faulted, hardware_motion_verified=False)
    return 4 if faulted else 0
