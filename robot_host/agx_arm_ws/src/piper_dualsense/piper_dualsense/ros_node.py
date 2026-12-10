"""Hardware input + audited ROS transport, preview unless explicitly executed."""
import json
import time

from .core import AXES, BUTTONS, Controller
from .host import HostRos, endpoint
from .lease import Lease, packet
from .linux_input import DualSense
from .watchdog import HEARTBEAT, ACK


def run(args, config, log):
    from sensor_msgs.msg import Joy
    from std_msgs.msg import String

    if args.execute and not args.session:
        raise ValueError('真机模式必须通过 scripts/start.sh --execute 启动独立看门狗')
    pad_device = DualSense(args.device, grab=args.execute)
    host = None
    engaged_once = False
    faulted = False
    lease = Lease(args.session or 'preview')
    seq = 0
    heartbeat_pub = None
    StringType = String
    try:
        host = HostRos(command=args.execute)
        preview = host.node.create_publisher(host.JointState, '/piper/dualsense/preview', host.qos)
        joy_pub = host.node.create_publisher(Joy, '/piper/dualsense/joy', host.qos)
        heartbeat_pub = host.node.create_publisher(String, HEARTBEAT, host.qos) if args.execute else None
        if args.execute:
            host.node.create_subscription(String, ACK,
                lambda msg: lease.accept(msg.data, time.monotonic()), host.qos)
        measured = host.wait_ready(enabled=args.execute, stationary=True)
        if args.execute:
            deadline = time.monotonic() + 5
            while not lease.fresh(time.monotonic()) and time.monotonic() < deadline:
                host.spin(0.01)
            if not lease.fresh(time.monotonic()):
                raise RuntimeError('没有独立看门狗响应；未发送运动命令')
        controller = Controller(host.limits, config)
        print(('真机模式' if args.execute else '预览模式：不创建运动发布者') +
              '。Options 解锁 → 输入居中按住 L1 → 操作；R1 精调；○/PS 软件停止。', flush=True)
        print(f'速度倍率 {getattr(args, "speed_scale", 1.0):g}×；关节上限 {config.joint_speed_deg_s:g}°/s；'
              f'夹爪上限 {config.gripper_speed_m_s * 1000:g} mm/s。', flush=True)
        log.write('start', execute=args.execute, config=vars(config), snapshot=host.snapshot(), device=pad_device.path,
                  speed_scale=getattr(args, 'speed_scale', 1.0),
                  capture_episode=getattr(args, 'capture_episode', None))
        last = time.monotonic()
        next_tick = last + 1 / config.rate_hz
        last_graph = 0.0
        graph_problem = ''
        previous_display = None
        while host.rclpy.ok():
            delay = next_tick - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            now = time.monotonic()
            dt = now - last
            last = now
            next_tick = now + 1 / config.rate_hz
            # Enough ready callbacks for 200 Hz joint feedback plus diagnostics.
            for _ in range(12):
                host.spin()
            pad = pad_device.sample()
            if now - last_graph >= 0.2:
                problems = host.graph_issues()
                if args.execute:
                    infos = host.node.get_publishers_info_by_topic(ACK)
                    if len(infos) != 1 or endpoint(infos[0]) != '/piper_dualsense_watchdog':
                        problems.append('看门狗反馈源缺失/重复')
                graph_problem = '; '.join(problems)
                last_graph = now
            problem = graph_problem or host.health_problem(require_enabled=args.execute)
            try:
                measured = host.measured()
            except Exception as e:
                measured = None
                problem = str(e)
            if args.execute and (not lease.fresh(time.monotonic()) or lease.payload.get('healthy') is not True):
                problem = '独立看门狗响应过期或已触发停止'
            previous_state = controller.state
            output = controller.tick(pad, measured, dt, problem)
            if args.execute and previous_state == 'DISARMED' and output.state == 'READY':
                # A prior stop/watchdog/exit closes the driver's runtime gate;
                # its declared parameter does NOT reflect that runtime state.
                # Reopen only on an intentional, neutral Options press, after
                # all health/graph checks, and before any target publication.
                response = host.call('/control_enable', True, timeout=1.0)
                if host.graph_issues() or host.health_problem(True):
                    raise RuntimeError('打开控制门后预检失效；没有发送目标')
                log.write('gate_opened', execute=True, response=response)
                print('控制门已打开并确认。居中按住 L1，再推摇杆。', flush=True)
                # The service handshake is outside the moving control interval.
                last = time.monotonic()
                next_tick = last + 1 / config.rate_hz
            engaged_once |= output.state in ('READY', 'ACTIVE')
            joy = Joy()
            joy.header.stamp = host.node.get_clock().now().to_msg()
            joy.axes = [float(pad.axes[n]) for n in AXES]
            joy.buttons = [int(n in pad.buttons) for n in BUTTONS]
            joy_pub.publish(joy)
            published = False
            if output.stop:
                faulted = True
                if args.execute:
                    host.best_effort_stop()
            elif output.target is not None:
                if args.execute:
                    host.publish(output.target, config.force_n)
                    published = True
                else:
                    preview.publish(host.message(output.target, config.force_n))
            if heartbeat_pub is not None and host.rclpy.ok():
                seq += 1
                heartbeat_pub.publish(String(data=packet(args.session, seq,
                    engaged=output.state in ('READY', 'ACTIVE'))))
            log.write('tick', execute=args.execute, state=output.state, reason=output.reason,
                      dt_s=dt, axes=pad.axes, buttons=sorted(pad.buttons), measured=measured,
                      target=output.target, published=published, limited=output.limited,
                      source_stamp_ns=host.store.joint.stamp_ns if host.store.joint else None)
            display = (output.state, output.reason, output.limited)
            if display != previous_display:
                print(f'{output.state}: {output.reason} 限幅={output.limited}', flush=True)
                previous_display = display
            if output.stop:
                break
            if args.seconds and log.elapsed() >= args.seconds:
                break
    except KeyboardInterrupt:
        log.write('interrupt', execute=args.execute)
    except BaseException as e:
        faulted = True
        log.write('error', execute=args.execute, error=f'{type(e).__name__}: {e}')
        raise
    finally:
        if host is not None:
            if args.execute and (engaged_once or faulted):
                # Also stop on unplug, exception, Ctrl-C and normal timed exit.
                host.best_effort_stop()
                host.drain(0.25)
            if heartbeat_pub is not None:
                seq += 1
                heartbeat_pub.publish(StringType(data=packet(args.session, seq, engaged=False)))
                host.drain(0.1)
            host.close()
        pad_device.close()
        log.write('end', execute=args.execute, faulted=faulted, engaged=engaged_once)
    return 4 if faulted else 0
