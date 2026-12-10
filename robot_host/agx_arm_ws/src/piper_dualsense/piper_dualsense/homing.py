"""Explicit pre-record zero pose through the audited ordinary move_j interface."""
import os
import fcntl
import math
import signal
import subprocess
import sys
import time
import uuid

from .core import NAMES


class ZeroPoseCheck:
    def __init__(self, tolerance_deg=0.25, settle_s=0.5):
        self.tolerance = math.radians(tolerance_deg)
        self.settle_s = settle_s
        self.since = None
        self.previous_stamp = None

    def update(self, positions, stamp, now, stationary):
        error = max(abs(positions[n]) for n in NAMES[:6])
        if not all(math.isfinite(positions[n]) for n in NAMES[:6]) or error > self.tolerance or not stationary:
            self.since = None
        elif stamp != self.previous_stamp:
            if self.since is None:
                self.since = now
            elif now - self.since >= self.settle_s:
                self.previous_stamp = stamp
                return True
        self.previous_stamp = stamp
        return False


def home_before_recording(timeout=90.0, alive_check=lambda: None, report=lambda **kw: None, lock_fd=None):
    """Send all six zero targets once via /control/move_j; no gripper command.

    Requires explicit run --execute --record and an already prepared arm. Uses
    the same independent heartbeat watchdog as teleop. The explicit move_j
    callback selects ordinary position mode, even if a prior stop used move_js;
    /move_home itself would inherit that earlier mode on this driver.
    """
    from std_msgs.msg import String
    from .cli import DEFAULT_LOGS
    from .host import HostRos
    from .lease import Lease, packet
    from .watchdog import HEARTBEAT, ACK

    DEFAULT_LOGS.mkdir(parents=True, exist_ok=True)
    lock = os.fdopen(os.dup(lock_fd), 'a') if lock_fd is not None else (DEFAULT_LOGS / '.control.lock').open('a')
    host, watchdog, heartbeat = None, None, None
    sent, succeeded, engaged, gate_opened = False, False, False, False
    seq = 0
    session = 'home_' + uuid.uuid4().hex
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('其他操作程序持有控制锁，未发送回零命令') from None
        alive_check()
        host = HostRos('piper_capture_home', command=False)
        home_publisher = host.node.create_publisher(host.JointState, '/control/move_j', host.qos)
        heartbeat = host.node.create_publisher(String, HEARTBEAT, host.qos)
        lease = Lease(session)
        host.node.create_subscription(String, ACK,
            lambda msg: lease.accept(msg.data, time.monotonic()), host.qos)
        watchdog = subprocess.Popen([sys.executable, '-m', 'piper_dualsense',
            'watchdog', '--session', session], start_new_session=True)

        def pump():
            nonlocal seq
            alive_check()
            if watchdog.poll() is not None:
                raise RuntimeError('回零看门狗退出')
            # Service feedback, ACKs and parameter replies between 25 Hz heartbeats.
            end = time.monotonic() + .04
            while time.monotonic() < end:
                host.spin(.005)
            host.update_parameters()
            seq += 1
            heartbeat.publish(String(data=packet(session, seq, engaged=engaged)))

        deadline = time.monotonic() + 5
        while not lease.fresh(time.monotonic()):
            pump()
            if time.monotonic() > deadline:
                raise RuntimeError('回零看门狗未就绪；未发送回零命令')
        if lease.payload.get('healthy') is not True:
            raise RuntimeError('回零看门狗报告异常')
        # Watchdog discovery can take longer than the driver parameter cache lifetime.
        before = host.wait_ready(enabled=True, stationary=True)
        subscribers = host.node.get_subscriptions_info_by_topic('/control/move_j')
        from .host import endpoint
        if sum(endpoint(s) == host.profile['driver_node'] and s.topic_type == 'sensor_msgs/msg/JointState'
               for s in subscribers) != 1:
            raise RuntimeError('没有唯一官方 /control/move_j 订阅者；未发送回零命令')
        host.call('/control_enable', True)
        gate_opened = True
        problem = host.health_problem(True) or '; '.join(host.graph_issues())
        if problem:
            raise RuntimeError('回零前预检失败：' + problem)
        report(status='homing', command_topic='/control/move_j', target_rad=[0.0] * 6,
               tolerance_deg=0.25, settle_s=0.5, timeout_s=timeout, gripper='unchanged',
               before=before, command_wall_ns=time.time_ns())
        print('采集前回零：普通位置接口 /control/move_j，六轴目标 0 rad；不发送夹爪命令。', flush=True)
        pump()
        if not lease.fresh(time.monotonic()) or lease.payload.get('healthy') is not True:
            raise RuntimeError('回零前看门狗响应异常；未发送回零命令')
        engaged = True
        seq += 1
        heartbeat.publish(String(data=packet(session, seq, engaged=True)))
        message = host.JointState()
        message.header.stamp = host.node.get_clock().now().to_msg()
        message.name = list(NAMES[:6])
        message.position = [0.0] * 6
        sent = True
        home_publisher.publish(message)
        check = ZeroPoseCheck()
        deadline = time.monotonic() + timeout
        next_graph_check = time.monotonic()
        while time.monotonic() < deadline:
            pump()
            if not lease.fresh(time.monotonic()):
                raise RuntimeError('回零中未及时收到看门狗响应')
            if lease.payload.get('healthy') is not True:
                raise RuntimeError('回零看门狗已触发停止，请检查其 ROS 日志')
            problem = host.health_problem(True)
            if not problem and time.monotonic() >= next_graph_check:
                problem = '; '.join(host.graph_issues())
                next_graph_check = time.monotonic() + .2
            if problem:
                raise RuntimeError('回零中反馈/诊断异常：' + problem)
            measured = host.measured()
            motion = host.store.diagnostics.get('arm', {}).get('arm')
            stationary = motion is not None and motion.values.get('motion_status') == '0'
            reached = check.update(measured, host.store.joint.stamp_ns, time.monotonic(), stationary)
            if reached:
                host.call('/control_enable', False)
                gate_opened = False
                succeeded = True
                report(status='reached', after=measured, reached_wall_ns=time.time_ns(),
                       feedback_stamp_ns=host.store.joint.stamp_ns,
                       max_joint_error_deg=max(abs(math.degrees(measured[n])) for n in NAMES[:6]))
                print('六轴回零已由新鲜反馈确认，并稳定 0.5 秒；现在开始正式录制。', flush=True)
                return measured
        raise RuntimeError(f'回零 {timeout:g} 秒内未确认到位；不开始录制')
    except BaseException as exc:
        report(status='failed', error=f'{type(exc).__name__}: {exc}', command_sent=sent)
        raise
    finally:
        try:
            if host is not None:
                try:
                    if (sent or gate_opened) and not succeeded:
                        host.best_effort_stop()
                        host.drain()
                    if heartbeat is not None:
                        seq += 1
                        heartbeat.publish(String(data=packet(session, seq, engaged=False)))
                        host.drain(0.1)
                finally:
                    host.close()
        finally:
            try:
                if watchdog is not None and watchdog.poll() is None:
                    watchdog.send_signal(signal.SIGINT)
                    try:
                        watchdog.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        watchdog.kill()
                        watchdog.wait(timeout=2)
            finally:
                lock.close()
