"""ROS 2 hardware adapter for official LeRobot remote rollout."""
from dataclasses import dataclass
import math
import signal
import subprocess
import time
import uuid

from lerobot.robots import Robot, RobotConfig

from piper_capture.common import STATE_NAMES, STREAMS, enhance_wrist_rgb, stamp_ns
from piper_dualsense.core import Config
from piper_dualsense.host import HostRos
from piper_dualsense.lease import Lease, packet
from piper_dualsense.watchdog import ACK, HEARTBEAT
from piper_joycon.supervisor import acquire_lock

PERIOD = 1 / 15


@RobotConfig.register_subclass('piper_ros')
@dataclass(kw_only=True)
class PiperRosConfig(RobotConfig):
    pass


class PiperRos(Robot):
    config_class = PiperRosConfig
    name = 'piper_ros'
    supports_position_hold = True

    def __init__(self, config):
        super().__init__(config)
        self.host = self.lock = self.watchdog = None
        self.images = {}
        self.last_action = self.last_time = None
        self.engaged = self.faulted = False
        self.safety = Config()
        self.seq = 0
        self.next_graph_check = 0.0

    @property
    def observation_features(self):
        return self.action_features | {'global': (480, 640, 3), 'wrist': (480, 640, 3)}

    @property
    def action_features(self):
        return {name + '.pos': float for name in STATE_NAMES}

    @property
    def is_connected(self):
        return self.host is not None

    @property
    def is_calibrated(self):
        return True  # Driver feedback is already in rad/m.

    def calibrate(self):
        pass

    def configure(self):
        pass

    def connect(self, calibrate=True):
        from sensor_msgs.msg import Image
        from std_msgs.msg import String
        from std_srvs.srv import Empty
        from rclpy.qos import qos_profile_sensor_data
        from cv_bridge import CvBridge

        if self.is_connected:
            raise RuntimeError('PiPER already connected')
        self.lock = acquire_lock()
        try:
            self.host = HostRos(name='piper_rtc_client', command=True)
            self.lease = Lease(uuid.uuid4().hex)
            self.bridge = CvBridge()
            self.heartbeat = self.host.node.create_publisher(String, HEARTBEAT, self.host.qos)
            self.host.node.create_subscription(
                String, ACK, lambda msg: self.lease.accept(msg.data, time.monotonic()), self.host.qos
            )
            for cam in ('global', 'wrist'):

                def receive(msg, name=cam):
                    if name not in self.images or stamp_ns(msg) > stamp_ns(self.images[name]):
                        self.images[name] = msg

                self.host.node.create_subscription(
                    Image, STREAMS[cam + '_rgb'], receive, qos_profile_sensor_data
                )

            def emergency_stop(_request, response):
                self._stop()
                return response

            self.host.node.create_service(Empty, '/piper/rtc/stop', emergency_stop)
            self.watchdog = subprocess.Popen(
                [
                    '/usr/bin/python3',
                    '-m',
                    'piper_dualsense',
                    'watchdog',
                    '--session',
                    self.lease.session,
                ],
                start_new_session=True,
            )
            self.host.wait_ready(enabled=True, stationary=True)
            deadline = time.monotonic() + 5
            while (
                not self.lease.fresh(time.monotonic()) or len(self.images) < 2
            ) and time.monotonic() < deadline:
                self.host.spin(0.01)
            self._snapshot()
        except BaseException:
            self.disconnect()
            raise

    def _stop(self):
        self.faulted = True
        if self.host is not None:
            self.host.best_effort_stop()

    def _snapshot(self):
        host = self.host
        if host is None or self.faulted:
            raise RuntimeError('PiPER disconnected or stop latched')
        # Drain the 200 Hz feedback and camera callbacks between rollout ticks.
        for _ in range(64):
            host.spin()
        now = time.monotonic()
        if (
            self.faulted
            or self.watchdog.poll() is not None
            or not self.lease.fresh(now)
            or self.lease.payload.get('healthy') is not True
        ):
            raise RuntimeError('PiPER stop or watchdog fault')
        if now >= self.next_graph_check:
            self.next_graph_check = now + 0.25
            if problems := host.graph_issues():
                raise RuntimeError(str(problems))
        problem = host.health_problem(True)
        if problem:
            raise RuntimeError(problem)
        measured = host.measured()
        stamps = [host.store.joint.stamp_ns]
        for cam in ('global', 'wrist'):
            msg = self.images.get(cam)
            if msg is None or (msg.width, msg.height) != (640, 480):
                raise ValueError('Missing or incorrect RGB geometry for ' + cam)
            stamps.append(stamp_ns(msg))
        ros_now = host.ros_ns()
        if (
            min(stamps) < ros_now - 150_000_000
            or max(stamps) > ros_now
            or max(stamps) - min(stamps) > 50_000_000
        ):
            raise RuntimeError('Stale or unsynchronized PiPER feedback/images')
        return measured

    def get_observation(self):
        try:
            result = {n + '.pos': v for n, v in self._snapshot().items()}
            for cam in ('global', 'wrist'):
                rgb = self.bridge.imgmsg_to_cv2(self.images[cam], desired_encoding='rgb8')
                result[cam] = enhance_wrist_rgb(rgb) if cam == 'wrist' else rgb.copy()
            return result
        except Exception:
            self._stop()
            raise

    def _beat(self):
        from std_msgs.msg import String

        self.seq += 1
        self.heartbeat.publish(String(data=packet(self.lease.session, self.seq, engaged=True)))

    def send_action(self, action):
        try:
            measured = self._snapshot()
            if set(action) != set(self.action_features) or not all(
                math.isfinite(float(v)) for v in action.values()
            ):
                raise ValueError('Expected seven finite absolute targets')
            if not self.engaged:
                if problems := self.host.graph_issues():
                    raise RuntimeError(str(problems))
                self.engaged = True
                self._beat()
                deadline = time.monotonic() + 0.25
                while self.lease.payload.get('engaged') is not True:
                    if time.monotonic() >= deadline or self.faulted:
                        raise RuntimeError('Watchdog did not arm')
                    self.host.spin(0.005)
                self.host.call('/control_enable', True, timeout=0.2)
                measured = self._snapshot()
            now = time.monotonic()
            if self.last_time is not None and now - self.last_time > self.lease.timeout:
                raise RuntimeError('RTC dispatch lease expired')
            dt = PERIOD if self.last_time is None else min(PERIOD, now - self.last_time)
            previous = self.last_action or measured
            applied = {}
            for name in STATE_NAMES:
                step = dt * (
                    self.safety.gripper_speed_m_s
                    if name == 'gripper'
                    else math.radians(self.safety.joint_speed_deg_s)
                )
                low, high = self.host.limits[name]
                low = max(low, previous[name] - step, measured[name] - step)
                high = min(high, previous[name] + step, measured[name] + step)
                if low > high:
                    raise ValueError('Tracking error outside safe one-step range: ' + name)
                applied[name] = max(low, min(high, float(action[name + '.pos'])))
            self._beat()
            self.host.publish(applied, self.safety.force_n)
            self.last_time, self.last_action = now, applied
            return {name + '.pos': applied[name] for name in STATE_NAMES}
        except Exception:
            self._stop()
            raise

    def disconnect(self):
        try:
            if self.host is not None:
                if self.engaged:
                    self._stop()
                    self.host.drain()
                self.host.close()
        finally:
            self.host = None
            if self.watchdog is not None and self.watchdog.poll() is None:
                self.watchdog.send_signal(signal.SIGINT)
                try:
                    self.watchdog.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.watchdog.kill()
                    self.watchdog.wait()
            if self.lock is not None:
                self.lock.close()
                self.lock = None
