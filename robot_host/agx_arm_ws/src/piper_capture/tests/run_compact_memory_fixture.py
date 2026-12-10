"""Actual collector/worker/file commands with real ROS messages, zero DDS/CAN.

Only rclpy lifecycle and incoming callbacks are substituted. The memory node has
no publisher or service-client API, so this test cannot send a robot command.
"""
import argparse
import json
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace
import uuid

from run_compact_live_fixture import remap, request


def memory_ros(topics, commands, infos):
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from sensor_msgs.msg import Image, JointState, CameraInfo
    from test_compact_storage import packet

    class MemoryNode:
        def __init__(self):
            self.subscriptions = {}
            self.last = 0
            self.index = 0

        def create_subscription(self, cls, topic, callback, qos):
            self.subscriptions[topic] = callback

        def destroy_node(self):
            pass

        def deliver(self, timeout_sec=0):
            if time.monotonic() - self.last < 1 / 30:
                time.sleep(min(timeout_sec, .003))
                return
            self.last = time.monotonic()
            data = packet(self.index)
            self.index += 1
            stamp = time.time_ns() - 20_000_000
            messages = {}
            for key in ('global_rgb', 'wrist_rgb', 'depth'):
                pixels = data['depth'] if key == 'depth' else data['images'][key]
                image = Image(height=96, width=128, encoding='16UC1' if key == 'depth' else 'rgb8',
                    step=128 * (2 if key == 'depth' else 3), data=pixels.tobytes())
                image.header.stamp.sec, image.header.stamp.nanosec = divmod(stamp, 10**9)
                messages[topics[key]] = image
                info_topic = next(topic for topic, name in infos.items() if name == key)
                info = CameraInfo(height=96, width=128, k=[120., 0., 64., 0., 120., 48., 0., 0., 1.])
                info.header = image.header
                messages[info_topic] = info
            names = ['joint' + str(n) for n in range(1, 7)] + ['gripper']
            state = JointState(name=names, position=data['observation.state'].tolist(), velocity=[.01] * 7)
            state.header.stamp.sec, state.header.stamp.nanosec = divmod(stamp, 10**9)
            messages[topics['state']] = state
            pose = PoseStamped()
            pose.header = state.header
            pose.header.frame_id = 'synthetic_base'
            pose.pose.orientation.w = 1.
            messages[topics['ee_pose']] = pose
            command = JointState(name=names, position=data['action'].tolist())
            command.header.stamp.sec, command.header.stamp.nanosec = divmod(time.time_ns(), 10**9)
            messages[commands[0]] = command
            for topic, message in messages.items():
                self.subscriptions[topic](message)

    node = MemoryNode()
    rclpy.init = lambda *a, **kw: None
    rclpy.shutdown = lambda: None
    rclpy.ok = lambda: True
    rclpy.create_node = lambda *a, **kw: node
    executor = SimpleNamespace(add_node=lambda _: None, remove_node=lambda _: None,
                               spin_once=node.deliver)
    rclpy.get_global_executor = lambda: executor


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--worker', action='store_true')
    p.add_argument('--prefix')
    args = p.parse_args()
    bundle = Path(args.output).resolve()
    prefix = args.prefix or '/piper_capture_TEST_' + uuid.uuid4().hex
    topics, commands, infos = remap(prefix)
    if args.worker:
        memory_ros(topics, commands, infos)
        from piper_capture.compact_record import record_compact
        record_compact(SimpleNamespace(dataset=str(bundle), repo_id='local/piper_vla',
            format='openpi-v2.1', fps=15, max_dt_ms=50., max_action_age_ms=100.,
            max_gap_ms=250., time_base='auto', max_clock_offset_ms=1000., depth_scale_m=.001,
            crf=20, video_preset='veryfast', codec='libx264', writer_queue=8,
            synthetic=True, task='Put the carrot in the bowl.', auto_start=False,
            status_file=None, seconds=None))
        return
    if bundle.exists():
        raise ValueError('New output required; refusing overwrite')
    bundle.parent.mkdir(parents=True, exist_ok=True)
    logfile = bundle.parent / (bundle.name + '.log')
    with logfile.open('x') as log:
        proc = subprocess.Popen([sys.executable, '-B', __file__, '--worker', '--prefix', prefix,
            '--output', str(bundle)], stdout=log, stderr=subprocess.STDOUT)

        def wait(predicate, timeout=20):
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError('Collector exited; see ' + str(logfile))
                try:
                    status = json.loads((bundle / 'capture_status.json').read_text())
                    if predicate(status):
                        return
                except (FileNotFoundError, ValueError):
                    pass
                time.sleep(.03)
            raise RuntimeError('Fixture timeout; see ' + str(logfile))

        try:
            wait(lambda s: s.get('ready') and s['queue_size'] == 0)
            request(bundle, 'start')
            time.sleep(.9)
            request(bundle, 'stop')
            wait(lambda s: s['saved_episodes'] == 1 and s['storage_state'] == 'waiting' and s['queue_size'] == 0)
            request(bundle, 'start')
            time.sleep(.7)
            request(bundle, 'discard')
            wait(lambda s: not s['active'] and s['storage_state'] == 'waiting' and s['queue_size'] == 0)
            request(bundle, 'start', 'Put the pen in the pen holder.')
            time.sleep(.9)
            request(bundle, 'stop')
            wait(lambda s: s['saved_episodes'] == 2 and s['storage_state'] == 'waiting' and s['queue_size'] == 0)
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
            proc.wait(timeout=20)
    if proc.returncode:
        raise RuntimeError('Collector failed; see ' + str(logfile))
    from piper_capture.compact_check import check_compact
    result = check_compact(bundle)
    assert result['total_episodes'] == 2 and len(result['tasks']) == 2
    print(json.dumps(dict(status='passed', hardware_used=False, dds_used=False,
        command_transport='actual atomic file queue and actual send_episode client',
        episodes=result['total_episodes'], frames=result['total_frames'],
        operations=['start', 'stop/save', 'start', 'discard', 'start/change-task', 'stop/save'],
        dataset=str(bundle)), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
