"""Safe ROS software fixture. Every published topic has a unique TEST prefix.

No production /control topic, CAN device, driver, joystick or camera is used.
The recorder runs in a subprocess and accepts actual start/stop/discard commands.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
import uuid


def remap(prefix):
    import piper_capture.compact_sync as sync
    import piper_capture.compact_record as record
    topics = {key: prefix + topic for key, topic in sync.TOPICS.items()}
    commands = tuple(prefix + topic for topic in sync.COMMAND_TOPICS)
    infos = {prefix + topic: key for topic, key in sync.INFO_TOPICS.items()}
    sync.TOPICS = record.TOPICS = topics
    sync.COMMAND_TOPICS = record.COMMAND_TOPICS = commands
    sync.INFO_TOPICS = record.INFO_TOPICS = infos
    return topics, commands, infos


def request(bundle, operation, task=None):
    from piper_capture.compact_record import send_episode
    return send_episode(SimpleNamespace(dataset=str(bundle), operation=operation, task=task))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--prefix')
    p.add_argument('--worker', action='store_true')
    args = p.parse_args()
    bundle = Path(args.output).resolve()
    prefix = args.prefix or '/piper_capture_TEST_' + uuid.uuid4().hex
    topics, commands, infos = remap(prefix)
    assert all(topic.startswith('/piper_capture_TEST_') for topic in list(topics.values()) + list(commands) + list(infos))
    if args.worker:
        from piper_capture.compact_record import record_compact
        record_compact(SimpleNamespace(dataset=str(bundle), repo_id='local/piper_vla',
            format='openpi-v2.1', fps=15, max_dt_ms=50., max_action_age_ms=100.,
            max_gap_ms=250., time_base='auto', max_clock_offset_ms=1000., depth_scale_m=.001,
            crf=20, video_preset='veryfast', codec='libx264', writer_queue=8,
            synthetic=True, task='Put the carrot in the bowl.', auto_start=False,
            status_file=None, seconds=None))
        return
    if bundle.exists():
        raise ValueError('Fixture output must be new; nothing is overwritten')
    import rclpy
    from sensor_msgs.msg import CameraInfo, Image, JointState
    from geometry_msgs.msg import PoseStamped
    from piper_capture.compact_check import check_compact
    from test_compact_storage import packet
    rclpy.init()
    node = rclpy.create_node('piper_capture_safe_test_' + uuid.uuid4().hex[:8])
    publishers = {}
    for key, topic in topics.items():
        cls = Image if key in ('global_rgb', 'wrist_rgb', 'depth') else JointState if key == 'state' else PoseStamped
        publishers[key] = node.create_publisher(cls, topic, 8)
    publishers['command'] = node.create_publisher(JointState, commands[0], 8)
    for topic, key in infos.items():
        publishers[key + '_info'] = node.create_publisher(CameraInfo, topic, 8)
    stopping = threading.Event()

    def publish():
        i = 0
        while not stopping.is_set():
            data = packet(i)
            stamp = time.time_ns() - 20_000_000
            for key in ('global_rgb', 'wrist_rgb', 'depth'):
                pixels = data['depth'] if key == 'depth' else data['images'][key]
                image = Image(height=96, width=128, encoding='16UC1' if key == 'depth' else 'rgb8',
                    step=128 * (2 if key == 'depth' else 3), data=pixels.tobytes())
                image.header.stamp.sec, image.header.stamp.nanosec = divmod(stamp, 10**9)
                publishers[key].publish(image)
                info = CameraInfo(height=96, width=128,
                    k=[120., 0., 64., 0., 120., 48., 0., 0., 1.])
                info.header = image.header
                publishers[key + '_info'].publish(info)
            names = ['joint' + str(n) for n in range(1, 7)] + ['gripper']
            state = JointState(name=names, position=data['observation.state'].tolist(), velocity=[.01] * 7)
            state.header.stamp.sec, state.header.stamp.nanosec = divmod(stamp, 10**9)
            publishers['state'].publish(state)
            pose = PoseStamped()
            pose.header = state.header
            pose.header.frame_id = 'synthetic_base'
            pose.pose.orientation.w = 1.
            publishers['ee_pose'].publish(pose)
            command = JointState(name=names, position=data['action'].tolist())
            command.header.stamp.sec, command.header.stamp.nanosec = divmod(time.time_ns(), 10**9)
            publishers['command'].publish(command)
            i += 1
            rclpy.spin_once(node, timeout_sec=.001)
            stopping.wait(1 / 30)

    thread = threading.Thread(target=publish, daemon=True)
    thread.start()
    log_path = bundle.parent / (bundle.name + '.log')
    log = log_path.open('x')
    process = subprocess.Popen([sys.executable, '-B', __file__, '--worker', '--prefix', prefix,
        '--output', str(bundle)], stdout=log, stderr=subprocess.STDOUT)

    def wait_for(predicate, timeout=20):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if process.poll() is not None:
                raise RuntimeError('Recorder exited; see ' + str(log_path))
            try:
                status = json.loads((bundle / 'capture_status.json').read_text())
                if predicate(status):
                    return status
            except (FileNotFoundError, json.JSONDecodeError):
                pass
            time.sleep(.03)
        raise RuntimeError('Software fixture timed out; see ' + str(log_path))

    try:
        wait_for(lambda s: s.get('ready') and s['queue_size'] == 0)
        request(bundle, 'start')
        time.sleep(.9)
        request(bundle, 'stop')
        wait_for(lambda s: s['saved_episodes'] == 1 and s['storage_state'] == 'waiting' and s['queue_size'] == 0)
        request(bundle, 'start')
        time.sleep(.7)
        request(bundle, 'discard')
        wait_for(lambda s: not s['active'] and s['storage_state'] == 'waiting' and s['queue_size'] == 0)
        request(bundle, 'start', 'Put the pen in the pen holder.')
        time.sleep(.9)
        request(bundle, 'stop')
        wait_for(lambda s: s['saved_episodes'] == 2 and s['storage_state'] == 'waiting' and s['queue_size'] == 0)
    finally:
        process.send_signal(signal.SIGINT) if process.poll() is None else None
        process.wait(timeout=20)
        stopping.set()
        thread.join(timeout=2)
        node.destroy_node()
        rclpy.shutdown()
        log.close()
    if process.returncode:
        raise RuntimeError('Recorder failed; see ' + str(log_path))
    report = check_compact(bundle)
    assert report['total_episodes'] == 2
    assert len(report['tasks']) == 2
    print(json.dumps(dict(status='passed', hardware_used=False, published_topic_prefix=prefix,
        episodes=report['total_episodes'], frames=report['total_frames'],
        operations=['start', 'stop/save', 'start', 'discard', 'start/change-task', 'stop/save'],
        dataset=str(bundle)), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
