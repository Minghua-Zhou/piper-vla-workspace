"""Synthetic bag regression fixtures ONLY. Never publishes to ROS or hardware."""
import argparse
from types import SimpleNamespace
import time

import numpy as np
import rosbag2_py
from rclpy.serialization import serialize_message
from sensor_msgs.msg import CameraInfo, Image, JointState

from piper_capture.common import CAMERA_INFO, JOINTS, STREAMS, DATA_ROOT, data_path, write_json
from piper_capture.export import export_episode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', default=str(DATA_ROOT / 'validation'))
    parser.add_argument('--scenario', choices=['continuous', 'gap', 'clock-reset', 'zero-command-stamp', 'missing-action'], default='continuous')
    parser.add_argument('--task', default='Put the carrot in the bowl.')
    args = parser.parse_args()
    root = data_path(args.data_root) / ('synthetic_' + args.scenario + '_' + str(time.time_ns()))
    root.mkdir(parents=True)
    t0, frames, fps = 1_790_000_000_000_000_000, 16, 15
    metadata = {'episode_id': root.name, 'task': args.task, 'synthetic': True,
                'status': 'recording', 'start_time_ns': t0 - 3_000_000,
                'depth_scale': {'meters_per_unit': .001, 'status': 'synthetic_fixture'}}
    write_json(root / 'episode.json', metadata)
    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=str(root / 'bag'), storage_id='mcap'),
                rosbag2_py.ConverterOptions('', ''))
    registered = set()

    def add(topic, msg, header, received):
        if topic not in registered:
            writer.create_topic(rosbag2_py.TopicMetadata(id=len(registered), name=topic,
                type='sensor_msgs/msg/' + type(msg).__name__, serialization_format='cdr'))
            registered.add(topic)
        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(header, 1_000_000_000)
        writer.write(topic, serialize_message(msg), received)

    for i in range(frames):
        t = t0 + round(i * 1e9 / fps) + (1_000_000_000 if args.scenario == 'gap' and i >= 8 else 0)
        header = t - (2_000_000_000 if args.scenario == 'clock-reset' and i >= 8 else 0)
        if args.scenario != 'missing-action':
            command_header = 0 if args.scenario == 'zero-command-stamp' else header - 2_000_000
            add('/control/move_j', JointState(name=JOINTS[::-1],
                position=[.6 + i * .001, -.5, -.4, .3, .2, .1]), command_header, t - 1_000_000)
            # Negative raw gripper command exercises the real driver's abs(width) behavior.
            add('/control/joint_states', JointState(name=['gripper'], position=[-.02], effort=[1.]), command_header, t - 500_000)
        for key in ['global_rgb', 'wrist_rgb', 'depth']:
            depth = key == 'depth'
            height, width = 96, 128
            a = (np.tile(np.array([0, 65535, 1, 2000, 10, 100, 1500, 9000], dtype=np.uint16), (height, width // 8)) if depth
                 else np.stack([np.full((height, width), 50 + 6 * i + (25 if key == 'global_rgb' else 0), dtype=np.uint8),
                                np.tile(np.arange(width, dtype=np.uint8), (height, 1)),
                                np.tile(np.arange(height, dtype=np.uint8)[:, None], (1, width))], axis=-1))
            frame = 'wrist_depth_optical_frame' if depth else key + '_optical_frame'
            msg = Image(height=height, width=width, encoding='16UC1' if depth else 'rgb8',
                        step=width * (2 if depth else 3), data=a.tobytes())
            msg.header.frame_id = frame
            add(STREAMS[key], msg, header, t + 1_000_000)
            ci = CameraInfo(height=height, width=width, k=[100., 0., 64., 0., 100., 48., 0., 0., 1.])
            ci.header.frame_id = frame
            add(CAMERA_INFO[key], ci, header, t + 1_000_000)
        add(STREAMS['state'], JointState(name=['gripper'] + JOINTS[::-1],
            position=[.019] + [.01 * x + i * .0001 for x in range(6, 0, -1)]), header, t + 1_000_000)
    del writer
    metadata.update(status='complete', end_time_ns=t + 2_000_000)
    write_json(root / 'episode.json', metadata)
    export_episode(SimpleNamespace(episode=root, output=None, max_dt_ms=50., time_base='auto', max_clock_offset_ms=1000.,
        fps=float(fps), max_action_age_ms=250., allow_sparse_actions=False, depth_scale_m=None, max_gap_ms=250.))
    write_json(data_path(args.data_root) / 'latest_synthetic.json', {'episode': str(root), 'export': str(root / 'export'), 'synthetic': True})
    print('SYNTHETIC_FIXTURE=' + str(root))


if __name__ == '__main__':
    main()
