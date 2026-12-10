"""Build a SYNTHETIC bag from the actual Joy-Con controller's seven-value output.

No ROS context, publishers, devices, services, camera launches or robot I/O.
Use the existing capture export acceptance runner on the printed raw path.
"""
import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import rosbag2_py
from rclpy.serialization import serialize_message
from sensor_msgs.msg import CameraInfo, Image, JointState

from piper_capture.common import STREAMS, CAMERA_INFO, write_json
from piper_dualsense.host import profile_and_limits
from piper_joycon.core import Controller, Config, NAMES
from piper_joycon.kinematics import PiperKinematics
from piper_joycon.hid_input import Frame
import piper_joycon.core as controller_module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    _, limits = profile_and_limits()
    controller = Controller(PiperKinematics(limits), limits, Config())
    current = dict(zip(NAMES, [0., .65, -.9, .1, .35, 0., .025]))
    t0 = time.time_ns()
    events = []
    targets = []

    def add(topic, msg, stamp, received_offset=1_000_000):
        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(stamp, 10**9)
        events.append((stamp+received_offset, topic, msg))

    for i in range(80):
        now = i*.02
        buttons = frozenset(['plus'] if i == 0 else ([] if i == 1 else ['zr', 'a'] if i == 5 else ['zr']))
        stick = (0., .65) if i > 3 else (0., 0.)
        out = controller.tick(Frame(now, i+1, stick=stick, buttons=buttons), current, .02, now)
        if out.stop:
            raise RuntimeError(out.reason)
        stamp = t0+i*20_000_000
        if out.target:
            add('/control/joint_states', JointState(name=list(NAMES), position=[out.target[n] for n in NAMES],
                                                   effort=[0.]*6+[1.]), stamp, received_offset=0)
            targets.append({'stamp_ns': stamp, 'target': out.target})
            current = {n: current[n]+.8*(out.target[n]-current[n]) for n in NAMES}
        add(STREAMS['state'], JointState(name=list(NAMES), position=[current[n] for n in NAMES]), stamp)
    for i in range(16):
        stamp = t0+100_000_000+round(i*1e9/15)
        for key in ('global_rgb', 'wrist_rgb', 'depth'):
            depth = key == 'depth'
            a = np.full((96, 128) if depth else (96, 128, 3), 1000 if depth else 60+i*5,
                        dtype=np.uint16 if depth else np.uint8)
            frame = key+'_optical_frame'
            image = Image(height=96, width=128, encoding='16UC1' if depth else 'rgb8',
                          step=128*(2 if depth else 3), data=a.tobytes())
            image.header.frame_id = frame
            info = CameraInfo(height=96, width=128, k=[100., 0., 64., 0., 100., 48., 0., 0., 1.])
            info.header.frame_id = frame
            add(STREAMS[key], image, stamp)
            add(CAMERA_INFO[key], info, stamp)
    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=str(root/'bag'), storage_id='mcap'), rosbag2_py.ConverterOptions('', ''))
    topics = set()
    for received, topic, msg in sorted(events, key=lambda item: item[0]):
        if topic not in topics:
            writer.create_topic(rosbag2_py.TopicMetadata(id=len(topics), name=topic,
                                type='sensor_msgs/msg/'+type(msg).__name__, serialization_format='cdr'))
            topics.add(topic)
        writer.write(topic, serialize_message(msg), received)
    del writer
    write_json(root/'episode.json', dict(episode_id=root.name, task='Pick up the cube using Joy-Con teleoperation.',
        synthetic=True, status='complete', start_time_ns=t0-3_000_000, end_time_ns=max(e[0] for e in events)+2_000_000,
        depth_scale={'meters_per_unit': .001, 'status': 'synthetic_fixture'},
        controller_source_sha256=hashlib.sha256(Path(controller_module.__file__).read_bytes()).hexdigest(),
        source='piper_joycon.Controller outputs + synthetic images/feedback; NOT a hardware recording'))
    write_json(root/'expected_commands.json', {'synthetic': True, 'names': list(NAMES), 'commands': targets})
    print('SYNTHETIC_JOYCON_RAW='+str(root))


if __name__ == '__main__':
    main()
