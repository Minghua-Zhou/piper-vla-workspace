"""Offline-only storage/clock regressions; no ROS node or command publisher."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pyarrow.parquet as pq

from piper_capture.compact_check import check_compact
from piper_capture.compact_sync import Synchronizer, TOPICS
from piper_capture.streaming_dataset import CompactDataset, validate_packet


def packet(i, origin=1_790_000_000_000_000_000):
    tick = origin + round(i * 1e9 / 15)
    source = dict(pose_frame_id='base_link', arm_topic='/control/joint_states',
        gripper_topic='/control/joint_states', observation_anchor_ns=tick,
        action_arm_delay_ns=20_000_000, action_gripper_delay_ns=20_000_000, time_base='header')
    for name in ('global_rgb', 'wrist_rgb', 'state', 'ee_pose', 'depth', 'arm_command', 'gripper_command'):
        offset = 20_000_000 if 'command' in name else 0
        for kind in ('header_ns', 'receive_ns', 'matched_ns'):
            source[name + '_' + kind] = tick + offset
        source[name + '_dt_ns'] = offset
    y, x = np.indices((96, 128))
    rgb = np.stack([(x + i * 5) % 256, (y * 2 + i) % 256, (x + y) % 256], axis=-1).astype(np.uint8)
    depth = (x * 503 + y * 11).astype(np.uint16)
    depth[0, :3] = [0, 40000, 65535]
    return dict(tick_ns=tick, task='Put the carrot in the bowl.', request_id='synthetic_storage_test',
        source=source, images={'global_rgb': rgb, 'wrist_rgb': rgb.copy()}, depth=depth,
        calibration=dict(depth_scale_m=.001, encoding='16UC1', alignment='none', cameras={}),
        **{'observation.state': np.array([.1, .2, -.3, -.4, -.5, .6, .02], dtype=np.float32),
           'action': np.array([.15, .25, -.35, -.45, -.55, .65, .03], dtype=np.float32),
           'observation.joint_velocity': np.array([.01] * 6, dtype=np.float32),
           'observation.ee_pose': np.array([.1, .2, .3, 0, 0, 0, 1], dtype=np.float32)})


class CompactStorageTests(unittest.TestCase):
    def test_official_video_append_discard_depth_and_boundaries(self):
        with tempfile.TemporaryDirectory(prefix='piper_compact_') as tmp:
            root = Path(tmp) / 'bundle'
            writer = CompactDataset(root, synthetic=True)
            try:
                for i in range(4):
                    writer.add(packet(i))
                writer.finish()
                writer.add(packet(0, 1_790_000_002_000_000_000))
                writer.add(packet(1, 1_790_000_002_000_000_000))
                writer.finish(discard=True)
            finally:
                writer.close()
            # Reopen in a new writer (same path/repo), append, and retain the
            # first episode unchanged. Missing depth is explicitly independent.
            first_table = next((root / 'lerobot/data').rglob('*.parquet')).read_bytes()
            writer = CompactDataset(root, synthetic=True)
            try:
                for i in range(3):
                    p = packet(i, 1_790_000_004_000_000_000)
                    if i == 1:
                        p.update(depth=None, depth_reason='synthetic_missing_depth')
                    writer.add(p)
                writer.finish()
            finally:
                writer.close()
            self.assertEqual(next((root / 'lerobot/data').rglob('*.parquet')).read_bytes(), first_table)
            report = check_compact(root)
            self.assertEqual((report['total_episodes'], report['total_frames'], report['depth_missing']), (2, 7, 1))
            self.assertFalse(list((root / 'lerobot').rglob('*.png')))
            self.assertFalse(list(root.rglob('*.mcap')))
            from PIL import Image
            np.testing.assert_array_equal(np.asarray(Image.open(root / 'depth/episode_000000/frame_000000.png')), packet(0)['depth'])

    def test_bad_action_is_rejected_without_measured_state_substitution(self):
        p = packet(0)
        p['action'][1] = np.nan
        with self.assertRaisesRegex(ValueError, 'finite'):
            validate_packet(p)
        p = packet(0)
        p['action'][6] = .2
        with self.assertRaisesRegex(ValueError, 'limits'):
            validate_packet(p)

    def test_sync_selects_real_subsequent_command_and_rejects_repeat(self):
        from sensor_msgs.msg import Image, JointState
        from geometry_msgs.msg import PoseStamped
        s = Synchronizer()
        live = Synchronizer(live=True)
        p = packet(0)
        t = p['tick_ns']

        def feed(topic, msg, stamp):
            msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(stamp, 10**9)
            for sync in (s, live):
                sync.feed(topic, msg, stamp + 1_000_000)

        for key in ('global_rgb', 'wrist_rgb', 'depth'):
            arr = p['depth'] if key == 'depth' else p['images'][key]
            feed(TOPICS[key], Image(height=96, width=128, encoding='16UC1' if key == 'depth' else 'rgb8',
                step=128 * (2 if key == 'depth' else 3), data=arr.tobytes()), t)
        names = ['joint' + str(i) for i in range(1, 7)] + ['gripper']
        feed(TOPICS['state'], JointState(name=names, position=p['observation.state'].tolist(), velocity=[.01] * 7), t)
        pose = PoseStamped()
        pose.pose.orientation.w = 1.
        feed(TOPICS['ee_pose'], pose, t)
        feed('/control/joint_states', JointState(name=names, position=p['observation.state'].tolist()), t - 10_000_000)
        feed('/control/joint_states', JointState(name=names, position=p['action'].tolist()), t + 20_000_000)
        result, reason = s.sample(t, p['task'])
        self.assertIsNone(reason)
        np.testing.assert_allclose(result['action'], p['action'])
        self.assertFalse(np.array_equal(result['action'], result['observation.state']))
        self.assertEqual(s.sample(t, p['task'])[1], 'repeated_rgb_frame')

        # A live hold keeps its last actual target across an unsampled camera/command interval.
        first, reason = live.sample(t, p['task'])
        self.assertIsNone(reason)
        np.testing.assert_allclose(first['action'], p['observation.state'])
        held, reason = live.sample(t + 200_000_000, p['task'])
        self.assertIsNone(reason)
        np.testing.assert_allclose(held['action'], p['action'])
        self.assertEqual(live.counts['repeated:wrist_rgb'], 1)
        self.assertEqual(live.boundaries, [])

    def test_cross_clock_is_explicit_and_resets_do_not_stitch(self):
        from sensor_msgs.msg import JointState
        s = Synchronizer()
        msg = JointState()
        s.feed(TOPICS['state'], msg, 1_790_000_000_000_000_000)
        self.assertIn('incomparable_clock', s.boundaries[-1]['reason'])
        self.assertFalse(s.buffers['state'])
        s.feed('/control/joint_states', msg, 1_790_000_000_000_000_000)
        self.assertEqual(s.boundaries[-1]['reason'], 'commands:incomparable_clock')
        s = Synchronizer(time_base='receive')
        s.feed(TOPICS['state'], msg, 1_790_000_000_000_000_000)
        self.assertEqual(s.buffers['state'][0]['matched_ns'], 1_790_000_000_000_000_000)

    def test_delayed_global_camera_waits_for_acquisition_time(self):
        from sensor_msgs.msg import Image, JointState
        from geometry_msgs.msg import PoseStamped
        s, arrivals = Synchronizer(), []
        names = ['joint' + str(i) for i in range(1, 7)] + ['gripper']
        for i in range(16):
            p = packet(i)
            t = p['tick_ns']
            for key in ('global_rgb', 'wrist_rgb', 'depth'):
                pixels = p['depth'] if key == 'depth' else p['images'][key]
                image = Image(height=96, width=128, encoding='16UC1' if key == 'depth' else 'rgb8',
                    step=128 * (2 if key == 'depth' else 3), data=pixels.tobytes())
                image.header.stamp.sec, image.header.stamp.nanosec = divmod(t, 10**9)
                arrivals.append((t + (240_000_000 if key == 'global_rgb' else 10_000_000), TOPICS[key], image))
            state = JointState(name=names, position=p['observation.state'].tolist(), velocity=[.01] * 7)
            pose = PoseStamped()
            pose.pose.orientation.w = 1.
            for key, msg in [('state', state), ('ee_pose', pose)]:
                msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(t, 10**9)
                arrivals.append((t + 1_000_000, TOPICS[key], msg))
            cmd = JointState(name=names, position=p['action'].tolist())
            cmd.header.stamp.sec, cmd.header.stamp.nanosec = divmod(t + 20_000_000, 10**9)
            arrivals.append((t + 21_000_000, '/control/joint_states', cmd))
        valid = []
        for receive, topic, msg in sorted(arrivals, key=lambda item: item[0]):
            s.feed(topic, msg, receive)
            valid.extend(p for p, reason in s.drain(s.watermark(receive), 'Put the carrot in the bowl.') if p)
        self.assertGreaterEqual(len(valid), 10)
        self.assertEqual(s.rejections.get('missing_or_stale:global_rgb', 0), 0)


if __name__ == '__main__':
    unittest.main()
