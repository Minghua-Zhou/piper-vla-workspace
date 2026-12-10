"""Timestamp-based synchronization shared by live capture and offline bag import."""
from collections import Counter, defaultdict, deque
import json
import math

import numpy as np

from .common import JOINTS, STATE_NAMES, enhance_wrist_rgb, stamp_ns, state_vector
from .streaming_dataset import validate_packet

TOPICS = {
    'global_rgb': '/piper/global/image_raw', 'wrist_rgb': '/piper/wrist/color/image_raw',
    'depth': '/piper/wrist/depth/image_rect_raw', 'state': '/feedback/joint_states',
    'ee_pose': '/feedback/tcp_pose',
}
COMMAND_TOPICS = ('/control/joint_states', '/control/move_j', '/control/move_js')
INFO_TOPICS = {'/piper/global/camera_info': 'global_rgb',
    '/piper/wrist/color/camera_info': 'wrist_rgb', '/piper/wrist/depth/camera_info': 'depth'}


class Synchronizer:
    def __init__(self, fps=15, max_dt_ms=50, max_action_age_ms=100, max_gap_ms=250,
                 time_base='auto', max_clock_offset_ms=1000, depth_scale_m=.001, live=False):
        self.live = live
        self.fps = int(fps)
        if not 1 <= self.fps <= 60 or fps != self.fps:
            raise ValueError('FPS must be an integer in 1..60')
        for value in (max_dt_ms, max_action_age_ms, max_gap_ms, max_clock_offset_ms):
            if not math.isfinite(value) or value <= 0:
                raise ValueError('Synchronization thresholds must be positive finite numbers')
        if depth_scale_m is None or not math.isfinite(depth_scale_m) or depth_scale_m <= 0:
            raise ValueError('Depth scale must be positive and finite')
        self.dt = round(max_dt_ms * 1e6)
        self.action_window = round(max_action_age_ms * 1e6)
        self.gap = round(max_gap_ms * 1e6)
        self.clock_window = round(max_clock_offset_ms * 1e6)
        self.time_base = time_base
        self.buffers = defaultdict(lambda: deque(maxlen=256))
        for key in ('global_rgb', 'wrist_rgb', 'depth'):
            self.buffers[key] = deque(maxlen=32)
        self.stats = defaultdict(Counter)
        self.offset_samples = defaultdict(lambda: deque(maxlen=4096))
        self.interval_samples = defaultdict(lambda: deque(maxlen=4096))
        self.last = {}
        self.counts = Counter()
        self.rejections = Counter()
        self.boundaries = []
        self.calibration = dict(depth_scale_m=depth_scale_m, encoding='16UC1',
            alignment='none: raw depth optical coordinates; not registered to RGB',
            depth_topic=TOPICS['depth'], cameras={}, transforms={},
            depth_scale_source='confirmed ROS wrapper output or explicit --depth-scale-m; pixels unchanged')
        self.calibration['depth_enabled'] = True
        self.reset_sampling()

    def reset_sampling(self):
        self.origin = None
        self.tick_index = 0
        self.used = {}

    def boundary(self, reason, receive_ns):
        entry = dict(reason=reason, receive_ns=int(receive_ns))
        self.boundaries.append(entry)
        for rows in self.buffers.values():
            rows.clear()
        self.reset_sampling()
        return entry

    def feed(self, topic, msg, receive_ns, *, transport=None):
        """Keep bounded ROS messages. Return raw metadata, never pixel payloads."""
        from .export import msg_dict
        if topic in INFO_TOPICS:
            self.calibration['cameras'][INFO_TOPICS[topic]] = msg_dict(msg)
            return self.journal(topic, msg, receive_ns, receive_ns, msg_dict(msg))
        if topic in ('/tf_static', '/piper/wrist/extrinsics/depth_to_color'):
            # Static calibration is deduplicated by content at dataset write time.
            self.calibration['transforms'][topic] = msg_dict(msg)
            return self.journal(topic, msg, receive_ns, receive_ns, msg_dict(msg))
        reverse = {v: k for k, v in TOPICS.items()}
        key = 'commands' if topic in COMMAND_TOPICS else reverse.get(topic)
        if key is None:
            return None
        header = stamp_ns(msg) or 0
        receive_ns = int(receive_ns)
        header_valid = header > 0 and abs(receive_ns - header) <= self.clock_window
        # Missing command send times cannot establish observation->command
        # causality. Only an explicitly chosen all-stream receive-time mode
        # admits zero headers, with its transport-latency limitation recorded.
        matched = receive_ns if self.time_base == 'receive' else header
        row = dict(topic=topic, header_ns=int(header), receive_ns=receive_ns,
                   matched_ns=int(matched), msg=msg)
        stat = self.stats[key]
        stat['messages'] += 1
        stat.setdefault('first_receive_ns', receive_ns)
        stat['last_receive_ns'] = receive_ns
        if header > 0:
            self.offset_samples[key].append((receive_ns - header) / 1e6)
        previous = self.last.get(key)
        if not header_valid and self.time_base != 'receive':
            self.rejections[key + ':incomparable_clock'] += 1
            if not self.live:
                self.boundary(key + ':incomparable_clock', receive_ns)
            self.last[key] = row
            return self.journal(topic, msg, receive_ns, matched, {'invalid_clock': True})
        if previous:
            delta = matched - previous['matched_ns']
            receive_delta = receive_ns - previous['receive_ns']
            if delta == 0:
                stat['duplicate_timestamps'] += 1
                if key in ('global_rgb', 'wrist_rgb', 'depth'):
                    return self.journal(topic, msg, receive_ns, matched, {'duplicate': True})
            if delta < 0 or receive_delta < 0 or (key not in ('commands', 'depth') and
                    (delta > self.gap or receive_delta > self.gap)):
                if self.live:
                    stat['clock_reset_or_gap'] += 1
                    if delta < 0:
                        return None
                else:
                    self.boundary(key + ':clock_reset_or_gap', receive_ns)
            if delta > 0:
                self.interval_samples[key].append(delta / 1e9)
                stat['interval_sum_ns'] += delta
                stat['interval_count'] += 1
                stat['max_interval_ns'] = max(stat.get('max_interval_ns', 0), delta)
        self.last[key] = row
        details = {}
        if key == 'commands':
            details = msg_dict(msg)
            if len(msg.name) != len(set(msg.name)) or len(msg.position) != len(msg.name):
                self.rejections['malformed_command'] += 1
                return self.journal(topic, msg, receive_ns, matched, details)
            values = dict(zip(msg.name, msg.position))
            if any(not math.isfinite(float(v)) for v in values.values()):
                self.rejections['nonfinite_command'] += 1
                return self.journal(topic, msg, receive_ns, matched, details)
            if set(JOINTS).issubset(values):
                self.buffers['arm_command'].append(row | {'values': [values[n] for n in JOINTS]})
            elif set(JOINTS).intersection(values):
                self.rejections['partial_arm_command_refused'] += 1
            if 'gripper' in values:
                self.buffers['gripper_command'].append(row | {'values': [abs(values['gripper'])]})
        else:
            if key in ('state', 'ee_pose'):
                details = msg_dict(msg)
            else:
                details = dict(encoding=msg.encoding, height=msg.height, width=msg.width)
                if transport is not None:
                    details['dds'] = {k: transport.get(k) for k in
                                      ('publication_sequence_number', 'source_timestamp', 'received_timestamp')}
            self.buffers[key].append(row)
        return self.journal(topic, msg, receive_ns, matched, details)

    @staticmethod
    def journal(topic, msg, receive_ns, matched_ns, details):
        return dict(topic=topic, header_ns=int(stamp_ns(msg) or 0), receive_ns=int(receive_ns),
                    matched_ns=int(matched_ns), metadata_json=json.dumps(details, separators=(',', ':')))

    def _nearest(self, key, tick):
        rows = self.buffers[key]
        row = min(rows, key=lambda r: abs(r['matched_ns'] - tick)) if rows else None
        return row if row and abs(row['matched_ns'] - tick) <= self.dt else None

    def _latest(self, key, tick):
        return next((r for r in reversed(self.buffers[key]) if r['matched_ns'] <= tick), None)

    def _next_command(self, key, anchor):
        choices = [row for row in self.buffers[key] if 0 <= row['matched_ns'] - anchor <= self.action_window]
        return min(choices, key=lambda row: row['matched_ns']) if choices else None

    def sample(self, tick, task, request_id='offline'):
        select = self._latest if self.live else self._nearest
        rows = {key: select(key, tick) for key in ('global_rgb', 'wrist_rgb', 'state', 'ee_pose')}
        missing = [key for key, row in rows.items() if row is None]
        if missing:
            return None, 'missing_or_stale:' + ','.join(missing)
        for key, row in rows.items():
            if self.live and tick - row['matched_ns'] > self.dt:
                self.counts['stale:' + key] += 1
            if key in ('global_rgb', 'wrist_rgb') and self.used.get(key) == row['matched_ns']:
                if not self.live:
                    return None, 'repeated_rgb_frame'
                self.counts['repeated:' + key] += 1
        anchor = max(row['matched_ns'] for row in rows.values())
        command = self._latest if self.live else self._next_command
        arm = command('arm_command', tick if self.live else anchor)
        grip = command('gripper_command', tick if self.live else anchor)
        if arm is None or grip is None:
            return None, 'no_actual_command_after_observation_within_window'
        from .export import decode_image
        state_msg = rows['state']['msg']
        try:
            if len(state_msg.name) != len(state_msg.velocity):
                raise ValueError('measured_joint_velocity_unavailable')
            velocities = dict(zip(state_msg.name, state_msg.velocity))
            pose = rows['ee_pose']['msg'].pose
            packet = {
                'observation.state': np.asarray(state_vector(state_msg), dtype=np.float32),
                'observation.joint_velocity': np.asarray([velocities[n] for n in JOINTS], dtype=np.float32),
                'observation.ee_pose': np.asarray([pose.position.x, pose.position.y, pose.position.z,
                    pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w], dtype=np.float32),
                'action': np.asarray(arm['values'] + grip['values'], dtype=np.float32),
                'images': {key: decode_image(rows[key]['msg'], rgb=True) for key in ('global_rgb', 'wrist_rgb')},
                'task': task, 'tick_ns': int(tick), 'request_id': request_id,
                'source': dict(pose_frame_id=rows['ee_pose']['msg'].header.frame_id,
                    arm_topic=arm['topic'], gripper_topic=grip['topic'],
                    observation_anchor_ns=anchor, action_arm_delay_ns=arm['matched_ns'] - anchor,
                    action_gripper_delay_ns=grip['matched_ns'] - anchor,
                    time_base='receive' if self.time_base == 'receive' else 'header'),
                'calibration': json.loads(json.dumps(self.calibration)),
                'depth': None, 'depth_reason': 'missing_or_stale_depth',
            }
            if self.live:
                packet['images']['wrist_rgb'] = enhance_wrist_rgb(packet['images']['wrist_rgb'])
            depth = select('depth', tick)
            if depth is not None and abs(depth['matched_ns'] - tick) > self.dt:
                depth = None
            if depth is not None and self.used.get('depth') != depth['matched_ns']:
                if depth['msg'].encoding.upper() == '16UC1':
                    packet['depth'] = decode_image(depth['msg'])
                    packet['depth_reason'] = ''
                else:
                    packet['depth_reason'] = 'unsupported_depth_encoding:' + depth['msg'].encoding
            elif depth:
                packet['depth_reason'] = 'repeated_depth_frame'
            for key, row in dict(rows, arm_command=arm, gripper_command=grip, depth=depth).items():
                for stamp in ('header_ns', 'receive_ns', 'matched_ns'):
                    packet['source'][key + '_' + stamp] = int(row[stamp]) if row else 0
                packet['source'][key + '_dt_ns'] = int(row['matched_ns'] - tick) if row else 0
            validate_packet(packet)
        except (ValueError, KeyError) as exc:
            return None, str(exc)
        for key in ('global_rgb', 'wrist_rgb', 'depth'):
            row = depth if key == 'depth' else rows[key]
            if row is not None:
                self.used[key] = row['matched_ns']
        return packet, None

    def drain(self, watermark_ns, task, request_id='offline'):
        wrist = self.buffers['wrist_rgb']
        if self.origin is None:
            if not wrist:
                return
            self.origin = wrist[0]['matched_ns']
        while True:
            tick = self.origin + round(self.tick_index * 1e9 / self.fps)
            if tick > watermark_ns:
                break
            packet, reason = self.sample(tick, task, request_id)
            self.tick_index += 1
            self.counts['candidate_ticks'] += 1
            if reason:
                self.rejections[reason] += 1
            else:
                self.counts['valid_frames'] += 1
            yield packet, reason

    def watermark(self, receive_now_ns):
        """Wait for the slowest measurement clock, not just host arrival time.

        The existing C960 has ~240ms transport latency although its acquisition
        stamp is comparable to D405. A fixed 170ms host delay would reject every
        valid RGB pair. Buffers remain bounded; this does not shift any stamps.
        """
        latest = [self.buffers[key][-1]['matched_ns'] for key in
                  ('global_rgb', 'wrist_rgb', 'state', 'ee_pose') if self.buffers[key]]
        if len(latest) != 4:
            return -1
        return min(int(receive_now_ns) - self.dt - self.action_window - 20_000_000,
                   min(latest) - self.dt)

    def report(self):
        streams = {}
        for key, stat in self.stats.items():
            stat = dict(stat)
            duration = (stat.get('last_receive_ns', 0) - stat.get('first_receive_ns', 0)) / 1e9
            stat['mean_received_hz'] = (stat['messages'] - 1) / duration if duration > 0 else None
            offsets = np.asarray(self.offset_samples[key])
            intervals = np.asarray(self.interval_samples[key])
            stat['receive_minus_header_ms'] = (dict(min=float(offsets.min()), median=float(np.median(offsets)),
                p95=float(np.percentile(offsets, 95)), max=float(offsets.max())) if len(offsets) else None)
            median = float(np.median(intervals)) if len(intervals) else None
            stat['median_sampled_hz'] = 1 / median if median else None
            stat['estimated_missing_in_sampled_intervals'] = (sum(max(0, round(v / median) - 1)
                for v in intervals if v > 1.5 * median) if median else 0)
            stat['statistics_scope'] = 'counts/mean received Hz cover session; offset/median/gap estimates use last <=4096 intervals; all original stamps in events.parquet; not a hardware loss counter'
            streams[key] = stat
        return dict(counts=dict(self.counts), rejections=dict(self.rejections), streams=streams,
            clock_boundaries=self.boundaries, fps=self.fps, max_dt_ms=self.dt / 1e6,
            max_action_delay_ms=self.action_window / 1e6, time_base=self.time_base,
            policy='latest observations and held command at tick' if self.live else 'nearest observations; unique RGB; first real command after all matched observations; '
                   'missing/invalid sample closes episode; no bridging gaps; missing depth is separately flagged',
            clock_policy='invalid stamps ignored' if self.live else 'auto/header reject incomparable observation clocks and split; '
                         'explicit receive mode uses only host arrival times and includes transport latency')
