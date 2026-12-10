"""Two-pass, bounded image memory export. Pairing is explicit and auditable."""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

import cv2
import numpy as np

from .common import CAMERA_INFO, JOINTS, STATE_NAMES, STREAMS, data_path, stamp_ns, state_vector, write_json


def reader_for(episode):
    import rosbag2_py
    bag = episode / 'bag' if (episode / 'bag').is_dir() else episode
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id=''), rosbag2_py.ConverterOptions('', ''))
    return reader


def iter_messages(episode):
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    reader = reader_for(episode)
    types = {x.name: x.type for x in reader.get_all_topics_and_types()}
    wanted = set(STREAMS.values()) | set(CAMERA_INFO.values()) | {
        '/feedback/tcp_pose', '/tf_static', '/piper/wrist/extrinsics/depth_to_color'}
    classes = {}
    i = 0
    while reader.has_next():
        topic, raw, received = reader.read_next()
        # Never deserialize unneeded diagnostics/images; they remain untouched in the bag.
        msg = None
        if topic in wanted or topic.startswith('/control/'):
            if topic not in classes:
                classes[topic] = get_message(types[topic])
            msg = deserialize_message(raw, classes[topic])
        yield i, topic, received, msg, types[topic]
        i += 1


def inspect_bag(episode):
    episode = data_path(episode)
    reader = reader_for(episode)
    meta = reader.get_metadata()
    counts = {x.topic_metadata.name: x.message_count for x in meta.topics_with_message_count}
    report = {'bag': meta.relative_file_paths, 'storage': meta.storage_identifier,
              'bag_start_time_ns': meta.starting_time.nanoseconds,
              'duration_s': meta.duration.nanoseconds / 1e9,
              'message_counts': counts, 'required_nonzero': {
                  k: counts.get(t, 0) > 0 for k, t in STREAMS.items() if k != 'aligned_depth'},
              'total_messages': meta.message_count}
    write_json(episode / 'bag_check.json', report)
    return report


def msg_dict(msg):
    from rosidl_runtime_py.convert import message_to_ordereddict
    return message_to_ordereddict(msg)


def scan(episode):
    streams, infos, events, counts = defaultdict(list), defaultdict(list), [], Counter()
    reverse = {v: k for k, v in STREAMS.items()}
    info_reverse = {v: k for k, v in CAMERA_INFO.items()}
    invalid_states = 0
    for ordinal, topic, received, msg, msg_type in iter_messages(episode):
        counts[topic] += 1
        if msg is None:
            continue
        row = {'ordinal': ordinal, 'topic': topic, 'bag_timestamp_ns': received,
               'header_stamp_ns': stamp_ns(msg), 'frame_id': getattr(getattr(msg, 'header', None), 'frame_id', None)}
        if topic in reverse:
            key = reverse[topic]
            if key == 'state':
                try:
                    row['values'] = state_vector(msg)
                    row['names_in_message'] = list(msg.name)
                    row['raw_state'] = msg_dict(msg)
                except ValueError as exc:
                    invalid_states += 1
                    continue
            else:
                row.update(encoding=msg.encoding, width=msg.width, height=msg.height,
                           step=msg.step, is_bigendian=msg.is_bigendian)
            streams[key].append(row)
        elif topic in info_reverse:
            row['message'] = msg_dict(msg)
            row['calibrated'] = bool(msg.k[0] > 0 and msg.k[4] > 0)
            infos[info_reverse[topic]].append(row)
        elif topic.startswith('/control/'):
            row.update(event_id=len(events), message_type=msg_type, raw_message=msg_dict(msg))
            row['targets'] = {}
            row['semantics'] = 'unsupported_for_joint_training; raw event retained'
            if topic in ('/control/move_j', '/control/joint_states', '/control/move_js') and msg_type == 'sensor_msgs/msg/JointState':
                values = dict(zip(msg.name, msg.position))
                row['semantics'] = 'absolute_joint_target_rad_and_absolute_gripper_width_m'
                if len(msg.name) != len(set(msg.name)):
                    row['invalid'] = 'duplicate joint names'
                elif len(msg.name) != len(msg.position):
                    row['invalid'] = 'name/position length mismatch; no implicit zero targets'
                else:
                    if set(JOINTS).issubset(values):
                        row['targets']['arm'] = [float(values[n]) for n in JOINTS]
                    elif set(JOINTS).intersection(values):
                        row['invalid'] = 'partial arm target: driver fills omitted joints with zero; exporter refuses to infer'
                    if 'gripper' in values:
                        # Match _control_gripper_joint(), which sends abs(width) to the SDK.
                        row['targets']['gripper'] = abs(float(values['gripper']))
                        row['gripper_transform'] = 'abs(raw position), as in installed driver'
                flat = row['targets'].get('arm', []) + ([row['targets']['gripper']] if 'gripper' in row['targets'] else [])
                if not all(np.isfinite(flat)):
                    row['targets'] = {}
                    row['invalid'] = 'non-finite targets'
            events.append(row)
    return streams, infos, events, counts, invalid_states


def time_audit(rows):
    header = [r['header_stamp_ns'] for r in rows]
    offsets = [(r['bag_timestamp_ns'] - r['header_stamp_ns']) / 1e6 for r in rows if r['header_stamp_ns'] and r['header_stamp_ns'] > 0]
    backwards = sum(b < a for a, b in zip(header, header[1:]) if a and b)
    return {'count': len(rows), 'invalid_header_count': sum(x is None or x <= 0 for x in header),
            'backwards_header_count': backwards,
            'header_minus_receive_note': 'offset below is receive - header; positive means arrival after measurement',
            'receive_minus_header_ms': distribution(offsets)}


def distribution(values):
    if not len(values):
        return None
    v = np.asarray(values, dtype=np.float64)
    return {'min': float(v.min()), 'median': float(np.median(v)),
            'p95': float(np.percentile(v, 95)), 'max': float(v.max())}


def choose_time_base(streams, requested, max_offset_ms):
    core = ['global_rgb', 'wrist_rgb', 'depth', 'state']
    if streams.get('commands'):
        core.append('commands')
    audit = {k: time_audit(v) for k, v in streams.items()}
    reasons = []
    for key in core:
        a = audit.get(key)
        if not a or not a['count']:
            reasons.append(key + ': no messages')
        else:
            rows = streams[key]
            bad = sum(not r['header_stamp_ns'] or r['header_stamp_ns'] <= 0 or
                      abs(r['bag_timestamp_ns'] - r['header_stamp_ns']) > max_offset_ms * 1e6 for r in rows)
            a['outside_clock_window_count'] = bad
            a['usable_header_fraction'] = 1 - bad / len(rows)
            if bad / len(rows) > (.0 if key == 'commands' else .05) or a['backwards_header_count']:
                reasons.append(key + ': >5% zero/far header stamps or backwards clock; hardware/monotonic clock, reset or excessive latency possible')
    if requested == 'header' and reasons:
        raise ValueError('Header pairing rejected: ' + '; '.join(reasons))
    basis = requested if requested != 'auto' else ('bag' if reasons else 'header')
    return basis, {'selected': basis, 'requested': requested, 'streams': audit,
                   'reasons': reasons if reasons else ['At least 95% of each core stream has valid, monotonic headers near bag receive time; individual outliers are excluded.'],
                   'max_clock_offset_ms': max_offset_ms,
                   'outlier_policy': 'If >=95% of each core stream is usable, use headers and exclude individual invalid/stale frames; otherwise all streams use bag receive time.',
                   'limitation': 'Header audit checks clock plausibility, not hardware synchronization. Receive-time fallback includes transport latency.'}


def assign_times(rows, basis, max_offset_ms):
    for row in rows:
        header = row['header_stamp_ns']
        # CameraInfo and command headers can be zero even when observation headers are valid.
        valid = header and header > 0 and abs(row['bag_timestamp_ns'] - header) <= max_offset_ms * 1e6
        source = 'header' if basis == 'header' and valid else 'bag'
        row['time_source'] = source
        row['matched_timestamp_ns'] = header if source == 'header' else row['bag_timestamp_ns']
    rows.sort(key=lambda r: (r['matched_timestamp_ns'], r['ordinal']))


class Timeline:
    def __init__(self, rows):
        self.rows = rows
        self.times = [r['matched_timestamp_ns'] for r in rows]

    def nearest(self, t, threshold):
        p = bisect_left(self.times, t)
        choices = [self.rows[i] for i in (p - 1, p) if 0 <= i < len(self.rows)]
        row = min(choices, key=lambda r: abs(r['matched_timestamp_ns'] - t)) if choices else None
        return row if row and abs(row['matched_timestamp_ns'] - t) <= threshold else None

    def previous(self, t):
        p = bisect_right(self.times, t) - 1
        return self.rows[p] if p >= 0 else None


def gap_report(rows):
    d = np.diff([r['matched_timestamp_ns'] for r in rows]) / 1e9
    positive = d[d > 0]
    median = float(np.median(positive)) if len(positive) else None
    duration = (rows[-1]['matched_timestamp_ns'] - rows[0]['matched_timestamp_ns']) / 1e9 if len(rows) > 1 else 0
    return {'messages': len(rows), 'median_interval_s': median,
            'median_frequency_hz': 1 / median if median else None,
            'mean_frequency_hz': (len(rows) - 1) / duration if duration > 0 else None,
            'interval_s': distribution(positive),
            'duplicate_timestamps': int(sum(d == 0)),
            'estimated_missing_from_gaps': int(sum(max(0, round(x / median) - 1) for x in positive if x > 1.5 * median)) if median else 0,
            'note': 'Gap estimate from median cadence, not a hardware dropped-frame counter.'}


def find_discontinuities(streams, events, max_gap_ms):
    """Inspect acquisition order BEFORE sorting. Never hide resets by sorting stamps."""
    boundaries = []
    for key, rows in {**{k: v for k, v in streams.items() if k != 'aligned_depth'},
                      'commands': events}.items():
        for before, after in zip(rows, rows[1:]):
            receive_dt = after['bag_timestamp_ns'] - before['bag_timestamp_ns']
            h0, h1 = before['header_stamp_ns'], after['header_stamp_ns']
            reasons = []
            if receive_dt < 0:
                raise ValueError('Non-monotonic bag receive clock; split/reindex the original bag before export')
            # Sparse commands alone are not observation dropouts.
            if key != 'commands' and receive_dt > max_gap_ms * 1e6:
                reasons.append('receive_gap')
            if h0 and h1 and h0 > 0 and h1 > 0:
                if h1 < h0:
                    reasons.append('header_clock_went_backwards')
                if key != 'commands' and h1 - h0 > max_gap_ms * 1e6:
                    reasons.append('header_gap_or_clock_jump')
                if abs((h1 - h0) - receive_dt) > max_gap_ms * 1e6:
                    reasons.append('header_receive_offset_jump')
            if reasons:
                boundaries.append({'stream': key, 'before_ordinal': before['ordinal'],
                    'after_ordinal': after['ordinal'], 'cut_receive_ns': after['bag_timestamp_ns'],
                    'before_receive_ns': before['bag_timestamp_ns'], 'after_receive_ns': after['bag_timestamp_ns'],
                    'receive_dt_ns': receive_dt, 'header_dt_ns': h1 - h0 if h0 and h1 else None,
                    'reasons': reasons})
    # Several streams see the same break a few milliseconds apart. Merge only
    # overlapping break intervals; put the cut in their common empty interval.
    groups = []
    for boundary in sorted(boundaries, key=lambda b: b['after_receive_ns']):
        lo, hi = boundary['before_receive_ns'], boundary['after_receive_ns']
        if groups and max(groups[-1][0], lo) < min(groups[-1][1], hi):
            old_lo, old_hi, members = groups[-1]
            groups[-1] = (max(old_lo, lo), min(old_hi, hi), members + [boundary])
        else:
            groups.append((lo, hi, [boundary]))
    for lo, hi, members in groups:
        for boundary in members:
            boundary['cut_receive_ns'] = (lo + hi) // 2
    return sorted(boundaries, key=lambda b: b['cut_receive_ns'])


def provenance(row, anchor):
    return {**{k: v for k, v in row.items() if k not in ('values', 'raw_state', 'message', 'raw_message', 'targets')},
            'dt_ns': row['matched_timestamp_ns'] - anchor}


def decode_image(msg, rgb=False):
    """Honor row padding and byte order; never scale/normalize depth."""
    from cv_bridge import CvBridge
    if rgb:
        arr = CvBridge().imgmsg_to_cv2(msg, desired_encoding='rgb8')
        if arr.dtype != np.uint8 or arr.shape != (msg.height, msg.width, 3):
            raise ValueError('RGB decode must produce HxWx3 uint8')
        return arr
    encoding = msg.encoding.upper()
    spec = {'16UC1': np.uint16, '32FC1': np.float32, '64FC1': np.float64}
    if encoding not in spec:
        raise ValueError('Unsupported depth encoding (no lossy conversion performed): ' + msg.encoding)
    dtype = np.dtype(spec[encoding]).newbyteorder('>' if msg.is_bigendian else '<')
    if msg.step < msg.width * dtype.itemsize:
        raise ValueError('Invalid depth row stride')
    return np.ndarray((msg.height, msg.width), dtype=dtype, buffer=bytes(msg.data),
                      strides=(msg.step, dtype.itemsize)).astype(spec[encoding], copy=True)


def action_at(t, arm, gripper, max_age_ns, sparse_ok):
    a, g = arm.previous(t), gripper.previous(t)
    if a is None or g is None:
        return None, 'missing_arm_or_gripper_target'
    ages = [t - e['matched_timestamp_ns'] for e in (a, g)]
    if max(ages) > max_age_ns:
        return None, 'target_hold_exceeds_max_age'
    if not sparse_ok:
        return None, 'sparse_commands_require_explicit_allow_sparse_actions'
    return {'values': a['targets']['arm'] + [g['targets']['gripper']],
            'names': STATE_NAMES, 'semantics': 'absolute_joint_rad_and_absolute_gripper_width_m',
            'joint_unit': 'rad', 'gripper_unit': 'm',
            'construction': 'causal_zero_order_hold_of_command_events; no interpolation; no measured-state substitution',
            'arm_event_id': a['event_id'], 'gripper_event_id': g['event_id'],
            'arm_topic': a['topic'], 'gripper_topic': g['topic'],
            'arm_timestamp_ns': a['matched_timestamp_ns'], 'gripper_timestamp_ns': g['matched_timestamp_ns'],
            'arm_header_stamp_ns': a.get('header_stamp_ns'), 'gripper_header_stamp_ns': g.get('header_stamp_ns'),
            'arm_bag_timestamp_ns': a.get('bag_timestamp_ns'), 'gripper_bag_timestamp_ns': g.get('bag_timestamp_ns'),
            'arm_time_source': a.get('time_source'), 'gripper_time_source': g.get('time_source'),
            'arm_age_ns': ages[0], 'gripper_age_ns': ages[1]}, None


def export_episode(args):
    episode = data_path(args.episode)
    output = data_path(args.output or episode / 'export')
    max_gap_ms = getattr(args, 'max_gap_ms', 250.)
    if not all(np.isfinite(v) for v in (args.max_dt_ms, args.fps, args.max_action_age_ms, args.max_clock_offset_ms, max_gap_ms)):
        raise ValueError('Timing parameters must be finite')
    if args.max_dt_ms <= 0 or args.fps < 0 or args.max_action_age_ms <= 0 or max_gap_ms <= 0 or args.max_clock_offset_ms <= 0:
        raise ValueError('Invalid dt/fps/action age')
    if args.depth_scale_m is not None and (not np.isfinite(args.depth_scale_m) or args.depth_scale_m <= 0):
        raise ValueError('Depth scale must be positive')
    if output.exists():
        raise ValueError('Refusing to overwrite export: ' + str(output))
    streams, infos, events, counts, invalid_states = scan(episode)
    boundaries = find_discontinuities(streams, events, max_gap_ms)
    cuts = sorted(set(b['cut_receive_ns'] for b in boundaries))
    for rows in [*streams.values(), *infos.values(), events]:
        for row in rows:
            row['segment_index'] = bisect_right(cuts, row['bag_timestamp_ns'])
    audited_streams = {**streams, 'commands': events}
    try:
        basis, clock = choose_time_base(audited_streams, args.time_base, args.max_clock_offset_ms)
    except ValueError:
        _, clock = choose_time_base(audited_streams, 'auto', args.max_clock_offset_ms)
        clock.update(status='rejected_explicit_header', discontinuities=boundaries)
        write_json(output / 'clock_report.json', clock)
        raise
    excluded = {}
    if basis == 'header':
        for key, rows in list(streams.items()):
            bad = [r for r in rows if not r['header_stamp_ns'] or r['header_stamp_ns'] <= 0 or
                   abs(r['bag_timestamp_ns'] - r['header_stamp_ns']) > args.max_clock_offset_ms * 1e6]
            bad_ordinals = {r['ordinal'] for r in bad}
            streams[key] = [r for r in rows if r['ordinal'] not in bad_ordinals]
            if bad:
                excluded[key] = [{'ordinal': r['ordinal'], 'header_stamp_ns': r['header_stamp_ns'],
                                 'bag_timestamp_ns': r['bag_timestamp_ns'], 'reason': 'invalid_or_stale_header'} for r in bad]
    clock['excluded_from_pairing'] = excluded
    clock['discontinuities'] = boundaries
    clock['segment_rule'] = 'Cut in receive-time acquisition order on core stream gap, backwards header or offset jump; no matching or command holds across cuts.'
    clock['max_gap_ms'] = max_gap_ms
    for rows in [*streams.values(), *infos.values(), events]:
        assign_times(rows, basis, args.max_clock_offset_ms)
    output.mkdir(parents=True)
    write_json(output / 'clock_report.json', clock)
    print('Pairing time base: ' + basis + '; ' + '; '.join(clock['reasons']), flush=True)
    metadata = json.loads((episode / 'episode.json').read_text()) if (episode / 'episode.json').exists() else {}
    recorder_log = (episode / 'recorder.log').read_text() if (episode / 'recorder.log').exists() else ''
    lost = re.findall(r'Number of messages lost on the transport layer:\s*(\d+)', recorder_log)
    depth_scale = metadata.get('depth_scale', {'meters_per_unit': None, 'status': 'unconfirmed'})
    if args.depth_scale_m is not None:
        depth_scale = {'meters_per_unit': args.depth_scale_m, 'status': 'user_confirmed_override'}
    arm_events = [e for e in events if 'arm' in e['targets'] and not e.get('invalid')]
    gripper_events = [e for e in events if 'gripper' in e['targets'] and not e.get('invalid')]
    unsupported = [e['event_id'] for e in events if e.get('invalid') or 'unsupported' in e['semantics']]
    def continuous(rows):
        dt = np.diff([e['matched_timestamp_ns'] for e in rows])
        return bool(args.fps and len(dt) and np.all(dt > 0) and np.max(dt) <= 2e9 / args.fps)
    segment_set = set(r['segment_index'] for r in streams.get('wrist_rgb', []))
    dense_by_segment = {segment: continuous([e for e in arm_events if e['segment_index'] == segment])
                        and continuous([e for e in gripper_events if e['segment_index'] == segment])
                        for segment in segment_set}
    dense_commands = bool(dense_by_segment) and all(dense_by_segment.values())
    with (output / 'command_events.jsonl').open('w') as out:
        for event in events:
            out.write(json.dumps(event, ensure_ascii=False) + '\n')
    with (output / 'states.jsonl').open('w') as out:
        for row in streams.get('state', []):
            out.write(json.dumps(row, ensure_ascii=False) + '\n')
    anchors = streams.get('wrist_rgb', [])
    times = []
    segment_ids = sorted(set(r['segment_index'] for r in anchors))
    for segment in segment_ids:
        selected = [r for r in anchors if r['segment_index'] == segment]
        first, last = selected[0]['matched_timestamp_ns'], selected[-1]['matched_timestamp_ns']
        ticks = ([first + round(i * 1e9 / args.fps) for i in range(int(round((last - first) * args.fps / 1e9, 6)) + 1)]
                 if args.fps else [r['matched_timestamp_ns'] for r in selected])
        times.extend((t, segment) for t in ticks)
    def segmented(rows):
        return {segment: Timeline([r for r in rows if r['segment_index'] == segment]) for segment in segment_ids}
    timelines = {k: segmented(v) for k, v in streams.items()}
    info_timelines = {k: segmented(v) for k, v in infos.items()}
    arms, grippers = segmented(arm_events), segmented(gripper_events)
    samples, skips, action_missing = [], Counter(), Counter()
    needed = {}  # bag ordinal -> (stream, relative path), no image payload retained
    used_wrist = set()
    deltas, wrist_deltas, pair_spans = defaultdict(list), defaultdict(list), []
    for tick, (t, segment) in enumerate(times):
        matched = {k: timelines.get(k, {}).get(segment, Timeline([])).nearest(t, args.max_dt_ms * 1e6)
                   for k in ('global_rgb', 'wrist_rgb', 'depth', 'state')}
        missing = [k for k, v in matched.items() if v is None]
        if missing:
            skips['missing_or_outside_dt:' + ','.join(missing)] += 1
            continue
        if matched['wrist_rgb']['ordinal'] in used_wrist:
            skips['reused_wrist_frame'] += 1
            continue
        calibration = {k: info_timelines.get(k, {}).get(segment, Timeline([])).nearest(matched[k]['matched_timestamp_ns'], float('inf'))
                       for k in ('global_rgb', 'wrist_rgb', 'depth')}
        if not all(calibration.values()):
            skips['missing_camera_info'] += 1
            continue
        used_wrist.add(matched['wrist_rgb']['ordinal'])
        optional = timelines.get('aligned_depth', {}).get(segment, Timeline([])).nearest(t, args.max_dt_ms * 1e6)
        if optional:
            matched['aligned_depth'] = optional
            calibration['aligned_depth'] = info_timelines.get('aligned_depth', {}).get(segment, Timeline([])).nearest(optional['matched_timestamp_ns'], float('inf'))
        row = {'sample_index': len(samples), 'tick_index': tick, 'segment_index': segment,
               'episode_id': metadata.get('episode_id', episode.name), 'task': metadata.get('task', ''),
               'timestamp_ns': t, 'relative_timestamp_s': (t - times[0][0]) / 1e9,
               'time_base': basis, 'observation': {}}
        for k, r in matched.items():
            obs = provenance(r, t)
            obs['dt_to_wrist_ns'] = r['matched_timestamp_ns'] - matched['wrist_rgb']['matched_timestamp_ns']
            deltas[k].append(abs(obs['dt_ns']) / 1e6)
            wrist_deltas[k].append(abs(obs['dt_to_wrist_ns']) / 1e6)
            if k == 'state':
                obs.update(names=STATE_NAMES, values=r['values'], joint_unit='rad', gripper_unit='m',
                           names_in_message=r['names_in_message'])
                row['state'] = obs
                continue
            ext = '.png' if k.endswith('rgb') or r['encoding'].upper() == '16UC1' else '.npy'
            relpath = f'{k}/{r["ordinal"]:09d}{ext}'
            needed[r['ordinal']] = (k, relpath)
            obs['path'] = relpath
            ci = calibration.get(k)
            obs['camera_info'] = ({**provenance(ci, r['matched_timestamp_ns']), 'message': ci['message']} if ci else None)
            if not k.endswith('rgb'):
                obs['depth_scale'] = ({'meters_per_unit': args.depth_scale_m,
                                       'status': 'user_confirmed_override' if args.depth_scale_m is not None
                                                 else 'unconfirmed_device; floating ROS depth convention is metres'}
                                      if r['encoding'].upper() in ('32FC1', '64FC1') else depth_scale)
                obs['aligned_to'] = 'color' if k == 'aligned_depth' else None
                obs['coordinate_frame'] = r['frame_id']
                obs['alignment_frame_matches_color'] = (r['frame_id'] == matched['wrist_rgb']['frame_id']) if k == 'aligned_depth' else None
            row['observation'][k] = obs
        pair_times = [r['matched_timestamp_ns'] for r in matched.values()]
        row['pair_span_ns'] = max(pair_times) - min(pair_times)
        pair_spans.append(row['pair_span_ns'] / 1e6)
        action, reason = action_at(t, arms[segment], grippers[segment], args.max_action_age_ms * 1e6,
                                  args.allow_sparse_actions or dense_by_segment.get(segment, False))
        row['action'] = action
        row['action_missing_reason'] = reason
        if reason:
            action_missing[reason] += 1
        samples.append(row)
    # Decode just the selected images, write each unique image once, and verify bitwise depth roundtrip.
    written, depth_verified = set(), 0
    for ordinal, topic, received, msg, typ in iter_messages(episode):
        if ordinal not in needed:
            continue
        key, relpath = needed[ordinal]
        path = output / relpath
        path.parent.mkdir(exist_ok=True)
        array = decode_image(msg, rgb=key.endswith('rgb'))
        if key.endswith('rgb'):
            if not cv2.imwrite(str(path), cv2.cvtColor(array, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 2]):
                raise RuntimeError('PNG write failed: ' + str(path))
        elif path.suffix == '.png':
            if not cv2.imwrite(str(path), array, [cv2.IMWRITE_PNG_COMPRESSION, 2]):
                raise RuntimeError('Depth PNG write failed')
            restored = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if restored.dtype != np.uint16 or not np.array_equal(restored, array):
                raise RuntimeError('Depth precision lost')
            depth_verified += 1
        else:
            np.save(path, array, allow_pickle=False)
            restored = np.load(path, allow_pickle=False)
            if restored.dtype != array.dtype or not np.array_equal(restored.view(np.uint8), array.view(np.uint8)):
                raise RuntimeError('Float depth bitwise roundtrip failed')
            depth_verified += 1
        written.add(ordinal)
    if set(needed) != written:
        raise RuntimeError('Not all selected images were written')
    with (output / 'samples.jsonl').open('w') as out:
        for row in samples:
            out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    complete_actions = sum(s['action'] is not None for s in samples)
    matched_counts = {key: Counter(s['state']['ordinal'] if key == 'state' else s['observation'][key]['ordinal']
                                  for s in samples if key == 'state' or key in s['observation']) for key in streams}
    report = {'schema_version': 2, 'episode': str(episode), 'output': str(output),
              'synthetic': bool(metadata.get('synthetic', False)), 'source_status': metadata.get('status', 'legacy_unspecified'),
              'task': metadata.get('task'), 'time_base': basis, 'fps': args.fps,
              'max_dt_ms': args.max_dt_ms, 'message_counts': counts, 'candidate_ticks': len(times),
              'max_gap_ms': max_gap_ms, 'discontinuities': boundaries, 'segments': len(segment_ids),
              'excluded_header_frames': {k: len(v) for k, v in excluded.items()},
              'rosbag_transport_messages_lost': int(lost[-1]) if lost else None,
              'rosbag_loss_note': 'Recorder transport loss count; per-stream median-gap estimates below are separate and can include repeated measurement stamps.',
              'complete_observations': len(samples), 'skipped_ticks': dict(skips), 'invalid_states': invalid_states,
              'pair_abs_dt_ms': {k: distribution(v) for k, v in deltas.items()},
              'pair_abs_dt_to_wrist_ms': {k: distribution(v) for k, v in wrist_deltas.items()},
              'pair_span_ms': distribution(pair_spans),
              'threshold_definition': 'Each stream absolute dt to uniform tick <= max_dt_ms; dt_to_wrist and full pair span also reported.',
              'stream_gaps': {k: gap_report(v) for k, v in streams.items()},
              'resampling': {k: {'unique_messages_used': len(v), 'reused_matches': sum(v.values()) - len(v)}
                             for k, v in matched_counts.items()},
              'resampling_policy': 'Nearest observations within max_dt; each wrist frame used once; slower non-wrist streams may repeat within max_dt and repeats are counted. No interpolation. Commands use bounded causal ZOH.',
              'camera_calibration': {k: {'messages': len(v), 'calibrated': all(r['calibrated'] for r in v)} for k, v in infos.items()},
              'depth_scale': depth_scale, 'depth_files_bitwise_verified': depth_verified,
              'aligned_depth_recorded': bool(streams.get('aligned_depth')), 'unique_image_files': len(written),
              'action_coverage': {'command_events': len(events), 'arm_events': len(arm_events), 'gripper_events': len(gripper_events),
                  'samples_with_action': complete_actions, 'fraction': complete_actions / len(samples) if samples else 0,
                  'missing_reasons': dict(action_missing), 'unsupported_or_invalid_event_ids': unsupported,
                  'arm_event_gaps': gap_report(arm_events), 'gripper_event_gaps': gap_report(gripper_events),
                  'allow_sparse_actions': args.allow_sparse_actions, 'max_action_age_ms': args.max_action_age_ms,
                  'dense_arm_and_gripper_commands': dense_commands,
                  'dense_commands_by_segment': dense_by_segment,
                  'semantics': 'absolute_joint_rad_and_absolute_gripper_width_m',
                  'construction': 'causal ZOH; no interpolation and no state-derived targets; coverage is observed publication, not command acceptance'},
              'training_ready': bool(samples and complete_actions == len(samples) and metadata.get('task') and not unsupported and args.fps > 0)}
    write_json(output / 'export_report.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not samples:
        raise RuntimeError('No complete observations; clock/export reports saved')
    if not report['training_ready']:
        print('TRAINING NOT READY: inspect action_coverage/task/timeline; observations remain usable.')
    return report
