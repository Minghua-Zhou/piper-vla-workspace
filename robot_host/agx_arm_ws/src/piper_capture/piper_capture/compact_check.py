"""Self-contained quality checks: no source bag, PNG RGB spool or depth loading by LeRobot."""
from collections import defaultdict
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image
import pyarrow.parquet as pq

from .common import data_path, write_json
from .lerobot_export import official_api
from .streaming_dataset import VECTOR_FEATURES, IMAGE_KEYS, LIMITS


def require(condition, message):
    if not condition:
        raise ValueError(message)


def size_bytes(root):
    return sum(p.stat().st_size for p in Path(root).rglob('*') if p.is_file())


def original_stream_audit(bundle):
    sessions = []
    for path in sorted((bundle / 'provenance/sessions').glob('*/events.parquet')):
        groups = defaultdict(list)
        for row in pq.read_table(path, columns=['topic', 'header_ns', 'receive_ns']).to_pylist():
            groups[row['topic']].append((row['header_ns'], row['receive_ns']))
        streams = {}
        for topic, stamps in groups.items():
            times = np.asarray(stamps, dtype=np.int64)
            headers, received = times[:, 0], times[:, 1]
            intervals = np.diff(headers) / 1e9
            positive = intervals[intervals > 0]
            median = float(np.median(positive)) if len(positive) else None
            duration = (received[-1] - received[0]) / 1e9
            offsets = (received[headers > 0] - headers[headers > 0]) / 1e6
            streams[topic] = dict(messages=len(stamps), received_hz=(len(stamps) - 1) / duration if duration > 0 else None,
                measured_median_hz=1 / median if median else None,
                zero_headers=int((headers <= 0).sum()), duplicate_header_pairs=int((intervals == 0).sum()),
                backwards_header_pairs=int((intervals < 0).sum()),
                backwards_receive_pairs=int((np.diff(received) < 0).sum()),
                estimated_missing_from_cadence=int(sum(max(0, round(v / median) - 1) for v in positive if v > 1.5 * median)) if median else 0,
                receive_minus_header_ms=(dict(min=float(offsets.min()), median=float(np.median(offsets)),
                    p95=float(np.percentile(offsets, 95)), max=float(offsets.max())) if len(offsets) else None))
        sync_file = path.parent / 'sync_report.json'
        sync = json.loads(sync_file.read_text()) if sync_file.exists() else {}
        sessions.append(dict(session=path.parent.name, streams=streams,
            rejected_ticks=sync.get('rejections', {}), clock_boundaries=sync.get('clock_boundaries', [])))
    return sessions


def open_bundle(bundle, chunk=False):
    bundle = data_path(bundle)
    manifest = json.loads((bundle / 'manifest.json').read_text())
    require((bundle / 'lerobot/meta/info.json').is_file(), 'No committed training episode in this bundle yet')
    cls = official_api(manifest['format'])
    kwargs = {'delta_timestamps': {'action': [i / manifest['fps'] for i in range(10)]}} if chunk else {}
    loaded = cls(manifest['repo_id'], root=bundle / 'lerobot', video_backend='pyav', **kwargs)
    return bundle, manifest, loaded


def task_text(dataset, index, version):
    return dataset.meta.tasks.iloc[index].name if version == 'v3.0' else dataset.meta.tasks[index]


def check_compact(bundle):
    bundle, manifest, dataset = open_bundle(bundle)
    require(manifest['status'] == 'ready', 'Dataset has an unfinished write; inspect manifest/.pending')
    info = json.loads((bundle / 'lerobot/meta/info.json').read_text())
    version = 'v3.0' if manifest['format'] == 'v3.0' else 'v2.1'
    require(info['codebase_version'] == version, 'Unexpected official dataset format')
    require(dataset.num_episodes == info['total_episodes'] == len(manifest['episodes']), 'Episode count mismatch')
    require(len(dataset) == info['total_frames'] == sum(e['frames'] for e in manifest['episodes']), 'Frame count mismatch')
    require(info['fps'] == manifest['fps'], 'FPS mismatch')
    for key, (n, _) in VECTOR_FEATURES.items():
        require(info['features'][key]['shape'] == [n], 'Wrong feature shape: ' + key)
    require(not list((bundle / 'lerobot').rglob('*.png')), 'Unexpected retained RGB PNG sequence')
    require(not list(bundle.rglob('*.mcap')), 'Unexpected duplicate ROS bag in compact bundle')
    depth_index = pq.read_table(bundle / 'depth/index.parquet').to_pylist()
    depth_by_frame = {(r['episode_index'], r['frame_index']): r for r in depth_index}
    require(len(depth_by_frame) == len(depth_index) == len(dataset), 'Depth index must cover every RGB sample, including invalid depths')
    table = dataset.hf_dataset.with_format(None)
    lengths, episodes, tasks = {}, [], set()
    max_sync, max_action_delay, missing_depth = 0, 0, 0
    cursor = 0
    empty_pose_frames = 0
    calibration_cache, calibration_warnings = {}, set()
    shared_bytes = size_bytes(dataset.root / 'videos') + size_bytes(dataset.root / 'data')
    for ep in manifest['episodes']:
        ep_index = ep['episode_index']
        provenance_path = bundle / 'provenance' / f'episode_{ep_index:06d}.parquet'
        source = pq.read_table(provenance_path).to_pylist()
        require(len(source) == ep['frames'], 'Provenance frame count mismatch')
        previous = None
        used = {k: set() for k in IMAGE_KEYS}
        max_ep_sync, max_ep_delay, ep_depth_valid, duplicate_state, repeated_rgb = 0, 0, 0, 0, 0
        config = ep.get('sync_config', manifest['config'])
        sync_limit = config.get('max_dt_ms', 50) * 1e6
        action_limit = config.get('max_action_age_ms', 100) * 1e6
        previous_state_stamp = None
        for frame in range(ep['frames']):
            row, raw = table[cursor + frame], source[frame]
            require(int(row['episode_index']) == ep_index and int(row['frame_index']) == frame, 'Episode/frame index mismatch')
            require(abs(float(row['timestamp']) - frame / manifest['fps']) < 1e-5, 'Non-uniform LeRobot timestamp')
            for key, (n, _) in VECTOR_FEATURES.items():
                values = np.asarray(row[key])
                require(values.shape == (n,) and np.isfinite(values).all(), 'NaN, Inf or invalid dimension: ' + key)
            for key in ('observation.state', 'action'):
                margin = np.array([.03] * 6 + [.002]) if key == 'observation.state' else 1e-5
                values = np.asarray(row[key])
                require(np.all(values >= LIMITS[:, 0] - margin) and np.all(values <= LIMITS[:, 1] + margin), 'Out-of-range ' + key)
            require(abs(np.linalg.norm(row['observation.ee_pose'][3:]) - 1) <= .02, 'Invalid TCP quaternion')
            task = task_text(dataset, int(row['task_index']), manifest['format'])
            require(task == ep['task'] == raw['task'] and bool(task.strip()), 'Task mismatch')
            tasks.add(task)
            if previous:
                require(abs(raw['tick_ns'] - previous['tick_ns'] - 1e9 / manifest['fps']) <= 1000,
                        'Source time discontinuity was stitched into an episode')
            previous = raw
            for name in ('global_rgb', 'wrist_rgb', 'state', 'ee_pose'):
                delta = abs(raw[name + '_dt_ns'])
                if not config.get('live'):
                    require(delta <= sync_limit, 'Observation exceeds synchronization threshold: ' + name)
                max_ep_sync = max(max_ep_sync, delta)
            for name in IMAGE_KEYS:
                stamp = raw[name + '_matched_ns']
                repeated_rgb += int(stamp in used[name])
                if not config.get('live'):
                    require(stamp not in used[name], 'Repeated RGB source frame')
                used[name].add(stamp)
            for name in ('arm', 'gripper'):
                delay = raw['action_' + name + '_delay_ns']
                if config.get('live'):
                    require(raw[name + '_command_matched_ns'] <= raw['tick_ns'], 'Future hold command')
                else:
                    require(0 <= delay <= action_limit, 'Action violates observation-to-command causality/window')
                max_ep_delay = max(max_ep_delay, delay)
            duplicate_state += int(previous_state_stamp == raw['state_matched_ns'])
            previous_state_stamp = raw['state_matched_ns']
            empty_pose_frames += int(not raw['pose_frame_id'])
            d = depth_by_frame[(ep_index, frame)]
            require(abs(d['dataset_timestamp'] - frame / manifest['fps']) < 1e-9, 'Depth timestamp mismatch')
            if d['valid']:
                with Image.open(bundle / 'depth' / d['path']) as im:
                    pixels = np.asarray(im)
                require(pixels.dtype == np.uint16 and pixels.ndim == 2, 'Depth precision is not uint16')
                require(abs(d['matched_ns'] - raw['tick_ns']) <= sync_limit, 'Stale depth marked valid')
                if d['calibration_id'] not in calibration_cache:
                    calibration_cache[d['calibration_id']] = json.loads((bundle / 'depth/calibration' / (d['calibration_id'] + '.json')).read_text())
                calibration = calibration_cache[d['calibration_id']]
                require(calibration['depth_scale_m'] > 0, 'Depth scale not recorded')
                if not manifest['synthetic']:
                    for camera in ('depth', 'global_rgb', 'wrist_rgb'):
                        k = calibration.get('cameras', {}).get(camera, {}).get('k', [])
                        if len(k) != 9 or k[0] <= 0 or k[4] <= 0:
                            calibration_warnings.add(camera + ' CameraInfo has no usable intrinsics; geometric localization needs calibration.')
                ep_depth_valid += 1
            else:
                require(not d['path'] and bool(d['invalid_reason']), 'Missing depth silently filled')
                missing_depth += 1
        # Exercise the official image decoder at beginning/middle/end of every
        # episode. All video frames are separately decoded sequentially below.
        for local in sorted({0, ep['frames'] // 2, ep['frames'] - 1}):
            sample = dataset[cursor + local]
            for key in IMAGE_KEYS.values():
                image = sample[key].numpy()
                h, w, _ = info['features'][key]['shape']
                require(image.shape == (3, h, w) and np.isfinite(image).all() and image.min() >= 0 and image.max() <= 1,
                        'Official RGB loader returned invalid data')
        episode_bytes = size_bytes(bundle / 'depth' / f'episode_{ep_index:06d}') + provenance_path.stat().st_size
        shared = version == 'v3.0'
        if not shared:
            episode_bytes += (dataset.root / dataset.meta.get_data_file_path(ep_index)).stat().st_size
            for key in IMAGE_KEYS.values():
                episode_bytes += (dataset.root / dataset.meta.get_video_file_path(ep_index, key)).stat().st_size
        episodes.append(dict(episode_index=ep_index, frames=ep['frames'], duration_s=ep['frames'] / manifest['fps'],
            last_timestamp_s=(ep['frames'] - 1) / manifest['fps'], fps=manifest['fps'], task=ep['task'],
            depth_valid=ep_depth_valid, depth_invalid=ep['frames'] - ep_depth_valid,
            repeated_rgb_frames=repeated_rgb, repeated_state_stamps=duplicate_state,
            max_observation_dt_ms=max_ep_sync / 1e6, max_action_delay_ms=max_ep_delay / 1e6,
            disk_bytes=episode_bytes, shared_video_data_bytes_excluded=shared,
            attributed_total_bytes_estimate=(episode_bytes + round(shared_bytes * ep['frames'] / len(dataset))) if shared else episode_bytes,
            ended_by=ep['reason']))
        lengths[ep_index] = ep['frames']
        max_sync, max_action_delay = max(max_sync, max_ep_sync), max(max_action_delay, max_ep_delay)
        cursor += ep['frames']
    videos = []
    counts = {key: 0 for key in IMAGE_KEYS.values()}
    for path in sorted((dataset.root / 'videos').rglob('*.mp4')):
        key = next(k for k in IMAGE_KEYS.values() if k in path.parts)
        count, previous_pts, previous_time = 0, None, None
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            codec = stream.codec_context.name
            require(codec == 'h264', 'Unexpected codec: ' + codec)
            require(abs(float(stream.average_rate) - manifest['fps']) < 1e-6, 'Video FPS mismatch')
            h, w, _ = info['features'][key]['shape']
            for image in container.decode(video=0):
                require(previous_pts is None or image.pts > previous_pts, 'Non-monotonic video PTS')
                require((image.height, image.width) == (h, w), 'Video dimensions changed')
                current_time = float(image.pts * image.time_base)
                require(previous_time is None or abs(current_time - previous_time - 1 / manifest['fps']) < 1e-4,
                        'Video has a frame-time discontinuity')
                previous_time = current_time
                previous_pts = image.pts
                count += 1
        counts[key] += count
        videos.append(dict(path=str(path.relative_to(bundle)), frames=count, codec=codec, bytes=path.stat().st_size))
    require(all(n == len(dataset) for n in counts.values()), 'Video missing/extra frames')
    _, _, chunked = open_bundle(bundle, chunk=True)
    cursor = 0
    for ep in manifest['episodes']:
        end = cursor + ep['frames'] - 1
        sample = chunked[end]
        require(tuple(sample['action'].shape) == (10, 7), 'OpenPI action chunk dimensions incorrect')
        np.testing.assert_allclose(sample['action'].numpy(), np.tile(table[end]['action'], (10, 1)), atol=1e-6)
        cursor = end + 1
    report = dict(status='passed', official_loader=type(dataset).__module__ + '.' + type(dataset).__name__,
        format=version, lerobot_revision=manifest['lerobot_revision'], synthetic=manifest['synthetic'],
        total_episodes=len(episodes), total_frames=len(dataset), fps=manifest['fps'], tasks=sorted(tasks),
        episodes=episodes, videos=videos, all_video_frames_decoded=True, depth_dtype='uint16',
        depth_missing=missing_depth, all_numeric_frames_checked=True, nan_inf=0,
        original_stream_sessions=original_stream_audit(bundle),
        loss_estimate_note='Cadence estimates can include intentionally sparse commands or repeated hardware measurements; not a hardware transport-loss counter.',
        max_observation_dt_ms=max_sync / 1e6, max_action_delay_ms=max_action_delay / 1e6,
        action_chunk_shape=[10, 7], episode_boundary_padding_checked=True,
        original_bag_or_rgb_png_required=False, depth_required_by_standard_loader=False,
        disk_bytes=dict(videos=size_bytes(dataset.root / 'videos'), data=size_bytes(dataset.root / 'data'),
            meta=size_bytes(dataset.root / 'meta'), depth=size_bytes(bundle / 'depth'),
            provenance=size_bytes(bundle / 'provenance'), total=size_bytes(bundle)),
        warnings=([f'{empty_pose_frames} samples have empty driver TCP frame_id; use driver convention, do not infer a camera transform.']
                  if empty_pose_frames else []) + sorted(calibration_warnings))
    write_json(bundle / 'quality_report.json', report)
    return report


def view_sample(args):
    bundle, manifest, dataset = open_bundle(args.dataset)
    ep = manifest['episodes'][args.episode]
    require(0 <= args.frame < ep['frames'], 'Frame is outside episode')
    index = sum(e['frames'] for e in manifest['episodes'][:args.episode]) + args.frame
    sample = dataset[index]
    images = []
    for key in IMAGE_KEYS.values():
        pixels = np.rint(sample[key].numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
        im = Image.fromarray(pixels)
        im.thumbnail((960, 540))
        images.append(im)
    sheet = Image.new('RGB', (sum(im.width for im in images), max(im.height for im in images)))
    x = 0
    for im in images:
        sheet.paste(im, (x, 0))
        x += im.width
    if args.output:
        target = data_path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(target)
        print(target)
    else:
        import cv2
        cv2.imshow(f'PiPER episode {args.episode}, frame {args.frame}: global | wrist',
                   np.asarray(sheet)[:, :, ::-1])
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    print(json.dumps(dict(task=ep['task'], state=sample['observation.state'].tolist(),
        action=sample['action'].tolist(), episode=args.episode, frame=args.frame), ensure_ascii=False))
