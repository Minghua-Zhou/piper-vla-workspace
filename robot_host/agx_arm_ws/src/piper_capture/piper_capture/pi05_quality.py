"""Qualify one newly committed Joy-Con episode; publish a self-contained v3 release."""
import argparse
import ctypes
import fcntl
import json
import os
import shutil
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace

import av
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .depth_sidecar import copy_depth_range
from .camera_timing import GLOBAL_HZ, SECOND_NS, global_rate_window
from .common import CAMERA_INFO, STATE_NAMES, STREAMS, canonical_task, write_json

FPS = 15
CAMERAS = ('global', 'wrist')
QUANTILES = ('q01', 'q10', 'q50', 'q90', 'q99')
THRESHOLDS = dict(
    joint_motion_rad=0.001,
    gripper_motion_m=0.0002,
    edge_buffer_frames=8,
    max_stationary_fraction=0.40,
    min_rgb_mean=0.12,
    max_rgb_mean=0.88,
    min_rgb_std=0.04,
    max_rgb_std=0.45,
    max_stale_fraction=0.01,
    max_repeated_fraction=0.01,
    min_global_hz=GLOBAL_HZ,
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def motion(state):
    delta = np.abs(np.diff(state, axis=0))
    moving = (delta[:, :6].max(axis=1) > THRESHOLDS['joint_motion_rad']) | (
        delta[:, 6] > THRESHOLDS['gripper_motion_m']
    )
    positions = np.flatnonzero(moving)
    lead = int(positions[0]) if len(positions) else len(moving)
    tail = int(len(moving) - 1 - positions[-1]) if len(positions) else len(moving)
    return dict(
        leading_frames=lead,
        trailing_frames=tail,
        leading_s=lead / FPS,
        trailing_s=tail / FPS,
        stationary_fraction=float(1 - moving.mean()),
    )


def camera_rate(events, name, proof, max_dt_ms):
    # All raw arrivals, including frames not selected by the 15 Hz sampler.
    t = events.loc[events.topic == STREAMS[name], ['receive_ns', 'header_ns']]
    lo, hi = int(proof.tick_ns.iloc[0]), int(proof.tick_ns.iloc[-1]) + round(1e9 / FPS)
    t = t[(t.receive_ns >= lo) & (t.receive_ns < hi)].drop_duplicates('header_ns')
    require(
        len(t) >= 2
        and (np.diff(t.receive_ns) > 0).all()
        and (t.header_ns > 0).all()
        and (np.diff(t.header_ns) > 0).all(),
        f'{name} missing or invalid camera event timestamps',
    )
    stamps = proof[name + '_matched_ns'].to_numpy()
    delays = proof.tick_ns.to_numpy() - stamps
    require(
        (stamps > 0).all() and (np.diff(stamps) >= 0).all() and (delays >= 0).all(),
        f'{name} invalid frame correspondence',
    )
    duration = (hi - lo) / 1e9
    # Count unique arrivals in complete five-second windows. Minimum exposes mid-demo stalls.
    counts = [
        int(((t.receive_ns >= start) & (t.receive_ns < start + 5_000_000_000)).sum())
        for start in range(lo, hi - 5_000_000_000 + 1, 5_000_000_000)
    ]
    return dict(
        unique_frames=len(t),
        received_hz=len(t) / duration,
        min_5s_hz=min(counts) / 5 if counts else None,
        stale_fraction=float(np.mean(delays > max_dt_ms * 1e6)),
        repeated_fraction=float(np.mean(np.diff(stamps) == 0)),
    )


def wrist_delivery(events, stream, start_ns, end_ns, max_dt_ms):
    # CameraInfo and Image have the same acquisition stamp on the D405.
    # Select interior stamps on the header clock, so arrival order at either
    # edge of the episode does not turn a delayed image into an apparent loss.
    window = events[events.header_ns.between(start_ns, end_ns, inclusive='left')]
    images = window[window.topic == STREAMS[stream]]
    image_stamps = set(images.header_ns)
    info_stamps = set(window.loc[window.topic == CAMERA_INFO[stream], 'header_ns'])
    gaps = dict(consecutive_sequence=0, skipped_sequence=0, unknown_sequence=0)
    last_header = last_seq = None
    observed_seq = 0
    for row in images.itertuples(index=False):
        seq = json.loads(row.metadata_json).get('dds', {}).get('publication_sequence_number')
        observed_seq += int(seq is not None)
        if last_header is not None and row.header_ns - last_header > max_dt_ms * 1e6:
            category = 'unknown_sequence'
            if seq is not None and last_seq is not None and seq > last_seq:
                category = 'consecutive_sequence' if seq == last_seq + 1 else 'skipped_sequence'
            gaps[category] += 1
        last_header, last_seq = row.header_ns, seq
    return dict(camera_info_stamps=len(info_stamps), image_stamps=len(image_stamps),
                info_without_image=len(info_stamps - image_stamps),
                image_without_info=len(image_stamps - info_stamps),
                images_with_publication_sequence=observed_seq,
                gap_threshold_ms=max_dt_ms, image_header_gaps=gaps)


def check_global_rate(events, proof):
    start = int(proof.tick_ns.iloc[0])
    end = int(proof.tick_ns.iloc[-1]) + round(SECOND_NS / FPS)
    images = events[(events.topic == STREAMS['global_rgb']) &
                    events.receive_ns.between(start - SECOND_NS, end + SECOND_NS)]
    images = images.drop_duplicates('header_ns')
    require(images.receive_ns.is_monotonic_increasing, 'C960 receive clock moved backwards')
    samples = [(row.receive_ns, row.header_ns,
                json.loads(row.metadata_json).get('dds', {}).get('publication_sequence_number'))
               for row in images.itertuples(index=False)]
    entire = global_rate_window(samples, start, end)
    width = 5 * SECOND_NS
    windows = [global_rate_window(samples, t, t + width)
               for t in range(start, end - width + 1, width)]
    rejection = next((w for w in [entire, *windows] if not w['passed']), None)
    return dict(passed=rejection is None, entire_episode=entire, full_windows=len(windows),
                verified_boundary_windows=sum(w['reason'] == 'verified_boundary_jitter' for w in windows),
                first_rejection=rejection)


def crop_video(source, destination, offset, count, full_length):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(source)) as container:
        stream = container.streams.video[0]
        # A fresh fragmented MP4 can omit nb_frames until the first shard merge.
        source_count = stream.frames
        if not source_count or stream.average_rate != FPS:
            source_count = 0
            for frame in container.decode(stream):
                require(frame.time is not None and abs(frame.time - source_count / FPS) < 0.0001,
                        f'Bad source time grid {source} at frame {source_count}')
                source_count += 1
        require(
            source_count == full_length
            and (stream.width, stream.height) == (640, 480),
            f'Bad source video {source}',
        )
    # Accurate input seek decodes up to the retained frame before starting a new closed GOP.
    subprocess.run(
        [
            'ffmpeg',
            '-nostdin',
            '-v',
            'error',
            '-n',
            '-ss',
            f'{offset/FPS:.9f}',
            '-i',
            str(source),
            '-map',
            '0:v:0',
            '-frames:v',
            str(count),
            '-an',
            '-c:v',
            'libx264',
            '-crf', '20',
            '-profile:v', 'high',
            '-g', str(FPS),
            '-bf', '0',
            '-movflags', '+faststart',
            '-preset',
            'veryfast',
            '-pix_fmt',
            'yuv420p',
            '-threads',
            '2',
            str(destination),
        ],
        check=True,
    )


def moov_before_mdat(path):
    """Read only top-level ISO BMFF headers, skipping box payloads."""
    size = path.stat().st_size
    with path.open('rb') as src:
        while src.tell() + 8 <= size:
            start = src.tell()
            length = int.from_bytes(src.read(4), 'big')
            box = src.read(4)
            if length == 1:
                length = int.from_bytes(src.read(8), 'big')
            elif length == 0:
                length = size - start
            require(src.tell() <= start + length <= size, f'Invalid MP4 box in {path}')
            if box in (b'moov', b'mdat'):
                return box == b'moov'
            src.seek(start + length)
    return False


def inspect_video(path, parquet_rows, rgb_accumulator):
    """Each exported shard holds one episode starting at local frame zero."""
    n = b_frames = 0
    keys = []
    time_grid = True
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        codec = stream.codec_context
        # For an MP4 AVCDecoderConfigurationRecord byte 1 is AVCProfileIndication.
        config = codec.extradata or b''
        gate = dict(codec=codec.name, profile=codec.profile,
                    profile_idc=config[1] if len(config) >= 4 and config[0] == 1 else None,
                    pix_fmt=codec.format.name, width=codec.width, height=codec.height)
        for frame in container.decode(stream):
            if frame.key_frame:
                keys.append(n)
            b_frames += int(frame.pict_type == av.video.frame.PictureType.B)
            time_grid &= frame.time is not None and abs(frame.time - n / FPS) < 0.0001
            pixels = frame.to_ndarray(format='rgb24')[::4, ::4].reshape(-1, 3)
            rgb_accumulator.update(pixels.astype(np.float64) / 255.0)
            n += 1
    gate.update(decoded_frames=n, parquet_rows=parquet_rows, keyframes=len(keys),
                max_gop=max((b - a for a, b in zip(keys, keys[1:] + [n])), default=None),
                first_frame_keyframe=bool(keys and keys[0] == 0), b_frames=b_frames,
                moov_before_mdat=moov_before_mdat(path), size_bytes=path.stat().st_size,
                time_grid_15hz=time_grid)
    checks = dict(codec=gate['codec'] == 'h264', profile=gate['profile'] == 'High' and gate['profile_idc'] == 100,
                  pix_fmt=gate['pix_fmt'] == 'yuv420p', dimensions=(gate['width'], gate['height']) == (640, 480),
                  frames=n == parquet_rows and n > 0, first_frame_keyframe=gate['first_frame_keyframe'],
                  max_gop=gate['max_gop'] is not None and gate['max_gop'] <= FPS,
                  b_frames=b_frames == 0, faststart=gate['moov_before_mdat'], time_grid=time_grid)
    gate['failures'] = [key for key, passed in checks.items() if not passed]
    gate['passed'] = not gate['failures']
    return gate


def rgb_statistics(accumulator, frames):
    # LeRobot stores one RGB statistic per channel, and its count is in frames.
    return {k: v.reshape(3, 1, 1) for k, v in accumulator.get_statistics().items()
            if k != 'count'} | {'count': np.array([frames])}


def check_quantiles(stats):
    for key in ('action', 'observation.state'):
        q = np.array([stats[key][name] for name in QUANTILES])
        require(q.shape == (len(QUANTILES), 7) and np.isfinite(q).all() and (np.diff(q, axis=0) >= 0).all(),
                'Invalid global quantiles for ' + key)


def load_stats_tool():
    # Only this offline worker imports the two unmodified v0.4.4 statistics modules.
    # The v3 recorder stays on its pinned dataset runtime. The Hub CLI also uploads;
    # call the official episode routine locally on exactly the retained numeric rows.
    import lerobot.datasets

    vendor = Path(__file__).resolve().parents[3] / 'vendor/lerobot-quantiles-v0.4.4/lerobot/datasets'
    if str(vendor) not in lerobot.datasets.__path__:
        lerobot.datasets.__path__ = [str(vendor), *lerobot.datasets.__path__]
    from lerobot.datasets.v30.augment_dataset_quantile_stats import process_single_episode

    return process_single_episode


def numeric_stats(table, features):
    from datasets import Dataset

    process_single_episode = load_stats_tool()

    class NumericEpisode:
        meta = SimpleNamespace(episodes=[dict(dataset_from_index=0, dataset_to_index=len(table))])

        def __init__(self):
            self.features = features
            self.rows = Dataset(table).with_format('torch')

        def __getitem__(self, index):
            return self.rows[index]

    return process_single_episode(NumericEpisode(), 0)


def prepare(bundle, status, root, report):
    info = json.loads((bundle / 'lerobot/meta/info.json').read_text())
    manifest = json.loads((bundle / 'manifest.json').read_text())
    require(
        info['codebase_version'] == 'v3.0'
        and info['fps'] == FPS
        and manifest['status'] == 'ready'
        and manifest['vector_order'] == STATE_NAMES
        and manifest['units'] == ['rad'] * 6 + ['m']
        and manifest['action_semantics'] == 'absolute_joint_targets_rad_and_absolute_gripper_opening_m',
        'Unexpected capture contract',
    )
    entries = [ep for ep in manifest['episodes'] if ep['request_id'] == status['request_id']]
    require(len(entries) == 1, 'Cannot identify newly saved episode')
    entry = entries[0]
    ep = entry['episode_index']
    report.update(
        source_episode=ep,
        request_id=entry['request_id'],
        result=entry.get('result'),
        label=entry.get('label'),
        action_semantics=manifest['action_semantics'],
        units=manifest['units'],
    )
    raw = bundle / 'lerobot'
    metadata = pd.read_parquet(raw / 'meta/episodes')
    matches = metadata[metadata.episode_index == ep]
    require(len(matches) == 1, 'Ambiguous episode metadata')
    meta = matches.iloc[0].to_dict()
    path = info['data_path'].format(
        chunk_index=meta['data/chunk_index'], file_index=meta['data/file_index']
    )
    table = pq.read_table(raw / path, filters=[('episode_index', '=', ep)])
    n = len(table)
    require(
        n >= 3
        and n == meta['length'] == entry['frames']
        and np.array_equal(
            table['index'], np.arange(meta['dataset_from_index'], meta['dataset_to_index'])
        )
        and np.array_equal(table['frame_index'], np.arange(n))
        and np.allclose(table['timestamp'], np.arange(n) / FPS, atol=1e-5, rtol=0),
        'Source row/metadata mismatch',
    )
    arrays = {k: np.asarray(table[k].to_pylist()) for k in table.column_names}
    for k, a in arrays.items():
        require(np.isfinite(a).all(), f'NaN/Inf in {k}')
    for k in ('observation.state', 'action'):
        require(
            arrays[k].shape == (n, 7)
            and info['features'][k]['names'] == STATE_NAMES
            and info['features'][k]['dtype'] == 'float32'
            and info['features'][k]['shape'] == [7],
            f'Unexpected field contract {k}',
        )
    tasks = pd.read_parquet(raw / 'meta/tasks.parquet')
    task = entry['task']
    require(
        list(meta['tasks']) == [task] and (arrays['task_index'] == tasks.loc[task, 'task_index']).all(),
        'Task lookup mismatch',
    )
    task = canonical_task(task)
    report.update(task=task, source_frames=n)
    before = motion(arrays['observation.state'])
    buffer = THRESHOLDS['edge_buffer_frames']
    a, b = max(0, before['leading_frames'] - buffer), n - max(0, before['trailing_frames'] - buffer)
    if before['stationary_fraction'] == 1:
        # Preserve diagnostic coverage for a fully static rejected demonstration.
        report['failures'].append('no_motion')
        a, b = 0, n
    count = b - a
    state, action = arrays['observation.state'][a:b], arrays['action'][a:b]
    require(count >= 3, 'Too few retained frames')
    after = motion(state)
    report.update(
        retained_source_range=[a, b], retained_frames=count, motion_raw=before, motion_clean=after
    )
    failures = report['failures']
    if after['stationary_fraction'] > THRESHOLDS['max_stationary_fraction']:
        failures.append('stationary_fraction')
    errors = {}
    widths = np.ptp(np.asarray(manifest['limits']), axis=1)
    require(widths.shape == (7,) and (widths > 0).all(), 'Invalid joint limits')
    for label, target in [('previous', state[:-2]), ('current', state[1:-1]), ('next', state[2:])]:
        diff = np.abs(action[1:-1] - target)
        errors[label] = dict(
            normalized_mae=float((diff / widths).mean()),
            arm_mae_rad=float(diff[:, :6].mean()),
            gripper_mae_m=float(diff[:, 6].mean()),
        )
    report['action_alignment'] = errors
    if not all(
        errors['next']['normalized_mae'] < errors[t]['normalized_mae'] for t in ('previous', 'current')
    ):
        failures.append('action_alignment')
    proof = pd.read_parquet(bundle / f'provenance/episode_{ep:06d}.parquet')
    require(
        len(proof) == n
        and np.array_equal(proof.frame_index, np.arange(n))
        and (proof.episode_index == ep).all()
        and (proof.request_id == status['request_id']).all()
        and (np.abs(np.diff(proof.tick_ns) - 1e9 / FPS) <= 1000).all(),
        'Source time grid/provenance mismatch',
    )
    for part in ('arm', 'gripper'):
        require(
            (proof[part + '_command_matched_ns'] <= proof.tick_ns).all(),
            'Future command in live capture',
        )
    session = Path(status['control_directory']).name
    events = pd.read_parquet(
        bundle / 'provenance/sessions' / session / 'events.parquet',
        columns=['topic', 'header_ns', 'receive_ns', 'metadata_json'],
        filters=[('topic', 'in', [STREAMS['global_rgb'], STREAMS['wrist_rgb'], STREAMS['depth'],
                                  CAMERA_INFO['wrist_rgb'], CAMERA_INFO['depth']])],
    )
    report['wrist_delivery'] = {
        stream: wrist_delivery(events, stream, int(proof.tick_ns.iloc[0]),
                               int(proof.tick_ns.iloc[-1]) + round(1e9 / FPS),
                               entry['sync_config']['max_dt_ms'])
        for stream in ('wrist_rgb', 'depth')
    }
    table = table.slice(a, count)
    for k, v in dict(
        frame_index=np.arange(count),
        index=np.arange(count),
        timestamp=np.arange(count) / FPS,
        episode_index=np.zeros(count, dtype=int),
        task_index=np.zeros(count, dtype=int),
    ).items():
        table = table.set_column(
            table.schema.get_field_index(k), k, pa.array(v, type=table.schema.field(k).type)
        )
    load_stats_tool()
    from .lerobot_export import official_api

    reader = official_api('v3.0')
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

    clean = LeRobotDatasetMetadata.create(
        manifest['repo_id'], FPS, info['features'], info['robot_type'], root=root
    )
    clean.save_episode_tasks([task])
    depth_root = root.parent / 'depth'
    depth = copy_depth_range(bundle / 'depth', depth_root, ep, a, count, 0, FPS)
    require(np.array_equal(depth['tick_ns'], proof.tick_ns.iloc[a:b]), 'Depth/RGB sample times differ')
    pq.write_table(depth, depth_root / 'index.parquet', compression='zstd')
    report['depth_valid_frames'] = sum(depth['valid'].to_pylist())
    if not report['depth_valid_frames']:
        failures.append('depth.no_valid_frames')

    refs = {'data/chunk_index': 0, 'data/file_index': 0}
    data_path = root / clean.data_path.format(chunk_index=0, file_index=0)
    data_path.parent.mkdir(parents=True)
    pq.write_table(table, data_path)
    from lerobot.datasets.compute_stats import RunningQuantileStats

    parquet_rows = pq.ParquetFile(data_path).metadata.num_rows
    stats = numeric_stats(pq.read_table(data_path), info['features'])
    report['cameras'] = {}
    for cam in CAMERAS:
        key, name = 'observation.images.' + cam, cam + '_rgb'
        prefix = 'videos/' + key + '/'
        require(
            info['features'][key]['dtype'] == 'video'
            and info['features'][key]['shape'] == [480, 640, 3],
            'Unexpected image feature ' + key,
        )
        chunk, file = meta[prefix + 'chunk_index'], meta[prefix + 'file_index']
        shared = metadata[
            (metadata[prefix + 'chunk_index'] == chunk) & (metadata[prefix + 'file_index'] == file)
        ]
        cursor = 0
        for _, row in shared.sort_values(prefix + 'from_timestamp').iterrows():
            require(
                abs(row[prefix + 'from_timestamp'] * FPS - cursor) < 0.001, 'Video range gap/overlap'
            )
            cursor += row['length']
            require(abs(row[prefix + 'to_timestamp'] * FPS - cursor) < 0.001, 'Video length mismatch')
        src = raw / info['video_path'].format(video_key=key, chunk_index=chunk, file_index=file)
        dst = root / info['video_path'].format(video_key=key, chunk_index=0, file_index=0)
        crop_video(
            src, dst, round(meta[prefix + 'from_timestamp'] * FPS) + a, count, cursor
        )
        accumulator = RunningQuantileStats()
        video_gate = inspect_video(dst, parquet_rows, accumulator)
        failures.extend(f'{cam}.video.{reason}' for reason in video_gate['failures'])
        stats[key] = rgb_statistics(accumulator, video_gate['decoded_frames'])
        mean, std = (stats[key][v].ravel() for v in ('mean', 'std'))
        camera = camera_rate(events, name, proof, entry['sync_config']['max_dt_ms'])
        camera.update(rgb_mean=mean.tolist(), rgb_std=std.tolist(), decoded_frames=video_gate['decoded_frames'], video_gate=video_gate)
        report['cameras'][cam] = camera
        if cam == 'global':
            camera['rate_gate'] = check_global_rate(events, proof)
            if not camera['rate_gate']['passed']:
                failures.append('global.raw_hz')
        for metric in ('stale_fraction', 'repeated_fraction'):
            if camera[metric] > THRESHOLDS['max_' + metric]:
                failures.append(cam + '.' + metric)
        if np.any(mean < THRESHOLDS['min_rgb_mean']) or np.any(mean > THRESHOLDS['max_rgb_mean']):
            failures.append(cam + '.brightness')
        if np.any(std < THRESHOLDS['min_rgb_std']) or np.any(std > THRESHOLDS['max_rgb_std']):
            failures.append(cam + '.contrast')
        refs.update(
            {
                prefix + 'from_timestamp': 0.0,
                prefix + 'to_timestamp': count / FPS,
                prefix + 'chunk_index': 0,
                prefix + 'file_index': 0,
            }
        )
    for key, values in stats.items():
        require(all(np.isfinite(v).all() for v in values.values()), 'Nonfinite statistics for ' + key)
    refs.update(label=entry.get('label') or '', result=entry.get('result') or '')
    clean.save_episode(0, count, [task], stats, refs)
    saved = json.loads((root / 'meta/stats.json').read_text())
    check_quantiles(saved)
    dataset = reader(manifest['repo_id'], root=root, video_backend='pyav')
    require(
        len(dataset) == dataset.meta.episodes[0]['length'] == count, 'Official loader length mismatch'
    )
    for i in (0, count - 1):
        item = dataset[i]
        require(
            item['task'] == task
            and all(tuple(item['observation.images.' + cam].shape) == (3, 480, 640) for cam in CAMERAS),
            'Official loader sample mismatch',
        )


def qualify(session):
    status = json.loads((session / 'compact_status.json').read_text())
    require(
        status['status'] == 'complete' and status['outcome'] == 'stop', 'Expected a committed episode'
    )
    bundle = Path(status['dataset']).resolve()
    with (bundle / '.writer.lock').open('rb') as source_lock:
        fcntl.flock(source_lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        entries = json.loads((bundle / 'manifest.json').read_text())['episodes']
        require(any(ep['request_id'] == status['request_id'] for ep in entries), 'Source episode no longer exists')
        return qualify_locked(session, bundle, status) in ('passed', 'existing')


def qualify_locked(session, bundle, status, skip_rejected=False):
    output = session / 'pi05_quality'
    require(
        not output.resolve().is_relative_to(bundle), 'Quality output must be outside the raw bundle'
    )
    output.mkdir(exist_ok=True)
    report = dict(thresholds=THRESHOLDS, failures=[], source=str(bundle))
    with (output / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        existing = (output / 'lerobot').exists()
        report_path = output / 'report.json'
        prior = json.loads(report_path.read_text()) if report_path.is_file() else {}
        if prior.get('request_id'):
            require(prior['request_id'] == status['request_id'] and Path(prior['source']).resolve() == bundle,
                    'Output collision')
        if existing:
            require(prior.get('passed') and prior.get('request_id') == status['request_id'], 'Output collision')
            if ((output / 'depth/index.parquet').is_file() and
                    all(prior['cameras'][cam].get('video_gate', {}).get('passed') for cam in CAMERAS)):
                return 'existing'
        elif (skip_rejected and prior.get('request_id') == status['request_id'] and
              prior.get('passed') is False and prior.get('failures') and not prior.get('error')):
            return 'previous_rejection'
        try:
            with tempfile.TemporaryDirectory(prefix='.pi05-quality-', dir=session) as tmp:
                stage = Path(tmp)
                prepare(bundle, status, stage / 'lerobot', report)
                report['passed'] = not report['failures']
                if report['passed']:
                    write_json(stage / 'report.json', report)
                    # Keep the same lock inode when atomically publishing RGB, depth and report.
                    require({p.name for p in output.iterdir()} <=
                            {'.lock', 'report.json', 'lerobot', 'depth', 'reexport_error.json'},
                            f'Unexpected files in {output}; cannot replace this directory')
                    shutil.copymode(output, stage)
                    os.link(output / '.lock', stage / '.lock')
                    swap = ctypes.CDLL(None, use_errno=True).renameat2
                    if swap(-100, os.fsencode(stage), -100, os.fsencode(output), 2):
                        raise OSError(ctypes.get_errno(), 'Cannot publish qualified episode')
                else:
                    write_json(output / ('reexport_error.json' if existing else 'report.json'), report)
        except Exception as exc:
            report.update(passed=False, error=f'{type(exc).__name__}: {exc}')
            write_json(output / ('reexport_error.json' if existing else 'report.json'), report)
            raise
    return 'passed' if report['passed'] else 'rejected'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path)
    args = parser.parse_args()
    raise SystemExit(0 if qualify(args.session.resolve()) else 2)
