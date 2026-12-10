"""Bounded RGB encoder backend for the pinned *official* LeRobot writers.

Only the image sink and image statistics are adapted. create/add_frame/save_episode,
tables, tasks, video layout, metadata and append semantics belong to LeRobot.
No PNG RGB spool, raw RGB bag, network upload, or robot command is created here.
"""
from contextlib import contextmanager
import fcntl
import importlib
import json
import os
from pathlib import Path
import shutil
import uuid

import av
import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq

from .common import STATE_NAMES, data_path, write_json
from .lerobot_export import official_api, LEROBOT_REV, V3_REV

IMAGE_KEYS = {'global_rgb': 'observation.images.global', 'wrist_rgb': 'observation.images.wrist'}
VECTOR_FEATURES = {
    'observation.state': (7, STATE_NAMES), 'action': (7, STATE_NAMES),
    'observation.joint_velocity': (6, STATE_NAMES[:6]),
    'observation.ee_pose': (7, ['x', 'y', 'z', 'qx', 'qy', 'qz', 'qw']),
}
LIMITS = np.array([[-2.617994, 2.617994], [0, 3.141593], [-2.967060, 0],
                   [-1.745330, 1.745330], [-1.221731, 1.221731], [-2.967060, 2.967060], [0, .1]])


def validate_packet(packet):
    for key, (size, _) in VECTOR_FEATURES.items():
        values = np.asarray(packet[key])
        if values.shape != (size,) or not np.isfinite(values).all():
            raise ValueError(f'{key}: expected {size} finite measured/command values')
    for key in ('observation.state', 'action'):
        margin = np.array([.03] * 6 + [.002]) if key == 'observation.state' else 1e-5
        values = np.asarray(packet[key])
        if np.any(values < LIMITS[:, 0] - margin) or np.any(values > LIMITS[:, 1] + margin):
            raise ValueError(key + ' outside PiPER joint/gripper limits')
    if abs(np.linalg.norm(packet['observation.ee_pose'][3:]) - 1) > .02:
        raise ValueError('Invalid measured TCP quaternion')
    if not packet.get('task', '').strip():
        raise ValueError('A non-empty natural language task is required')
    for name in IMAGE_KEYS:
        image = np.asarray(packet['images'][name])
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError('RGB must be HWC uint8: ' + name)
        if any(d % 2 for d in image.shape[:2]):
            raise ValueError('H.264 yuv420p requires even image dimensions')
    depth = packet.get('depth')
    if depth is not None and (depth.dtype != np.uint16 or depth.ndim != 2):
        raise ValueError('Depth must remain original uint16; no quantization is allowed')


class VideoSink:
    def __init__(self, path, shape, fps, crf, preset, codec):
        av.logging.set_level(av.logging.ERROR)
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=False)
        self.container = av.open(str(path), 'w', options={'movflags': 'frag_keyframe+empty_moov+default_base_moof'})
        self.stream = self.container.add_stream(codec, rate=fps,
            options={'crf': str(crf), 'preset': preset, 'tune': 'zerolatency'})
        self.stream.width, self.stream.height = shape[1], shape[0]
        self.stream.pix_fmt = 'yuv420p'
        self.stream.gop_size = fps
        self.stream.codec_context.max_b_frames = 0
        self.shape = tuple(shape)
        self.count = 0
        self.low = np.full(3, np.inf)
        self.high = np.full(3, -np.inf)
        self.sums = np.zeros(3)
        self.squares = np.zeros(3)
        self.pixels = 0

    def add(self, image):
        if tuple(image.shape) != self.shape:
            raise ValueError('Camera resolution changed during an episode')
        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(image), format='rgb24')
        frame.pts = self.count
        for packet in self.stream.encode(frame):
            self.container.mux(packet)
        # Same purpose/shapes as official RGB statistics, accumulated without an
        # episode-sized image array. Every frame, spatially subsampled to ~150px.
        stride = max(1, max(image.shape[:2]) // 150)
        pixels = image[::stride, ::stride].reshape(-1, 3).astype(np.float64) / 255
        self.low = np.minimum(self.low, pixels.min(axis=0))
        self.high = np.maximum(self.high, pixels.max(axis=0))
        self.sums += pixels.sum(axis=0)
        self.squares += (pixels * pixels).sum(axis=0)
        self.pixels += len(pixels)
        self.count += 1

    def close(self):
        if self.container is not None:
            try:
                for packet in self.stream.encode():
                    self.container.mux(packet)
            finally:
                self.container.close()
                self.container = None

    def stats(self):
        mean = self.sums / self.pixels
        return {k: v.reshape(3, 1, 1) for k, v in {
            'min': self.low, 'max': self.high, 'mean': mean,
            'std': np.sqrt(np.maximum(0, self.squares / self.pixels - mean * mean))}.items()} | {
                'count': np.array([self.count])}


def streaming_class(version):
    upstream = official_api(version)

    class StreamingLeRobotDataset(upstream):
        def _save_image(self, image, fpath):
            key = next(k for k in self.meta.video_keys if k in Path(fpath).parts)
            if key not in self.rgb_sinks:
                self.rgb_sinks[key] = VideoSink(self.pending / key / 'stream.mp4', image.shape,
                    self.fps, self.encoding['crf'], self.encoding['preset'], self.encoding['codec'])
            self.rgb_sinks[key].add(image)

        def _encode_temporary_episode_video(self, video_key, episode_index):
            # v3: upstream moves/concatenates this video and owns all offsets.
            return self.rgb_sinks[video_key].path

        def encode_episode_videos(self, episode_index):
            # v2.1: upstream save_episode calls this hook after table/stat writes.
            paths = {}
            for key, sink in self.rgb_sinks.items():
                target = self.root / self.meta.get_video_file_path(episode_index, key)
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    raise ValueError('Refusing to replace an existing episode video')
                sink.path.replace(target)
                paths[key] = str(target)
            return paths

    return StreamingLeRobotDataset


@contextmanager
def streaming_stats(dataset):
    """Scoped compatibility hook; upstream numerical statistics stay unchanged."""
    module = importlib.import_module(type(dataset).__mro__[1].__module__)
    original = module.compute_episode_stats

    def compute(data, features):
        numeric = {k: v for k, v in data.items() if features[k]['dtype'] != 'video'}
        return original(numeric, features) | {k: sink.stats() for k, sink in dataset.rgb_sinks.items()}

    module.compute_episode_stats = compute
    try:
        yield
    finally:
        module.compute_episode_stats = original


class ParquetJournal:
    """Small bounded batches; all original stream stamps, no RGB pixel copies."""
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.writer = None
        self.rows = []

    def add(self, row):
        self.rows.append(row)
        if len(self.rows) >= 256:
            self.flush()

    def flush(self):
        if not self.rows:
            return
        # Explicit strings avoid schema drift between empty/non-empty JSON.
        table = pa.Table.from_pylist(self.rows)
        if self.writer is None:
            self.writer = pq.ParquetWriter(self.path, table.schema, compression='zstd')
        self.writer.write_table(table)
        self.rows.clear()

    def close(self):
        self.flush()
        if self.writer is not None:
            self.writer.close()


class CompactDataset:
    """One process owns an append lock. Only explicitly uncommitted data can discard."""
    def __init__(self, bundle, repo_id='local/piper_vla', version='openpi-v2.1', fps=15,
                 crf=20, preset='veryfast', codec='libx264', synthetic=False, config=None):
        if len(repo_id.split('/')) != 2 or any(p in ('', '.', '..') for p in repo_id.split('/')):
            raise ValueError('repo_id must be owner/name')
        self.bundle = data_path(bundle)
        self.bundle.mkdir(parents=True, exist_ok=True)
        self.lock = (self.bundle / '.writer.lock').open('a')
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.lock.close()
            raise RuntimeError('Another writer owns this dataset')
        self.root = self.bundle / 'lerobot'
        self.version, self.repo_id, self.fps = version, repo_id, int(fps)
        self.encoding = {'codec': codec, 'crf': crf, 'preset': preset, 'pixel_format': 'yuv420p'}
        self.dataset = None
        self.writer_class = None
        self.pending = None
        self.frame_journal = None
        self.rows, self.depth_rows = [], []
        self.synthetic = bool(synthetic)
        self.config = config or {}
        self.manifest_path = self.bundle / 'manifest.json'
        if self.manifest_path.exists():
            self.manifest = json.loads(self.manifest_path.read_text())
            for key, value in [('format', version), ('repo_id', repo_id), ('fps', fps), ('synthetic', bool(synthetic))]:
                if self.manifest[key] != value:
                    raise ValueError(f'Append rejected: {key} differs from existing dataset')
            if self.manifest.get('status') != 'ready':
                raise ValueError('Unfinished prior write: inspect .pending and manifest; refusing automatic overwrite')
        else:
            if self.root.exists():
                raise ValueError('Existing dataset has no compact manifest; refusing to adopt/overwrite it')
            self.manifest = dict(schema_version=1, format=version, repo_id=repo_id, fps=fps,
                synthetic=self.synthetic, encoding=self.encoding, episodes=[], status='ready',
                lerobot_revision=V3_REV if version == 'v3.0' else LEROBOT_REV,
                vector_order=STATE_NAMES, units=['rad'] * 6 + ['m'],
                action_semantics='absolute_joint_targets_rad_and_absolute_gripper_opening_m',
                action_source='actual published /control/joint_states, /control/move_j or /control/move_js; not proof of motor acceptance',
                action_alignment='latest published targets at sample time, held until updated' if self.config.get('live') else 'first actual command at/after latest matched observation; bounded lookahead; never feedback-derived',
                joint_velocity='six measured JointState.velocity values, rad/s; no gripper velocity inferred',
                ee_pose='driver /feedback/tcp_pose: x,y,z metres; qx,qy,qz,qw; frame_id preserved in provenance',
                limits=LIMITS.tolist(), config=self.config,
                rgb_statistics='online spatially subsampled moments over every source RGB frame; official numeric stats',
                api='official LeRobotDataset.create/add_frame/save_episode; streaming image sink subclass, no schema fork')
            write_json(self.manifest_path, self.manifest)

    def prepare_writer(self):
        if self.writer_class is None:
            self.writer_class = streaming_class(self.version)
            if self.root.exists():
                if self.version == 'v3.0' and not self.manifest['episodes']:
                    # Discarding the first demo leaves only LeRobot.create's info.json.
                    # Its reader expects tables that are first written by save_episode.
                    info_path = self.root / 'meta/info.json'
                    if set(self.root.rglob('*')) == {info_path.parent, info_path}:
                        info = json.loads(info_path.read_text())
                        if info.get('total_episodes') == 0 and info.get('total_frames') == 0:
                            info_path.unlink()
                            info_path.parent.rmdir()
                            self.root.rmdir()
                            return
                    raise ValueError(f'零条已保存示范，但目录含其他数据，请检查 {self.root}')
                self.dataset = self.writer_class(self.repo_id, root=self.root, video_backend='pyav')

    def _begin(self, packet):
        self.prepare_writer()
        features = {k: {'dtype': 'float32', 'shape': (n,), 'names': names}
                    for k, (n, names) in VECTOR_FEATURES.items()}
        for name, key in IMAGE_KEYS.items():
            features[key] = {'dtype': 'video', 'shape': packet['images'][name].shape,
                             'names': ['height', 'width', 'channel']}
        if self.dataset is None:
            self.dataset = self.writer_class.create(self.repo_id, root=self.root, fps=self.fps,
                robot_type='piper_single_arm', features=features, use_videos=True, video_backend='pyav')
        else:
            for key, spec in features.items():
                got = self.dataset.features.get(key)
                if not got or tuple(got['shape']) != tuple(spec['shape']) or got['dtype'] != spec['dtype']:
                    raise ValueError('Append rejected: dataset feature/resolution mismatch: ' + key)
        self.pending = self.bundle / '.pending' / uuid.uuid4().hex
        self.pending.mkdir(parents=True, exist_ok=False)
        (self.pending / 'depth').mkdir()
        self.frame_journal = (self.pending / 'frames.jsonl').open('x')
        self.dataset.pending = self.pending
        self.dataset.encoding = self.encoding
        self.dataset.rgb_sinks = {}
        self.rows, self.depth_rows = [], []
        self.manifest.update(status='recording', pending=str(self.pending))
        write_json(self.manifest_path, self.manifest)

    def add(self, packet):
        validate_packet(packet)
        if self.rows and (packet['task'] != self.rows[-1]['task'] or
                abs(packet['tick_ns'] - self.rows[-1]['tick_ns'] - 1e9 / self.fps) > 1000):
            if self.config.get('live'):
                raise ValueError('Task or sampling grid changed inside an open episode')
            self.finish(reason='task_change_or_time_gap')
        if self.pending is None:
            self._begin(packet)
        ep = self.dataset.meta.total_episodes
        frame = len(self.rows)
        values = {key: np.asarray(packet[key], dtype=np.float32) for key in VECTOR_FEATURES}
        values.update({key: packet['images'][name] for name, key in IMAGE_KEYS.items()})
        values['task'] = packet['task']
        self.dataset.add_frame(values)
        provenance = dict(packet['source'], episode_index=ep, frame_index=frame,
            tick_ns=int(packet['tick_ns']), dataset_timestamp=frame / self.fps,
            task=packet['task'], request_id=packet.get('request_id', 'offline'))
        self.rows.append(provenance)
        calibration = json.loads(json.dumps(packet.get('calibration', {})))
        for info in calibration.get('cameras', {}).values():
            # Intrinsics/extrinsics are versioned by value, not by the changing
            # per-frame CameraInfo stamp (all original stamps remain journaled).
            info.get('header', {}).pop('stamp', None)
        calibration['camera_info_timestamps'] = 'original CameraInfo messages in provenance/sessions/*/events.parquet'
        import hashlib
        calibration_id = hashlib.sha256(json.dumps(calibration, sort_keys=True).encode()).hexdigest()[:20]
        path = self.bundle / 'depth/calibration' / (calibration_id + '.json')
        if not path.exists():
            write_json(path, calibration)
        valid = packet.get('depth') is not None
        relative = f'episode_{ep:06d}/frame_{frame:06d}.png'
        if valid:
            Image.fromarray(packet['depth']).save(self.pending / 'depth' / f'frame_{frame:06d}.png', compress_level=1)
        self.depth_rows.append(dict(episode_index=ep, frame_index=frame, rgb_frame_index=frame,
            dataset_timestamp=frame / self.fps, tick_ns=int(packet['tick_ns']),
            valid=valid, invalid_reason=packet.get('depth_reason', '') if not valid else '',
            path=relative if valid else '', calibration_id=calibration_id,
            header_ns=int(packet['source'].get('depth_header_ns', 0)),
            receive_ns=int(packet['source'].get('depth_receive_ns', 0)),
            matched_ns=int(packet['source'].get('depth_matched_ns', 0))))
        # Crash audit for uncommitted numeric data. Image bytes are never copied
        # here; this small journal is removed only after successful API commit.
        pending_row = dict(provenance, depth=self.depth_rows[-1],
            vectors={key: np.asarray(packet[key]).tolist() for key in VECTOR_FEATURES})
        self.frame_journal.write(json.dumps(pending_row, ensure_ascii=False, allow_nan=False) + '\n')
        self.frame_journal.flush()

    def finish(self, discard=False, reason='operator_stop', result=None, label=None, quality_session=None):
        if self.pending is None:
            return None
        for sink in self.dataset.rgb_sinks.values():
            sink.close()
        self.frame_journal.close()
        self.frame_journal = None
        count = len(self.rows)
        if discard or count < 2:
            # Only this writer's uncommitted UUID directory is removed.
            self.dataset.episode_buffer = self.dataset.create_episode_buffer()
            shutil.rmtree(self.pending)
            self.pending = None
            self.rows, self.depth_rows = [], []
            self.prune_empty_image_dirs()
            self.manifest.update(status='ready', pending=None)
            write_json(self.manifest_path, self.manifest)
            return {'discarded': count, 'reason': reason if discard else 'single_frame_not_a_trajectory'}
        ep = int(self.dataset.meta.total_episodes)
        self.manifest.update(status='committing')
        write_json(self.manifest_path, self.manifest)
        with streaming_stats(self.dataset):
            self.dataset.save_episode()
        target = self.bundle / 'depth' / f'episode_{ep:06d}'
        if target.exists():
            raise ValueError('Depth episode collision; refusing to overwrite')
        (self.pending / 'depth').replace(target)
        sidecar = self.bundle / 'provenance' / f'episode_{ep:06d}.parquet'
        sidecar.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(self.rows), sidecar, compression='zstd')
        index = self.bundle / 'depth/index.parquet'
        new_table = pa.Table.from_pylist(self.depth_rows)
        if index.exists():
            new_table = pa.concat_tables([pq.read_table(index), new_table])
        temporary = index.with_suffix('.parquet.tmp')
        pq.write_table(new_table, temporary, compression='zstd')
        temporary.replace(index)
        entry = dict(episode_index=ep, frames=count, duration_s=count / self.fps,
            task=self.rows[0]['task'], reason=reason, request_id=self.rows[0]['request_id'],
            source_start_ns=self.rows[0]['tick_ns'], source_end_ns=self.rows[-1]['tick_ns'],
            depth_valid=sum(row['valid'] for row in self.depth_rows), encoding=self.encoding, sync_config=self.config)
        if result is not None:
            entry['result'] = result
        if label is not None:
            entry['label'] = label
        if quality_session is not None:
            entry['quality_session'] = quality_session
        self.manifest['episodes'].append(entry)
        self.manifest.update(status='ready', pending=None)
        write_json(self.manifest_path, self.manifest)
        write_json(self.bundle / 'depth/metadata.json', dict(schema_version=1, encoding='16UC1',
            dtype='uint16', lossless=True, layout='episode_{episode_index:06d}/frame_{frame_index:06d}.png',
            scale_and_cameras='calibration/<calibration_id>.json; includes intrinsics, distortion, scale and alignment',
            missing='valid=false, empty path and explicit reason; never fill fake pixels',
            indexed_by=['episode_index', 'frame_index'], training_dependency=False))
        shutil.rmtree(self.pending)
        self.pending = None
        self.rows, self.depth_rows = [], []
        self.prune_empty_image_dirs()
        return entry

    def prune_empty_image_dirs(self):
        # add_frame creates temporary directories even when the streaming sink
        # writes no PNGs. Remove empty directories only; never delete any file.
        root = self.root / 'images'
        if root.is_dir():
            for path in sorted(root.rglob('*'), key=lambda p: len(p.parts), reverse=True):
                if path.is_dir() and not any(path.iterdir()):
                    path.rmdir()
            if not any(root.iterdir()):
                root.rmdir()

    def close(self):
        if self.frame_journal is not None:
            self.frame_journal.close()
            self.frame_journal = None
        if self.dataset is not None:
            for sink in getattr(self.dataset, 'rgb_sinks', {}).values():
                sink.close()
            self.dataset.stop_image_writer()
            if hasattr(self.dataset, 'finalize'):
                self.dataset.finalize()
        fcntl.flock(self.lock, fcntl.LOCK_UN)
        self.lock.close()
