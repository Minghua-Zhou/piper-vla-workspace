"""Offline, local-only writers using the official version-specific LeRobot APIs."""
import importlib
import json
import os
import importlib.metadata
from pathlib import Path

import numpy as np
from PIL import Image

from .common import DATA_ROOT, STATE_NAMES, data_path, write_json

LEROBOT_REV = '0cf864870cf29f4738d3ade893e6fd13fbd7cdb5'
V3_REV = '33cad37054c2b594ceba57463e8f11ee374fa93c'
IMAGE_KEYS = {'wrist_rgb': 'observation.images.wrist', 'global_rgb': 'observation.images.overview'}
SEMANTICS = 'absolute_joint_rad_and_absolute_gripper_width_m'


def complete_runs(rows, fps=None):
    """An uninterrupted demonstration is one episode; gaps/tasks/cuts start new runs."""
    runs, current = [], []
    for row in rows:
        valid = row.get('action') is not None and bool(row.get('task', '').strip())
        adjacent = not current or (row['tick_index'] == current[-1]['tick_index'] + 1
            and row.get('segment_index') == current[-1].get('segment_index')
            and row['task'] == current[-1]['task'])
        if adjacent and current and fps:
            adjacent = abs(row['timestamp_ns'] - current[-1]['timestamp_ns'] - 1e9 / fps) <= 1000
        if current and (not valid or not adjacent):
            if len(current) >= 2:
                runs.append(current)
            current = []
        if valid:
            current.append(row)
    if len(current) >= 2:
        runs.append(current)
    return runs


def official_api(version):
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['HF_DATASETS_OFFLINE'] = '1'
    path = 'lerobot.datasets.lerobot_dataset' if version == 'v3.0' else 'lerobot.common.datasets.lerobot_dataset'
    module = importlib.import_module(path)
    expected = 'v3.0' if version == 'v3.0' else 'v2.1'
    if module.CODEBASE_VERSION != expected:
        raise RuntimeError(f'Expected {expected}, got {module.CODEBASE_VERSION}; use the matching dataset Python environment')
    from .lerobot_compat import install_pyav19_bridge
    install_pyav19_bridge(module)
    return module.LeRobotDataset


def check_vector(row):
    if row['state']['names'] != STATE_NAMES or row['action']['names'] != STATE_NAMES:
        raise ValueError('Unexpected state/action order')
    if row['state']['joint_unit'] != 'rad' or row['state']['gripper_unit'] != 'm':
        raise ValueError('Unexpected measured state units')
    if row['action']['semantics'] != SEMANTICS:
        raise ValueError('Unexpected command semantics')
    for key in ('state', 'action'):
        v = np.asarray(row[key]['values'], dtype=np.float32)
        if v.shape != (7,) or not np.isfinite(v).all():
            raise ValueError(f'Invalid {key}: expected seven finite values')
    for part in ('arm', 'gripper'):
        if row['action'][part + '_age_ns'] < 0:
            raise ValueError('Future commands are forbidden')


def convert(args):
    version = getattr(args, 'format', 'v3.0')
    mode = getattr(args, 'image_mode', None) or ('video' if version == 'v3.0' else 'image')
    if not args.repo_id or len(args.repo_id.split('/')) != 2 or any(p in ('', '.', '..') for p in args.repo_id.split('/')):
        raise ValueError('--repo-id must be owner/name')
    default = data_path(getattr(args, 'data_root', DATA_ROOT)) / ('lerobot' if version == 'v3.0' else 'lerobot_openpi') / args.repo_id
    output = data_path(args.output or default)
    if output.exists():
        raise ValueError('Refusing to overwrite dataset: ' + str(output))
    exports, segments, fps, kinds = [], [], None, set()
    seen = set()
    for directory in args.export_dirs:
        root = data_path(directory)
        if root in seen:
            raise ValueError('Duplicate source export: ' + str(root))
        seen.add(root)
        report = json.loads((root / 'export_report.json').read_text())
        if report.get('schema_version', 1) < 2:
            raise ValueError('Re-run piper_capture export on the raw episode to audit clock discontinuities: ' + str(root))
        if report.get('source_status') not in ('complete', 'legacy_unspecified'):
            raise ValueError('Source recording did not finish cleanly: ' + str(root))
        kinds.add(bool(report.get('synthetic')))
        rows = [json.loads(line) for line in (root / 'samples.jsonl').open()]
        rate = report['fps']
        if not rate or not np.isfinite(rate) or int(rate) != rate:
            raise ValueError('LeRobot requires uniform positive integer FPS; re-export with --fps 15')
        if fps is not None and fps != rate:
            raise ValueError('Different FPS across input exports')
        fps = int(rate)
        if report['action_coverage']['unsupported_or_invalid_event_ids']:
            raise ValueError('Unsupported/invalid command events; cannot assert joint action semantics: ' + str(root))
        runs = complete_runs(rows, fps)
        segments.extend((root, run) for run in runs)
        exports.append({'export': str(root), 'samples': len(rows), 'segments': len(runs),
                        'frames_used': sum(map(len, runs)), 'skipped_frames': len(rows) - sum(map(len, runs)),
                        'synthetic': bool(report.get('synthetic')), 'alignment_report': report})
    if len(kinds) > 1:
        raise ValueError('Synthetic test fixtures must never be mixed with real demonstrations')
    if not segments:
        rejection = {'status': 'rejected_missing_demonstration',
            'reason': 'No >=2 consecutive frames with both actual arm and gripper commands, state, images and task. Feedback is never an action label.',
            'inputs': exports, 'output_not_created': str(output)}
        write_json(output.parent / (output.name + '_rejected.json'), rejection)
        raise ValueError(rejection['reason'])
    features = {k: {'dtype': 'float32', 'shape': (7,), 'names': STATE_NAMES} for k in ('observation.state', 'action')}
    for name, key in IMAGE_KEYS.items():
        obs = segments[0][1][0]['observation'][name]
        features[key] = {'dtype': mode, 'shape': (obs['height'], obs['width'], 3),
                         'names': ['height', 'width', 'channel']}
    # Check labels and dimensions before creating training data.
    for root, run in segments:
        for row in run:
            check_vector(row)
            for name, key in IMAGE_KEYS.items():
                with Image.open(root / row['observation'][name]['path']) as im:
                    if (im.height, im.width, 3) != features[key]['shape']:
                        raise ValueError('Image resolution changed within dataset')
                    if mode == 'video' and (im.width % 2 or im.height % 2 or min(im.size) < 64):
                        raise ValueError('Official AV1 video mode needs even dimensions >=64; use --image-mode image for smaller images')
    LeRobotDataset = official_api(version)
    dataset = LeRobotDataset.create(repo_id=args.repo_id, root=output, robot_type='piper_single_arm',
                                    fps=fps, features=features, use_videos=mode == 'video', video_backend='pyav')
    mapping = []
    try:
        for segment_index, (root, run) in enumerate(segments):
            for index, row in enumerate(run):
                frame = {'observation.state': np.asarray(row['state']['values'], dtype=np.float32),
                         'action': np.asarray(row['action']['values'], dtype=np.float32), 'task': row['task']}
                for name, key in IMAGE_KEYS.items():
                    with Image.open(root / row['observation'][name]['path']) as im:
                        frame[key] = np.array(im.convert('RGB'))
                dataset.add_frame(frame)
                mapping.append({'lerobot_episode_index': segment_index, 'frame_index': index,
                                'export': str(root), 'source': row})
            dataset.save_episode()
    finally:
        # Modern releases buffer footers; the documented 33cad API predates
        # finalize() and writes each save_episode synchronously.
        if hasattr(dataset, 'finalize'):
            dataset.finalize()
        dataset.stop_image_writer()
    with (output / 'source_mapping.jsonl').open('w') as out:
        for row in mapping:
            out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    report = {'status': 'written_pending_readback', 'repo_id': args.repo_id, 'root': str(output),
        'codebase_version': 'v3.0' if version == 'v3.0' else 'v2.1',
        'lerobot_revision': V3_REV if version == 'v3.0' else LEROBOT_REV,
        'fps': fps, 'frames': len(mapping), 'episodes': len(segments), 'inputs': exports,
        'synthetic': kinds == {True}, 'image_mode': mode, 'features': features,
        'vector_order': STATE_NAMES, 'units': ['rad'] * 6 + ['m'],
        'state_semantics': 'measured joint angles and measured gripper opening',
        'action_semantics': 'absolute joint targets and abs(gripper target), from recorded /control/move_j, /control/move_js, /control/joint_states; publication does not prove driver acceptance',
        'segmentation': 'Consecutive complete ticks with same task and clock segment; >=2 frames. Never stitch across gaps or hold commands across clock cuts.',
        'depth': 'Raw CDR in source bag; lossless depth/encoding/scale/CameraInfo/timestamps in source exports and source_mapping.jsonl.',
        'openpi': 'This host pins v2.1; export separately with --format openpi-v2.1; use observation.images.overview in piper_capture.openpi_config.'}
    report['runtime'] = {name: importlib.metadata.version(name) for name in ('numpy', 'datasets', 'av', 'torch', 'torchvision', 'pyarrow')}
    report['video_compatibility'] = 'PyAV >=19: local bridge for AVRational metadata and removed metadata_errors keyword; upstream writer/schema unchanged'
    write_json(output / 'piper_dataset_report.json', report)
    validation = verify_dataset(output, args.repo_id)
    report.update(status='validated_with_official_loader', validation=validation)
    write_json(output / 'piper_dataset_report.json', report)
    print(json.dumps({k: report[k] for k in ('status', 'root', 'codebase_version', 'episodes', 'frames', 'synthetic', 'image_mode')}, ensure_ascii=False, indent=2))
    return report


def verify_dataset(root, repo_id):
    root = data_path(root)
    info = json.loads((root / 'meta/info.json').read_text())
    if info['codebase_version'] not in ('v3.0', 'v2.1'):
        raise ValueError('Unsupported disk format')
    version = 'v3.0' if info['codebase_version'] == 'v3.0' else 'openpi-v2.1'
    LeRobotDataset = official_api(version)
    report = json.loads((root / 'piper_dataset_report.json').read_text())
    mapping = [json.loads(line) for line in (root / 'source_mapping.jsonl').open()]
    loaded = LeRobotDataset(repo_id, root=root, video_backend='pyav')
    assert len(loaded) == len(mapping) == info['total_frames'] == report['frames']
    assert loaded.num_episodes == info['total_episodes'] == report['episodes']
    assert info['fps'] == report['fps']
    for key in ('observation.state', 'action'):
        assert info['features'][key]['shape'] == [7]
        assert info['features'][key]['names'] == STATE_NAMES
    assert (root / 'data').is_dir() and (root / 'meta').is_dir()
    if report['image_mode'] == 'video':
        assert (root / 'videos').is_dir() and list((root / 'videos').rglob('*.mp4'))
    lengths, tasks, image_errors = {}, set(), {k: [] for k in IMAGE_KEYS.values()}
    for i, entry in enumerate(mapping):
        row = entry['source']
        check_vector(row)
        sample = loaded[i]
        ep, frame = entry['lerobot_episode_index'], entry['frame_index']
        assert int(sample['episode_index']) == ep and int(sample['frame_index']) == frame
        assert abs(float(sample['timestamp']) - frame / info['fps']) < 1e-4
        lengths[ep] = lengths.get(ep, 0) + 1
        task_index = int(sample['task_index'])
        task = loaded.meta.tasks.iloc[task_index].name if version == 'v3.0' else loaded.meta.tasks[task_index]
        assert task == row['task']
        tasks.add(task)
        for key, source in (('observation.state', 'state'), ('action', 'action')):
            arr = sample[key].numpy()
            assert arr.shape == (7,) and arr.dtype == np.float32
            np.testing.assert_allclose(arr, row[source]['values'], rtol=1e-6, atol=1e-7)
        if i and frame:
            previous = mapping[i - 1]['source']
            assert row['segment_index'] == previous['segment_index']
            assert abs(row['timestamp_ns'] - previous['timestamp_ns'] - 1e9 / info['fps']) <= 1000
            assert row['tick_index'] == previous['tick_index'] + 1
        for name, key in IMAGE_KEYS.items():
            image = sample[key].numpy()
            obs = row['observation'][name]
            assert image.shape == (3, obs['height'], obs['width']) and np.isfinite(image).all()
            assert image.min() >= 0 and image.max() <= 1
            restored = np.rint(image.transpose(1, 2, 0) * 255).astype(np.uint8)
            with Image.open(Path(entry['export']) / obs['path']) as im:
                original = np.array(im.convert('RGB'))
            error = float(np.abs(restored.astype(float) - original).mean())
            image_errors[key].append(error)
            if report['image_mode'] == 'image':
                np.testing.assert_array_equal(restored, original)
    chunked = LeRobotDataset(repo_id, root=root, video_backend='pyav',
        delta_timestamps={'action': [i / info['fps'] for i in range(10)]})
    cursor = 0
    for ep, length in lengths.items():
        assert length >= 2
        last = chunked[cursor + length - 1]
        assert tuple(last['action'].shape) == (10, 7)
        np.testing.assert_allclose(last['action'].numpy(),
            np.tile(mapping[cursor + length - 1]['source']['action']['values'], (10, 1)), rtol=1e-6, atol=1e-7)
        if 'action_is_pad' in last:
            assert last['action_is_pad'][1:].all()
        cursor += length
    openpi_check = None
    if version == 'openpi-v2.1':
        from .adapter import PiperInputs, model_image_entry
        first = chunked[0]
        task = loaded.meta.tasks[int(first['task_index'])]
        transformed = model_image_entry(PiperInputs()({
            'observation/state': first['observation.state'].numpy(),
            'observation/image': first['observation.images.overview'].numpy(),
            'observation/wrist_image': first['observation.images.wrist'].numpy(),
            'actions': first['action'].numpy(), 'prompt': task}))
        assert transformed['actions'].shape == (10, 7)
        assert not transformed['image_mask']['right_wrist_0_rgb']
        assert all(image.shape == (224, 224, 3) for image in transformed['image'].values())
        openpi_check = {'state': [7], 'actions': [10, 7], 'rgb': [224, 224, 3],
                        'base': 'observation.images.overview', 'left_wrist': 'observation.images.wrist',
                        'right_wrist_mask': False, 'prompt': task}
    validation = {'status': 'passed', 'codebase_version': info['codebase_version'], 'episodes': len(lengths),
        'frames': len(loaded), 'episode_lengths': list(lengths.values()), 'tasks': sorted(tasks),
        'state_shape': [7], 'action_shape': [7], 'loader_action_chunk_shape': [10, 7],
        'vector_order': STATE_NAMES, 'units': ['rad'] * 6 + ['m'],
        'image_mean_abs_decode_error_uint8': {k: {'mean': float(np.mean(v)), 'max': max(v)} for k, v in image_errors.items()},
        'episode_end_chunk_padding_checked': True, 'all_frames_reopened': True,
        'synthetic': report['synthetic'], 'source_images_required_for_audit': True}
    validation['openpi_adapter'] = openpi_check
    write_json(root / 'dataset_validation.json', validation)
    return validation


def check_dataset(args):
    print(json.dumps(verify_dataset(args.dataset, args.repo_id), ensure_ascii=False, indent=2))
