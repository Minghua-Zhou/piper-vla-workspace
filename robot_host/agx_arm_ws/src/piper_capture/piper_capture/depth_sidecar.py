"""Carry the existing lossless depth sidecar through v3 trim and release operations."""
import re
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def copy_depth_range(source, target, source_episode, start, count, target_episode, fps):
    """Copy indexed uint16 PNGs and calibrations, preserving the original ROS timestamps."""
    rows = pq.read_table(source / 'index.parquet', filters=[
        ('episode_index', '=', source_episode), ('frame_index', '>=', start),
        ('frame_index', '<', start + count),
    ]).sort_by('frame_index')
    original = np.arange(start, start + count)
    if not (np.array_equal(rows['frame_index'], original) and
            np.array_equal(rows['rgb_frame_index'], original)):
        raise ValueError(f'Depth/RGB index mismatch in episode {source_episode}')
    episode_dir = f'episode_{target_episode:06d}'
    (target / episode_dir).mkdir(parents=True)
    calibration_dir = target / 'calibration'
    calibration_dir.mkdir(exist_ok=True)
    if not (target / 'metadata.json').exists():
        shutil.copyfile(source / 'metadata.json', target / 'metadata.json')
    paths = []
    for i, row in enumerate(rows.select(['valid', 'path', 'calibration_id']).to_pylist()):
        calibration = row['calibration_id']
        if not re.fullmatch('[0-9a-f]{20}', calibration):
            raise ValueError(f'Invalid depth calibration ID {calibration}')
        calibration_name = calibration + '.json'
        if not (calibration_dir / calibration_name).exists():
            shutil.copyfile(source / 'calibration' / calibration_name, calibration_dir / calibration_name)
        path = ''
        if row['valid']:
            if row['path'] != f'episode_{source_episode:06d}/frame_{start + i:06d}.png':
                raise ValueError('Unexpected depth image path ' + str(row['path']))
            path = f'{episode_dir}/frame_{i:06d}.png'
            shutil.copyfile(source / row['path'], target / path)
        paths.append(path)
    for name, values in dict(episode_index=np.full(count, target_episode), frame_index=np.arange(count),
                             rgb_frame_index=np.arange(count), dataset_timestamp=np.arange(count) / fps,
                             path=paths).items():
        field = rows.schema.field(name)
        rows = rows.set_column(rows.schema.get_field_index(name), field, pa.array(values, type=field.type))
    return rows
