"""Combine explicitly selected, accepted session exports into one offline LeRobot v3 dataset."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .common import write_json
from .depth_sidecar import copy_depth_range
from .lerobot_export import official_api
from .pi05_quality import FPS, check_quantiles, inspect_video, load_stats_tool, require, rgb_statistics


def merge(sessions, output, repo_id):
    load_stats_tool()
    reader = official_api('v3.0')
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from lerobot.datasets.compute_stats import RunningQuantileStats, get_feature_stats
    from lerobot.datasets.utils import write_stats

    reports = [json.loads((s / 'pi05_quality/report.json').read_text()) for s in sessions]
    require(reports, 'Select at least one qualified session')
    require(all(r['passed'] for r in reports), 'Select only accepted sessions')
    require(len({(r['source'], r['request_id']) for r in reports}) == len(reports), 'Duplicate episode')
    for session, report in zip(sessions, reports):
        require(
            not any(output.is_relative_to(p.resolve()) for p in (session, Path(report['source']))),
            'Release directory must be separate from capture and qualified inputs',
        )
    require(not output.exists(), 'Release directory already exists')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / 'release'
        root = stage / 'lerobot'
        release_episodes = []
        meta = None
        accumulated = {}
        depth_indices = []
        for ep, (session, report) in enumerate(zip(sessions, reports)):
            src = session / 'pi05_quality/lerobot'
            info = json.loads((src / 'meta/info.json').read_text())
            require(
                info['total_episodes'] == 1
                and info['fps'] == FPS
                and info['codebase_version'] == 'v3.0',
                'Expected one qualified episode per session',
            )
            require((src.parent / 'depth/index.parquet').is_file() and
                    all(report['cameras'][cam].get('video_gate', {}).get('passed') for cam in ('global', 'wrist')),
                    f'Re-export with piper_capture.pi05_quality before merging: {session}')
            if meta is None:
                features = info['features']
                meta = LeRobotDatasetMetadata.create(
                    repo_id, FPS, features, info['robot_type'], root=root
                )
            require(info['features'] == features, 'Incompatible features')
            n = info['total_frames']
            require(n == report['retained_frames'], 'Report length mismatch')
            task = report['task']
            meta.save_episode_tasks([task])
            src_loc = dict(chunk_index=0, file_index=0)
            chunk, file = divmod(ep, meta.chunks_size)
            loc = dict(chunk_index=chunk, file_index=file)
            refs = {'data/chunk_index': chunk, 'data/file_index': file}
            table = pq.read_table(src / info['data_path'].format(**src_loc))
            require(len(table) == n, 'Unexpected Parquet length')
            stats = {
                k: {name: np.asarray(v) for name, v in values.items()}
                for k, values in json.loads((src / 'meta/stats.json').read_text()).items()
            }
            for name, values in dict(
                index=np.arange(meta.total_frames, meta.total_frames + n),
                episode_index=np.full(n, ep),
                task_index=np.full(n, meta.get_task_index(task)),
            ).items():
                field = table.schema.field(name)
                table = table.set_column(
                    table.schema.get_field_index(name), field, pa.array(values, type=field.type)
                )
                stats[name] = get_feature_stats(values, axis=0, keepdims=True)
            target = root / meta.data_path.format(**loc)
            target.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(table, target)
            for key in table.column_names:
                values = np.asarray(table[key].to_pylist(), dtype=np.float64).reshape(n, -1)
                if key not in accumulated:
                    accumulated[key] = RunningQuantileStats()
                accumulated[key].update(values)
            video_gates = {}
            for key in meta.video_keys:
                source = src / info['video_path'].format(video_key=key, **src_loc)
                target = root / meta.video_path.format(video_key=key, **loc)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
                if key not in accumulated:
                    accumulated[key] = RunningQuantileStats()
                gate = inspect_video(target, len(table), accumulated[key])
                require(gate['passed'], f"Episode {ep}, {key}: {gate['failures']}")
                video_gates[key] = gate
                prefix = 'videos/' + key + '/'
                refs.update(
                    {
                        prefix + 'chunk_index': chunk,
                        prefix + 'file_index': file,
                        prefix + 'from_timestamp': 0.0,
                        prefix + 'to_timestamp': n / FPS,
                    }
                )
            depth_indices.append(copy_depth_range(src.parent / 'depth', stage / 'depth', 0, 0, n, ep, FPS))
            refs.update(label=report.get('label') or '', result=report.get('result') or '')
            meta.save_episode(ep, n, [task], stats, refs)
            release_episodes.append(dict(episode_index=ep, session=str(session), request_id=report['request_id'],
                                         task=task, result=report.get('result'), label=report.get('label'),
                                         frames=n, videos=video_gates))
        pq.write_table(pa.concat_tables(depth_indices), stage / 'depth/index.parquet', compression='zstd')
        # Replay the population through one official histogram per feature. Averaging
        # episode percentiles would give different results for unequal distributions.
        meta.stats = {key: rgb_statistics(acc, meta.total_frames) if key in meta.video_keys
                      else acc.get_statistics() for key, acc in accumulated.items()}
        write_stats(meta.stats, root)
        data = reader(repo_id, root=root, video_backend='pyav')
        require(len(data) == sum(r['retained_frames'] for r in reports), 'Release length mismatch')
        check_quantiles(data.meta.stats)
        cursor = 0
        for ep, item in enumerate(release_episodes):
            row = data.meta.episodes[ep]
            n = item['frames']
            require(row['episode_index'] == ep and row['length'] == n and
                    (row['dataset_from_index'], row['dataset_to_index']) == (cursor, cursor + n),
                    f'Release episode {ep}: invalid Parquet range')
            for key in data.meta.video_keys:
                prefix = f'videos/{key}/'
                require((row[prefix + 'chunk_index'], row[prefix + 'file_index']) == divmod(ep, meta.chunks_size)
                        and row[prefix + 'from_timestamp'] == 0 and abs(row[prefix + 'to_timestamp'] * FPS - n) < 0.001,
                        f'Release episode {ep}: invalid video range')
            cursor += n
        write_json(stage / 'report.json', dict(passed=True, total_episodes=len(reports),
                                              total_frames=cursor, episodes=release_episodes))
        stage.rename(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sessions', nargs='+', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--repo-id', required=True)
    args = parser.parse_args()
    merge(args.sessions, args.output.resolve(), args.repo_id)
