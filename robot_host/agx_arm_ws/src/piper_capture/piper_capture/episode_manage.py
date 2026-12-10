"""Offline management of committed PiPER compact v3 demonstrations."""
import argparse
from contextlib import ExitStack
import ctypes
import fcntl
import json
import os
from pathlib import Path
import shutil
import uuid


def read_json(path):
    return json.loads(path.read_text())


def matching_quality(root, episode, sessions):
    # New captures record the actual --save-dir session. Historical ones are
    # matched by dataset and request UUID, never by a renumberable episode index.
    recorded = episode.get('quality_session')
    candidates = ([Path(recorded) / 'pi05_quality'] if recorded else
                  [p.parent for p in sessions.glob('*/pi05_quality/report.json')])
    matches = []
    for path in candidates:
        if not path.exists():
            continue
        if path.is_symlink() or path.parent.is_symlink() or path.resolve().is_relative_to(root):
            raise ValueError(f'裁剪版路径异常：{path}')
        report = read_json(path / 'report.json')
        if (report.get('request_id') == episode.get('request_id') and report.get('source')
                and Path(report['source']).resolve() == root):
            if set(p.name for p in path.iterdir()) - {
                    '.lock', 'report.json', 'lerobot', 'depth', 'reexport_error.json'}:
                raise ValueError(f'裁剪目录含其他文件，请先移出：{path}')
            matches.append(path)
        elif recorded:
            raise ValueError(f'裁剪版来源与示范不匹配：{path}')
    if len(matches) > 1:
        raise ValueError('找到多个相同来源的裁剪版，请核对会话目录')
    return matches[0] if matches else None


def remove_quality(entry):
    # The journal becomes visible together with the new raw manifest. An
    # interrupted unlink can resume without acting on a reused episode number.
    path = Path(entry['path'])
    if path.name != 'pi05_quality':
        raise ValueError(f'无效清理路径：{path}')
    hidden = path.with_name(f".pi05-deleting-{entry['ino']}")
    for candidate in (hidden, path):
        if not os.path.lexists(candidate):
            continue
        st = candidate.lstat()
        if (st.st_dev, st.st_ino) != (entry['dev'], entry['ino']) or candidate.is_symlink():
            raise ValueError(f'裁剪目录已被替换，停止清理：{candidate}')
        if candidate == path:
            path.rename(hidden)
        shutil.rmtree(hidden)
        break


def finish_delete(journal, archives):
    entry = read_json(journal)
    if 'archive' not in entry:  # Interrupted deletion made with the old version.
        remove_quality(entry)
    else:
        name = entry['archive']
        if Path(name).name != name or not name.startswith('episode_'):
            raise ValueError('无效的单条备份目录名')
        staged = journal.parent / '.deleted-episode'
        dest = archives / name
        if staged.is_dir() and not dest.exists():
            staged.rename(dest)
        if (dest.is_symlink() or not dest.is_dir() or
                [dest.stat().st_dev, dest.stat().st_ino] != entry['backup_identity']):
            raise ValueError(f'无法确认单条备份：{dest}')
        if entry.get('quality'):
            remove_quality(entry['quality'])
        previous = archives / '.pending'
        if previous.exists():
            st = previous.lstat()
            if previous.is_symlink() or [st.st_dev, st.st_ino] != entry['previous_identity']:
                raise ValueError(f'重建临时目录已被替换：{previous}')
            shutil.rmtree(previous)
    journal.unlink()


def copy_clip(source, dest, start_seconds, length, fps):
    """Remux an independently encoded PiPER episode without changing pixels."""
    import av

    dest.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(source)) as src, av.open(str(dest), 'w') as dst:
        stream = src.streams.video[0]
        out = dst.add_stream_from_template(stream)
        start = round(start_seconds / stream.time_base)
        src.seek(start, stream=stream)
        count = 0
        for packet in src.demux(stream):
            if packet.pts is None or packet.pts < start:
                continue
            expected = round(count / (fps * stream.time_base))
            if count == 0 and not packet.is_keyframe:
                raise ValueError(f'视频片段开头缺少关键帧: {source}')
            if packet.dts != packet.pts or abs(packet.pts - start - expected) > 1:
                raise ValueError(f'视频时间索引不匹配: {source}')
            packet.dts = packet.pts = expected
            packet.stream = out
            dst.mux(packet)
            count += 1
            if count == length:
                break
        if count != length:
            raise ValueError(f'视频长度错误: {source}')


def subset(path, old, new, frames):
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pq.read_table(path, filters=[('episode_index', '=', old)])
    if table['frame_index'].to_pylist() != list(range(frames)):
        raise ValueError(f'episode {old} 的帧索引不匹配: {path}')
    field = table.schema.field('episode_index')
    return table.set_column(table.schema.get_field_index(field.name), field,
                            pa.array([new] * frames, type=field.type))


def backup_events(root, stage, entry, session):
    """Keep the selected capture's ROS evidence, not every session in the collection."""
    import pyarrow.parquet as pq

    source = root / 'provenance/sessions'
    if not source.exists():
        return
    target = stage / 'provenance/sessions'
    if session and (session / 'compact_status.json').is_file():
        status = read_json(session / 'compact_status.json')
        if status.get('request_id') == entry['request_id'] and Path(status['dataset']).resolve() == root:
            name = Path(status['control_directory']).name
            if name.startswith('capture_') and (source / name / 'events.parquet').is_file():
                shutil.copytree(source / name, target / name, copy_function=os.link)
                return
    # Older datasets may have no session pointer. Keep the source events within
    # the episode and the same one-second boundary margin used by qualification.
    lo, hi = entry['source_start_ns'] - 10**9, entry['source_end_ns'] + 10**9
    for events in source.glob('*/events.parquet'):
        rows = pq.read_table(events, filters=[('receive_ns', '>=', lo), ('receive_ns', '<=', hi)])
        if len(rows):
            path = target / events.parent.name / events.name
            path.parent.mkdir(parents=True)
            pq.write_table(rows, path, compression='zstd')


def rebuild(root, stage, manifest, selected, *, backup=False, session=None):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from .common import write_json
    from .lerobot_export import official_api
    official_api('v3.0')
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from lerobot.datasets.compute_stats import get_feature_stats

    source = root / 'lerobot'
    info = read_json(source / 'meta/info.json')
    entries = manifest['episodes']
    if (len(entries) != info['total_episodes'] or
            sum(e['frames'] for e in entries) != info['total_frames']):
        raise ValueError('manifest 和 LeRobot 元数据不一致')
    kept = [e.copy() for e in selected]
    if backup:
        backup_events(root, stage, kept[0], session)
    elif (root / 'provenance/sessions').exists():
        shutil.copytree(root / 'provenance/sessions', stage / 'provenance/sessions', copy_function=os.link)
    (stage / 'depth/calibration').mkdir(parents=True)
    if (root / 'depth/metadata.json').exists():
        shutil.copy2(root / 'depth/metadata.json', stage / 'depth/metadata.json')
    if kept:
        meta = LeRobotDatasetMetadata.create(manifest['repo_id'], info['fps'], info['features'],
                                             info['robot_type'], root=stage / 'lerobot')
        records = {r['episode_index']: r for p in (source / 'meta/episodes').glob('*/*.parquet')
                   for r in pq.read_table(p).to_pylist()}
    with ExitStack() as stack:
        depth_writer = None
        for new, entry in enumerate(kept):
            old, n = entry['episode_index'], entry['frames']
            row = records[old]
            if n != row['length'] or row['tasks'] != [entry['task']]:
                raise ValueError(f'episode {old} 元数据不一致')
            chunk, file = divmod(new, meta.chunks_size)
            refs = {'data/chunk_index': chunk, 'data/file_index': file}
            def location(key):
                return dict(chunk_index=row[key + '/chunk_index'], file_index=row[key + '/file_index'])
            table = subset(source / info['data_path'].format(**location('data')), old, new, n)
            meta.save_episode_tasks(row['tasks'])
            stats = {}
            for key, value in row.items():
                if key.startswith('stats/'):
                    _, feature, stat = key.split('/')
                    stats.setdefault(feature, {})[stat] = np.asarray(value)
            for key, values in [('index', range(meta.total_frames, meta.total_frames + n)),
                                ('task_index', [meta.get_task_index(entry['task'])] * n),
                                ('episode_index', [new] * n)]:
                field = table.schema.field(key)
                table = table.set_column(table.schema.get_field_index(key), field, pa.array(values, type=field.type))
                stats[key] = get_feature_stats(np.asarray(values), axis=0, keepdims=True)
            data = meta.root / meta.data_path.format(chunk_index=chunk, file_index=file)
            data.parent.mkdir(exist_ok=True, parents=True)
            pq.write_table(table, data)
            for key in meta.video_keys:
                prefix = 'videos/' + key
                src = source / info['video_path'].format(video_key=key, **location(prefix))
                dst = meta.root / meta.video_path.format(video_key=key, chunk_index=chunk, file_index=file)
                copy_clip(src, dst, row[prefix + '/from_timestamp'], n, info['fps'])
                refs.update({prefix + '/chunk_index': chunk, prefix + '/file_index': file,
                             prefix + '/from_timestamp': 0., prefix + '/to_timestamp': n / info['fps']})
            meta.save_episode(new, n, row['tasks'], stats, refs)
            old_name, new_name = f'episode_{old:06d}', f'episode_{new:06d}'
            prov = subset(root / 'provenance' / (old_name + '.parquet'), old, new, n)
            (stage / 'provenance').mkdir(exist_ok=True)
            pq.write_table(prov, stage / 'provenance' / (new_name + '.parquet'))
            shutil.copytree(root / 'depth' / old_name, stage / 'depth' / new_name, copy_function=os.link)
            depths = subset(root / 'depth/index.parquet', old, new, n)
            for calibration in depths['calibration_id'].unique().to_pylist():
                filename = calibration + '.json'
                if Path(filename).name != filename:
                    raise ValueError('无效的标定文件名')
                dst = stage / 'depth/calibration' / filename
                if not dst.exists():
                    os.link(root / 'depth/calibration' / filename, dst)
            paths = [f'{new_name}/frame_{i:06d}.png' if valid else ''
                     for i, valid in enumerate(depths['valid'].to_pylist())]
            if any(p and not (stage / 'depth' / p).is_file() for p in paths):
                raise ValueError('缺少深度图像')
            idx = depths.schema.get_field_index('path')
            depths = depths.set_column(idx, depths.schema.field(idx), pa.array(paths, type=depths.schema.field(idx).type))
            if depth_writer is None:
                depth_writer = stack.enter_context(pq.ParquetWriter(stage / 'depth/index.parquet', depths.schema))
            depth_writer.write_table(depths)
            entry['episode_index'] = new
    write_json(stage / 'manifest.json', dict(manifest, episodes=kept))


def main():
    parser = argparse.ArgumentParser(prog='joycon episode', description='管理已保存的 compact 示范')
    parser.add_argument('operation', choices=('list', 'delete'))
    parser.add_argument('index', type=int, nargs='?')
    parser.add_argument('--dataset', required=True, type=Path)
    parser.add_argument('--apply', action='store_true', help='执行删除，只备份本条原始示范')
    from .common import DATA_ROOT, write_json
    parser.add_argument('--save-dir', type=Path, default=os.getenv('JOYCON_SAVE_DIR', DATA_ROOT / 'joycon'),
                        help='旧示范的会话根目录，与采集时的 --save-dir 相同')
    args = parser.parse_args()
    root = args.dataset.expanduser().resolve()
    if args.operation == 'list':
        if args.index is not None or args.apply:
            parser.error('list 不接受编号或 --apply')
        for ep in read_json(root / 'manifest.json')['episodes']:
            print(f"{ep['episode_index']:6}  {ep['frames']:6} 帧  {ep['duration_s']:7.2f} 秒  "
                  f"任务：{ep['task']}  结果：{ep.get('result', 'unlabeled')}"
                  + (f"  标注：{ep['label']}" if ep.get('label') else ''))
        return
    with (root / '.writer.lock').open('r+b') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, '采集器正在使用该集合，请在本次采集结束后删除。\n')
        journal = root / '.delete-cleanup.json'
        archives = root.with_name(root.name + '.deleted-episodes')
        if archives.is_symlink():
            raise ValueError(f'备份目录不能是符号链接：{archives}')
        if journal.exists():
            if args.apply:
                finish_delete(journal, archives)
                print('上一次删除已完成清理。请用 list 查看当前编号。')
            else:
                print('上一次删除已提交，追加 --apply 可完成裁剪版清理。')
            return
        manifest = read_json(root / 'manifest.json')
        episodes = manifest['episodes']
        if manifest['status'] != 'ready' or manifest.get('pending') or any((root / '.pending').glob('*')):
            parser.error('存在未完成的写入')
        if manifest['format'] != 'v3.0':
            parser.error('delete 当前支持 compact LeRobot v3.0')
        if [e['episode_index'] for e in episodes] != list(range(len(episodes))):
            parser.error('示范索引不连续')
        if args.index not in range(len(episodes)):
            parser.error('请输入 list 中存在的编号')
        ep = episodes[args.index]
        print(f"{root}：删除 {args.index}，{ep['frames']} 帧，{ep['task']}。后续编号前移一位。", flush=True)
        quality = matching_quality(root, ep, args.save_dir.expanduser().resolve())
        if quality:
            print(f'同步删除裁剪版（含深度和质检报告）：{quality}', flush=True)
        if not args.apply:
            print('仅预览。执行时在同一命令末尾加 --apply。')
            return
        archives.mkdir(exist_ok=True)
        stage = archives / '.pending'
        if stage.exists():
            # A hard stop before the atomic swap can leave a partial staging tree.
            if stage.is_symlink() or not ((stage / '.writer.lock').exists() and
                    (stage / '.writer.lock').samefile(root / '.writer.lock')):
                raise ValueError(f'无法确认重建临时目录：{stage}')
            shutil.rmtree(stage)
        stage.mkdir()
        stage_identity = (stage.stat().st_dev, stage.stat().st_ino)
        name = f'episode_{args.index:06d}_{uuid.uuid4().hex}'
        try:
            os.link(root / '.writer.lock', stage / '.writer.lock')
            backup = stage / '.deleted-episode'
            backup.mkdir()
            session = Path(ep['quality_session']) if ep.get('quality_session') else (quality.parent if quality else None)
            rebuild(root, backup, manifest, [ep], backup=True, session=session)
            write_json(backup / 'deleted.json', dict(source=str(root), source_episode=args.index,
                                                    request_id=ep['request_id']))
            rebuild(root, stage, manifest, [e for e in episodes if e['episode_index'] != args.index])
            cleanup = dict(archive=name, backup_identity=[backup.stat().st_dev, backup.stat().st_ino],
                           previous_identity=[root.stat().st_dev, root.stat().st_ino])
            if quality:
                st = quality.stat()
                cleanup['quality'] = dict(path=str(quality), dev=st.st_dev, ino=st.st_ino)
            write_json(stage / journal.name, cleanup)
            shutil.copymode(root, stage)
            swap = ctypes.CDLL(None, use_errno=True).renameat2
            if swap(-100, os.fsencode(root), -100, os.fsencode(stage), 2):
                raise OSError(ctypes.get_errno(), '无法原子切换数据集')
        except BaseException:
            if (stage.stat().st_dev, stage.stat().st_ino) == stage_identity:
                shutil.rmtree(stage)
            raise
        finish_delete(journal, archives)
        print(f'已删除，剩余 {len(episodes)-1} 条。单条原始备份在 {archives / name}')


if __name__ == '__main__':
    main()
