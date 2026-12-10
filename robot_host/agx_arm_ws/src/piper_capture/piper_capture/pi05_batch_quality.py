"""按原始集合的 episode 编号离线清洗 Joy-Con 示范。"""
import argparse
from collections import Counter, defaultdict
import fcntl
import json
import os
from pathlib import Path

from .common import DATA_ROOT
from .pi05_quality import qualify_locked, require


def historical_sessions(directory, bundle):
    matches = defaultdict(list)
    for path in directory.glob('*/compact_status.json'):
        try:
            status = json.loads(path.read_text())
        except (FileNotFoundError, ValueError):
            continue
        if (status.get('status') == 'complete' and status.get('outcome') == 'stop'
                and status.get('dataset') and Path(status['dataset']).resolve() == bundle):
            matches[status['request_id']].append(path.parent)
    return matches


def clean_batch(bundle, directory, indices):
    # Keep episode numbering and shared Parquet/video shards stable for this batch.
    require((bundle / 'manifest.json').is_file(), f'没有找到原始 compact 集合：{bundle}，请核对采集时的 --dataset')
    with (bundle / '.writer.lock').open('rb') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('原始集合正在写入，请在 joyrecord 退出后运行批量清洗。') from None
        manifest = json.loads((bundle / 'manifest.json').read_text())
        require(manifest['format'] == 'v3.0' and manifest['status'] == 'ready'
                and not manifest.get('pending'), '需要已提交的 compact LeRobot v3.0 原始集合')
        entries = {ep['episode_index']: ep for ep in manifest['episodes']}
        missing = sorted(set(indices) - entries.keys())
        require(not missing, f'原始集合没有这些 episode 编号：{missing}')
        selected = [entries[i] for i in sorted(set(indices) if indices else entries)]
        legacy = historical_sessions(directory, bundle) if any(not ep.get('quality_session') for ep in selected) else {}
        counts = Counter()
        unsuccessful = []
        for ep in selected:
            index, key = ep['episode_index'], ep['request_id']
            try:
                if ep.get('quality_session'):
                    session = Path(ep['quality_session'])
                else:
                    matches = legacy.get(key, [])
                    require(len(matches) == 1, f'未能唯一匹配旧会话，请核对 --save-dir {directory}')
                    session = matches[0]
                status = json.loads((session / 'compact_status.json').read_text())
                require(status.get('status') == 'complete' and status.get('outcome') == 'stop'
                        and status['request_id'] == key and Path(status['dataset']).resolve() == bundle,
                        f'会话与原始示范不匹配：{session}')
                result = qualify_locked(session, bundle, status, skip_rejected=not indices)
                if result == 'passed':
                    print(f'episode {index} 通过：{session / "pi05_quality/lerobot"}', flush=True)
                elif result == 'rejected':
                    output = session / 'pi05_quality'
                    report = output / ('reexport_error.json' if (output / 'lerobot').exists() else 'report.json')
                    reasons = '、'.join(json.loads(report.read_text())['failures'])
                    print(f'episode {index} 未通过（{reasons}）：{report}', flush=True)
            except Exception as exc:
                result = 'error'
                print(f'episode {index} 出错：{exc}', flush=True)
            counts[result] += 1
            if result in ('rejected', 'previous_rejection', 'error'):
                unsuccessful.append(str(index))
    print(f"新通过 {counts['passed']}，已通过 {counts['existing']}，本次未通过 {counts['rejected']}，"
          f"此前未通过 {counts['previous_rejection']}，出错 {counts['error']}。")
    if unsuccessful:
        print('未清洗成功的 episode 编号：' + ' '.join(unsuccessful))
    return 1 if counts['error'] else 2 if counts['rejected'] or counts['previous_rejection'] else 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(prog='joycon episode clean', description=__doc__)
    parser.add_argument('indices', metavar='编号', nargs='*', type=int, help='可指定编号，包括重新清洗此前未通过的示范')
    parser.add_argument('--dataset', required=True, type=Path, help='原始 compact 集合目录')
    parser.add_argument('--save-dir', type=Path, default=os.getenv('JOYCON_SAVE_DIR', DATA_ROOT / 'joycon'),
                        help='旧示范的会话根目录')
    args = parser.parse_args()
    try:
        code = clean_batch(args.dataset.expanduser().resolve(), args.save_dir.expanduser().resolve(), args.indices)
    except (OSError, ValueError) as exc:
        parser.exit(1, f'{exc}\n')
    raise SystemExit(code)
