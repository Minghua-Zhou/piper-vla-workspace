import argparse
import json
import os
from pathlib import Path
import sys

from .common import DATA_ROOT


def dataset_runtime(args):
    """Keep ROS/system Python and the two incompatible LeRobot installs separate."""
    if args.command not in ('lerobot', 'check', 'compact-record', 'import-bag', 'view', 'openpi-check'):
        return False
    version = args.format
    if args.command in ('check', 'view', 'openpi-check'):
        root = Path(args.dataset).expanduser()
        if (root / 'manifest.json').is_file():
            version = json.loads((root / 'manifest.json').read_text())['format']
        else:
            info = json.loads((root / 'meta/info.json').read_text())
            version = 'v3.0' if info['codebase_version'] == 'v3.0' else 'openpi-v2.1'
    name = '.venv-lerobot-v3' if version == 'v3.0' else '.venv-openpi'
    variable = 'PIPER_LEROBOT_V3_PYTHON' if version == 'v3.0' else 'PIPER_OPENPI_PYTHON'
    python = Path(os.environ.get(variable, str(Path(__file__).resolve().parents[3] / name / 'bin/python')))
    if not os.environ.get('PIPER_DATASET_RUNTIME') and python.is_file() and Path(sys.prefix) != python.parent.parent:
        env = os.environ.copy()
        env['PIPER_DATASET_RUNTIME'] = '1'
        for key in ('HF_HUB_OFFLINE', 'HF_DATASETS_OFFLINE'):
            env[key] = '1'
        os.execve(python, [str(python), '-m', 'piper_capture.cli', *sys.argv[1:]], env)
    return False


def main():
    parser = argparse.ArgumentParser(description='PiPER compact official LeRobot video/depth capture, legacy rosbag2 recording and local offline export.')
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('record')
    p.add_argument('--task', required=True)
    p.add_argument('--data-root', default=str(DATA_ROOT))
    p.add_argument('--episode-id')
    p.add_argument('--seconds', type=float)
    p.add_argument('--allow-missing', action='store_true')
    p = commands.add_parser('inspect')
    p.add_argument('episode')
    p = commands.add_parser('export')
    p.add_argument('episode')
    p.add_argument('--output', help='Default: episode/export; must not already exist')
    p.add_argument('--max-dt-ms', type=float, default=50)
    p.add_argument('--time-base', choices=['auto', 'header', 'bag'], default='auto')
    p.add_argument('--max-clock-offset-ms', type=float, default=1000)
    p.add_argument('--max-gap-ms', type=float, default=250, help='Split on observation gaps, backwards headers or clock offset jumps; never hold commands across a split')
    p.add_argument('--fps', type=float, default=15, help='Uniform candidate timeline at this rate; 0 = every wrist RGB')
    p.add_argument('--max-action-age-ms', type=float, default=250)
    p.add_argument('--allow-sparse-actions', action='store_true', help='Explicitly allow causal ZOH up to max-action-age-ms')
    p.add_argument('--depth-scale-m', type=float, help='Confirmed ROS depth scale override; never changes raw pixels')
    p = commands.add_parser('validate')
    p.add_argument('export_dir')
    p.add_argument('--openpi-root', default='/home/minghuaz/pan1/openpi')
    p = commands.add_parser('lerobot')
    p.add_argument('export_dirs', nargs='+')
    p.add_argument('--output', help='New dataset directory; default: data-root/lerobot[_openpi]/repo-id')
    p.add_argument('--data-root', default=str(DATA_ROOT))
    p.add_argument('--repo-id', default='local/piper_demo')
    p.add_argument('--format', choices=['v3.0', 'openpi-v2.1'], default='v3.0')
    p.add_argument('--image-mode', choices=['video', 'image'], help='Default video for v3.0, lossless embedded images for OpenPI v2.1')
    p = commands.add_parser('check', help='Reopen a local dataset with its official version-specific loader; verify all source mappings and episode boundaries')
    p.add_argument('dataset')
    p.add_argument('--repo-id', default='local/piper_demo')
    p.set_defaults(format=None)
    for name in ('compact-record', 'import-bag'):
        p = commands.add_parser(name, help='Compact official LeRobot video + independent lossless depth; no RGB bag/PNG copies')
        p.add_argument('--dataset', default=str(DATA_ROOT / 'datasets/piper_vla'), help='Bundle containing lerobot/, depth/ and provenance/')
        p.add_argument('--repo-id', default='local/piper_vla')
        p.add_argument('--format', choices=['openpi-v2.1', 'v3.0'], default='openpi-v2.1', help='Default matches this host OpenPI dependency')
        p.add_argument('--task', default='')
        p.add_argument('--fps', type=int, default=15)
        p.add_argument('--max-dt-ms', type=float, default=50)
        p.add_argument('--max-action-age-ms', type=float, default=100, help='Maximum delay from latest observation to first actual subsequent command')
        p.add_argument('--max-gap-ms', type=float, default=250)
        p.add_argument('--max-clock-offset-ms', type=float, default=1000)
        p.add_argument('--time-base', choices=['auto', 'header', 'receive'], default='auto')
        p.add_argument('--depth-scale-m', type=float, help='Explicit confirmed metres per uint16 unit; default read from source metadata or verified ROS wrapper version')
        p.add_argument('--codec', choices=['libx264', 'h264'], default='libx264')
        p.add_argument('--crf', type=int, choices=range(0, 36), default=20)
        p.add_argument('--video-preset', choices=['ultrafast', 'superfast', 'veryfast', 'faster', 'fast', 'medium'], default='veryfast')
        p.add_argument('--seconds', type=float, help='Optional positive duration; bag import uses a bounded prefix')
        if name == 'compact-record':
            p.set_defaults(dataset=str(DATA_ROOT / 'datasets/piper_vla_v2_test'),
                           repo_id='local/piper_vla_v2_test', format='v3.0')
            p.add_argument('--status-file')
            p.add_argument('--joycon-session', action='store_true', help='Start after unlock; stop/discard closes this session')
            p.add_argument('--writer-queue', type=int, choices=range(2, 65), default=32)
            p.add_argument('--auto-start', action='store_true', help='Otherwise wait for episode start, allowing multiple explicit demonstrations')
        else:
            p.add_argument('episode', help='Existing raw directory containing episode.json and bag/; never deleted or changed')
            p.add_argument('--start-offset', type=float, default=0, help='Skip this many seconds before the bounded import window; original bag unchanged')
    p = commands.add_parser('episode', help='Control only the passive recorder: start / stop and save / discard current / status')
    p.add_argument('operation', choices=['start', 'stop', 'discard', 'status'])
    p.add_argument('--brief', action='store_true', help='显示简短的操作回执')
    p.add_argument('--json', dest='brief', action='store_false', help='显示完整 JSON 回执')
    p.add_argument('--dataset', default=str(DATA_ROOT / 'datasets/piper_vla_v2_test'))
    p.add_argument('--task', '-t', help='English task description for the next episode; defaults to recorder task')
    p.add_argument('--label', help='stop 时为整条示范添加标注，例如 regrasp')
    p.add_argument('--result', '-r', help='stop 时保存的英文结果描述，默认 success')
    p = commands.add_parser('view', help='Decode a sample with the official loader and show both RGB cameras')
    p.add_argument('dataset')
    p.add_argument('--episode', type=int, default=0)
    p.add_argument('--frame', type=int, default=0)
    p.add_argument('--output', help='Optional contact sheet instead of a desktop window')
    p.set_defaults(format=None)
    p = commands.add_parser('openpi-check', help='Exercise this local OpenPI data constructor/adapter without model or JAX imports; also creates a cache symlink')
    p.add_argument('dataset')
    p.add_argument('--openpi-root', default='/home/minghuaz/pan1/openpi')
    p.add_argument('--cache-root', help='HF_LEROBOT_HOME directory; defaults to data-root/openpi_cache/lerobot')
    p.set_defaults(format=None)
    args = parser.parse_args()
    try:
        if dataset_runtime(args):
            return
        if args.command == 'record':
            from .record import record
            record(args)
        elif args.command == 'inspect':
            from .export import inspect_bag
            print(json.dumps(inspect_bag(args.episode), ensure_ascii=False, indent=2))
        elif args.command == 'export':
            from .export import export_episode
            export_episode(args)
        elif args.command == 'validate':
            from .adapter import validate
            validate(args)
        elif args.command == 'lerobot':
            from .lerobot_export import convert
            convert(args)
        elif args.command == 'check':
            root = Path(args.dataset).expanduser().resolve()
            if root.name == 'lerobot' and (root.parent / 'manifest.json').is_file():
                root = root.parent
            if (root / 'manifest.json').is_file():
                from .compact_check import check_compact
                print(json.dumps(check_compact(root), ensure_ascii=False, indent=2))
            else:
                from .lerobot_export import check_dataset
                check_dataset(args)
        elif args.command == 'compact-record':
            from .compact_record import record_compact
            record_compact(args)
        elif args.command == 'import-bag':
            from .compact_record import import_bag
            import_bag(args)
        elif args.command == 'episode':
            from .episode_control import send_episode
            send_episode(args)
        elif args.command == 'view':
            from .compact_check import view_sample
            view_sample(args)
        elif args.command == 'openpi-check':
            from .openpi_data_check import check_openpi
            check_openpi(args)
    except (ValueError, RuntimeError, FileNotFoundError, ImportError) as exc:
        print('ERROR: ' + str(exc), file=sys.stderr)
        sys.exit(2)


if __name__ == '__main__':
    main()
