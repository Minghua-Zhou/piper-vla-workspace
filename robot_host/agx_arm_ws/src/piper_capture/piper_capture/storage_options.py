"""Storage-only options shared by existing DualSense and Joy-Con launchers."""
from pathlib import Path


def add_live_storage_options(parser, *, auto_start_default=False):
    parser.add_argument('--dataset', type=Path, default=Path('/home/minghuaz/pan1/piper_data/datasets/piper_vla'),
                   help='compact 数据集集合目录；多次运行追加到同一集合')
    parser.add_argument('--repo-id', default='local/piper_vla')
    parser.add_argument('--dataset-format', choices=('openpi-v2.1', 'v3.0'), default='openpi-v2.1')
    parser.add_argument('--fps', type=int, default=15)
    parser.add_argument('--max-dt-ms', type=float, default=50)
    parser.add_argument('--max-action-age-ms', type=float, default=100)
    parser.add_argument('--max-gap-ms', type=float, default=250)
    parser.add_argument('--max-clock-offset-ms', type=float, default=1000)
    parser.add_argument('--time-base', choices=('auto', 'header', 'receive'), default='auto')
    parser.add_argument('--depth-scale-m', type=float, help='已确认的深度单位；默认检查当前 ROS wrapper，无法确认则拒绝猜测')
    parser.add_argument('--codec', choices=('libx264', 'h264'), default='libx264')
    parser.add_argument('--crf', type=int, choices=range(0, 36), default=20)
    parser.add_argument('--video-preset', choices=('ultrafast', 'superfast', 'veryfast', 'faster', 'fast', 'medium'), default='veryfast')
    parser.add_argument('--writer-queue', type=int, choices=range(2, 65), default=32)
    parser.add_argument('--auto-start', action='store_true', default=auto_start_default,
        help=('默认就绪后自动采集、Ctrl+C 保存；可用 --manual-episodes 选择手动分段'
              if auto_start_default else 'compact 就绪后自动开始第一条；默认用 episode start 明确开始'))
    parser.add_argument('--global-width', type=int, default=640)
    parser.add_argument('--global-height', type=int, default=480)
    parser.add_argument('--global-fps', type=float, default=30)
    parser.add_argument('--wrist-profile', default='640x480x30')
