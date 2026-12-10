#!/usr/bin/python3
"""Export auditable statistics and plots from an already recorded live run.

Read-only with respect to ROS/hardware. This does not validate collision safety.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    parser.add_argument('--outdir', type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(s) for s in args.log.read_text().splitlines() if s.strip()]
    starts = [r for r in rows if r['event'] == 'start']
    ticks = [r for r in rows if r['event'] == 'tick']
    if not starts or not starts[0].get('execute') or not starts[0].get('device', '').startswith('/dev/input/'):
        parser.error('需要带主机 evdev 输入和 execute=true 的真机 run 日志')
    if not ticks:
        parser.error('没有控制周期数据')
    names = [f'joint{i}' for i in range(1, 7)] + ['gripper']
    active = [r for r in ticks if r['state'] == 'ACTIVE' and r['target']]
    result = {
        'log': str(args.log.resolve()), 'sha256': hashlib.sha256(args.log.read_bytes()).hexdigest(),
        'device': starts[0]['device'], 'execute': True, 'tick_count': len(ticks),
        'published_count': sum(r['published'] is True for r in ticks),
        'elapsed_s': rows[-1]['elapsed_s'],
        'median_loop_ms': statistics.median(r['dt_s'] for r in ticks) * 1000,
        'max_loop_ms': max(r['dt_s'] for r in ticks) * 1000,
        'fault_reasons': [r['reason'] for r in ticks if r['state'] == 'FAULT'],
        'errors': [r.get('error') for r in rows if r['event'] == 'error'],
        'axes': {},
        'measurement_note': 'Same-cycle target/feedback difference includes command lead and response lag; '
                            'it is not calibrated positioning accuracy or measured end-to-end latency.',
    }
    for name in names:
        scale = 1000 if name == 'gripper' else 180 / math.pi
        values = [r['measured'][name] for r in ticks if r['measured']]
        differences = [(r['target'][name] - r['measured'][name]) * scale for r in active]
        result['axes'][name] = {
            'unit': 'mm' if name == 'gripper' else 'deg',
            'measured_min': min(values) * scale, 'measured_max': max(values) * scale,
            'measured_range': (max(values) - min(values)) * scale,
            'peak_abs_same_cycle_target_feedback_diff': max(map(abs, differences), default=None),
        }
    args.outdir.mkdir(parents=True, exist_ok=True)
    (args.outdir / 'live_session_metrics.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    times = np.array([r['elapsed_s'] - ticks[0]['elapsed_s'] for r in ticks])
    fig, panels = plt.subplots(4, 2, figsize=(13, 11), sharex=True, constrained_layout=True)
    for i, name in enumerate(names):
        panel = panels.flat[i]
        scale = 1000 if name == 'gripper' else 180 / math.pi
        measured = [r['measured'][name] * scale if r['measured'] else np.nan for r in ticks]
        target = [r['target'][name] * scale if r['published'] and r['target'] else np.nan for r in ticks]
        panel.plot(times, target, linewidth=1.2, color='#ed8a28', label='Published target')
        panel.plot(times, measured, linewidth=.85, color='#1769aa', label='Measured feedback')
        panel.set_ylabel(name + (' (mm)' if name == 'gripper' else ' (deg)'))
        panel.grid(alpha=.2)
        if i == 0:
            panel.legend(fontsize=8)
    panels.flat[7].plot(times, [r['dt_s'] * 1000 for r in ticks], color='#228866', linewidth=.8)
    panels.flat[7].set_ylabel('Control loop interval (ms)')
    panels.flat[7].grid(alpha=.2)
    for panel in panels[-1]:
        panel.set_xlabel('Time since first logged control cycle (s)')
    fig.suptitle('PiPER + Sony DualSense: recorded hardware session, 2026-11-16\n'
                 'Joint-space teleoperation; application targets vs feedback (not an accuracy certification)', fontsize=12)
    fig.savefig(args.outdir / 'live_session_targets_feedback.png', dpi=160)
    fig.savefig(args.outdir / 'live_session_targets_feedback.pdf')
    plt.close(fig)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
