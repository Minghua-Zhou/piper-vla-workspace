"""Run real-bag observation checks and isolated SYNTHETIC LeRobot round trips."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from piper_capture.common import DATA_ROOT, data_path, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', default=str(DATA_ROOT / 'validation' / ('roundtrip_' + str(time.time_ns()))))
    p.add_argument('--real-episode')
    args = p.parse_args()
    root = data_path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env.update(HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1')

    def run(label, cmd, expected=0):
        with (root / (label + '.log')).open('w') as log:
            rc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        if rc != expected:
            raise RuntimeError(f'{label}: exit {rc}, expected {expected}; see {root / (label + ".log")}')
        print(label + ': passed', flush=True)

    cli = ['ros2', 'run', 'piper_capture', 'piper_capture']
    fixture_script = Path(__file__).with_name('make_offline_fixture.py')
    exports = []
    summary = {'synthetic_datasets_only': True, 'root': str(root), 'scenarios': {}}
    for scenario in ('continuous', 'gap', 'clock-reset', 'zero-command-stamp', 'missing-action'):
        task = 'Put the pen in the pen holder.' if scenario == 'gap' else 'Put the carrot in the bowl.'
        run(scenario, [sys.executable, str(fixture_script), '--scenario', scenario,
                       '--data-root', str(root / scenario), '--task', task])
        fixture = json.loads((root / scenario / 'latest_synthetic.json').read_text())
        report = json.loads((Path(fixture['export']) / 'export_report.json').read_text())
        assert report['complete_observations'] == 16
        assert report['action_coverage']['samples_with_action'] == (0 if scenario == 'missing-action' else 16)
        assert report['segments'] == (2 if scenario in ('gap', 'clock-reset') else 1)
        if scenario in ('clock-reset', 'zero-command-stamp'):
            assert report['time_base'] == 'bag'
        summary['scenarios'][scenario] = {'export': fixture['export'], 'segments': report['segments'],
                                          'observations': 16, 'time_base': report['time_base']}
        if scenario != 'missing-action':
            exports.append(fixture['export'])
        else:
            run('missing_action_rejection', cli + ['lerobot', fixture['export'], '--output', str(root / 'rejected')], expected=2)
            assert not (root / 'rejected').exists()
    for version, name in (('v3.0', 'lerobot_v3'), ('openpi-v2.1', 'openpi_v21')):
        output = root / name
        run(name, cli + ['lerobot', *exports, '--format', version, '--repo-id', 'local/piper_validation', '--output', str(output)])
        run(name + '_recheck', cli + ['check', str(output), '--repo-id', 'local/piper_validation'])
        validation = json.loads((output / 'dataset_validation.json').read_text())
        assert validation['frames'] == 64 and validation['episodes'] == 6
        assert validation['episode_lengths'] == [16, 8, 8, 8, 8, 16]
        assert validation['tasks'] == ['Put the carrot in the bowl.', 'Put the pen in the pen holder.']
        summary[name] = validation
    ws = Path(__file__).resolve().parents[3]
    probe = '''import json, sys
from pathlib import Path
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from lerobot.common.datasets.utils import load_tasks, load_episodes
root = Path(sys.argv[1])
schema_errors = {}
for name, reader in [('tasks', load_tasks), ('episodes', load_episodes)]:
    try:
        reader(root)
    except FileNotFoundError as error:
        schema_errors[name] = str(error)
assert set(schema_errors) == {'tasks', 'episodes'}
try:
    dataset = LeRobotDataset('local/piper_validation', root=sys.argv[1], video_backend='pyav')
    dataset[0]
except Exception as error:
    print(json.dumps({'v3_readable_by_pinned_openpi_lerobot': False, 'error_type': type(error).__name__, 'error': str(error), 'local_schema_errors': schema_errors,
        'reason': 'Pinned loader requires meta/tasks.jsonl and meta/episodes.jsonl; v3 uses parquet metadata. Its automatic Hub fallback is disabled.'}))
else:
    raise SystemExit('Unexpected v3 compatibility; review the separate-export decision')
'''
    run('openpi_v3_probe', [str(ws / '.venv-openpi/bin/python'), '-c', probe, str(root / 'lerobot_v3')])
    summary['openpi_v3_probe'] = json.loads((root / 'openpi_v3_probe.log').read_text().splitlines()[-1])
    if args.real_episode:
        output = root / 'real_observations'
        run('real_export', cli + ['export', str(data_path(args.real_episode)), '--output', str(output), '--fps', '15'])
        run('real_observation_adapter', cli + ['validate', str(output)])
        report = json.loads((output / 'export_report.json').read_text())
        summary['real_observations'] = {k: report[k] for k in ('message_counts', 'complete_observations', 'time_base',
            'stream_gaps', 'pair_abs_dt_ms', 'skipped_ticks', 'action_coverage', 'depth_files_bitwise_verified')}
        run('real_missing_action_rejection', cli + ['lerobot', str(output), '--output', str(root / 'real_rejected')], expected=2)
        assert not (root / 'real_rejected').exists()
    write_json(root / 'acceptance_summary.json', summary)
    write_json(DATA_ROOT / 'validation/latest_roundtrip.json', {'root': str(root), 'summary': str(root / 'acceptance_summary.json')})
    print('ACCEPTANCE_SUMMARY=' + str(root / 'acceptance_summary.json'))


if __name__ == '__main__':
    main()
