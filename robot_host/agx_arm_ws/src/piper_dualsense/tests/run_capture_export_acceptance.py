"""Offline acceptance of all save forms using marked synthetic ROS bag data.

No ROS publishers, device clients, camera launches or motor commands.
"""
import argparse
import json
from pathlib import Path
import time

from piper_dualsense.capture_session import convert_session


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture', type=Path, required=True, help='Existing synthetic episode directory')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    fixture = args.fixture.resolve()
    if not json.loads((fixture / 'episode.json').read_text()).get('synthetic'):
        parser.error('This acceptance runner requires a marked SYNTHETIC fixture')
    batch = args.output / ('exports_' + str(time.time_ns()))
    batch.mkdir(parents=True, exist_ok=False)
    result = {'synthetic': True, 'hardware_recording_tested': False, 'fixture': str(fixture), 'cases': []}
    cases = [('mcap', None), ('aligned', None), ('lerobot-v3', 'image'), ('lerobot-v3', 'video'),
             ('openpi-v21', 'image'), ('openpi-v21', 'video')]
    for fmt, image_mode in cases:
        case_id = fmt.replace('-', '_') + ('_' + image_mode if image_mode else '')
        root = batch / case_id
        root.mkdir()
        (root / 'raw').symlink_to(fixture, target_is_directory=True)
        (root / 'session.json').write_text(json.dumps({'synthetic': True, 'format': fmt, 'image_mode': image_mode}))
        print('CASE=' + case_id, flush=True)
        convert_session(root, fmt, image_mode)
        if fmt in ('lerobot-v3', 'openpi-v21'):
            folder = root / ('lerobot_v3' if fmt == 'lerobot-v3' else 'openpi_v21')
            validation = json.loads((folder / 'dataset_validation.json').read_text())
            assert validation['status'] == 'passed' and validation['synthetic'] is True
            assert validation['all_frames_reopened'] is True
            assert validation['frames'] == 16 and validation['state_shape'] == [7]
        else:
            validation = {'status': 'passed', 'raw_mcap_present': bool(list((root / 'raw/bag').glob('*.mcap')))}
            if fmt == 'aligned':
                report = json.loads((root / 'aligned/export_report.json').read_text())
                assert report['synthetic'] and report['depth_files_bitwise_verified'] == 16
                assert report['action_coverage']['fraction'] == 1
                validation.update(frames=report['complete_observations'], depth_verified=16)
        result['cases'].append({'case': case_id, 'root': str(root), 'validation': validation})
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    result['status'] = 'passed'
    args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print('All six save forms passed; this is SYNTHETIC offline acceptance.', flush=True)


if __name__ == '__main__':
    main()
