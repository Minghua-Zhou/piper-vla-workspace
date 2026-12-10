"""Read-only source audit + three-frame bitwise/command/video comparison.

The only write is the requested benchmark JSON beside the new test dataset.
No second RGB export and no robot interfaces are created.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pyarrow.parquet as pq
import yaml

from piper_capture.common import STATE_NAMES, state_vector, write_json
from piper_capture.compact_check import open_bundle, size_bytes
from piper_capture.export import iter_messages, decode_image
from piper_capture.compact_sync import TOPICS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', required=True)
    p.add_argument('--dataset', required=True)
    args = p.parse_args()
    source = Path(args.source).resolve()
    bundle, manifest, dataset = open_bundle(args.dataset)
    count = len(dataset)
    targets = {0, count // 2, count - 1}
    selected = {}
    cursor = 0
    for ep in manifest['episodes']:
        rows = pq.read_table(bundle / 'provenance' / f"episode_{ep['episode_index']:06d}.parquet").to_pylist()
        for local, row in enumerate(rows):
            if cursor + local in targets:
                selected[cursor + local] = row
        cursor += ep['frames']
    wanted = {}
    for index, row in selected.items():
        for key, topic in TOPICS.items():
            if key == 'depth' and not (bundle / 'depth' / f"episode_{row['episode_index']:06d}/frame_{row['frame_index']:06d}.png").is_file():
                continue
            wanted[(topic, row[key + '_receive_ns'])] = (index, key)
        for name in ('arm', 'gripper'):
            wanted[(row[name + '_topic'], row[name + '_command_receive_ns'])] = (index, 'command')
    compared = []
    remaining = set(wanted)
    for _, topic, received, message, _ in iter_messages(source):
        pair = (topic, received)
        if pair not in remaining:
            continue
        index, key = wanted[pair]
        sample = dataset[index]
        if key == 'depth':
            row = selected[index]
            path = bundle / 'depth' / f"episode_{row['episode_index']:06d}/frame_{row['frame_index']:06d}.png"
            original, restored = decode_image(message), np.asarray(Image.open(path))
            np.testing.assert_array_equal(original, restored)
            compared.append(dict(sample=index, field='depth', bitwise_equal=True,
                dtype=str(restored.dtype), minimum=int(original.min()), maximum=int(original.max())))
        elif key in ('global_rgb', 'wrist_rgb'):
            field = 'observation.images.global' if key == 'global_rgb' else 'observation.images.wrist'
            original = decode_image(message, rgb=True).astype(np.float64)
            restored = np.rint(sample[field].numpy().transpose(1, 2, 0) * 255)
            mse = np.mean((original - restored)**2)
            compared.append(dict(sample=index, field=field, source_shape=list(original.shape),
                mean_absolute_error=float(np.abs(original - restored).mean()),
                psnr_db=float(10 * np.log10(255**2 / mse)) if mse > 0 else 100.))
        elif key == 'state':
            np.testing.assert_allclose(sample['observation.state'].numpy(), state_vector(message), atol=1e-7)
            velocities = dict(zip(message.name, message.velocity))
            np.testing.assert_allclose(sample['observation.joint_velocity'].numpy(), [velocities[n] for n in STATE_NAMES[:6]], atol=1e-7)
            compared.append(dict(sample=index, field='observation.state+joint_velocity', equals_actual_feedback=True))
        elif key == 'command':
            values = dict(zip(message.name, message.position))
            recorded = [values[n] for n in STATE_NAMES[:6]] + [abs(values['gripper'])]
            np.testing.assert_allclose(sample['action'].numpy(), recorded, atol=1e-7)
            compared.append(dict(sample=index, field='action', equals_actual_published_target=True))
        elif key == 'ee_pose':
            xyz, q = message.pose.position, message.pose.orientation
            np.testing.assert_allclose(sample['observation.ee_pose'].numpy(),
                [xyz.x, xyz.y, xyz.z, q.x, q.y, q.z, q.w], atol=1e-7)
            compared.append(dict(sample=index, field='observation.ee_pose', equals_actual_feedback=True))
        remaining.remove(pair)
        if not remaining:
            break
    if remaining:
        raise ValueError('Source timestamps could not be found: ' + repr(remaining))
    metadata = yaml.safe_load((source / 'bag/metadata.yaml').read_text())['rosbag2_bagfile_information']
    original_s = metadata['duration']['nanoseconds'] / 1e9
    raw_bytes = size_bytes(source)
    aligned_bytes = size_bytes(source.parent / 'aligned')
    new_bytes = size_bytes(bundle)
    latest_sync = sorted((bundle / 'provenance/sessions').glob('*/sync_report.json'), key=lambda p: p.stat().st_mtime)[-1]
    scope = json.loads(latest_sync.read_text())
    report = dict(status='passed', real_recording=not manifest['synthetic'], source=str(source),
        old_recording_duration_s=original_s, old_raw_bytes=raw_bytes, old_aligned_bytes=aligned_bytes,
        old_combined_bytes=raw_bytes + aligned_bytes,
        old_30s_estimated_bytes=(raw_bytes + aligned_bytes) * 30 / original_s,
        old_estimate_note='30s old footprint is proportional estimate from whole recording average, not a separately measured 30s bag.',
        new_bundle=str(bundle), new_bytes=new_bytes, new_frames=count,
        new_usable_duration_s=count / manifest['fps'], new_episodes=len(manifest['episodes']),
        new_normalized_30s_bytes=new_bytes * 30 / (count / manifest['fps']),
        comparison_scope=dict(start_offset_s=scope['start_offset_s'], source_window_s=scope['scope_seconds'],
            invalid_windows='split/excluded; source and existing aligned export unchanged'),
        source_comparisons=compared,
        limitations=['No new robot motion or live camera performance test.',
            'H.264 is lossy; metrics describe these sampled frames, not a universal task-success guarantee.'])
    write_json(bundle / 'storage_benchmark.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
