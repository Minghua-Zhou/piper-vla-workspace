"""Verify a Piper LeRobot v3.0 validation bundle and write a review sheet."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import av
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw


def require(ok, message):
    if not ok:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('--episodes', required=True, type=int, help='Number of demonstrations performed')
    parser.add_argument('--task', default='put the green block into the brown container')
    parser.add_argument('--output', type=Path, help='Defaults to contact_sheet.jpg in the bundle')
    args = parser.parse_args()
    root = args.bundle / 'lerobot'
    manifest = json.loads((args.bundle / 'manifest.json').read_text())
    info = json.loads((root / 'meta/info.json').read_text())
    episodes = pd.read_parquet(root / 'meta/episodes').sort_values('episode_index')
    tasks = pd.read_parquet(root / 'meta/tasks.parquet')
    data = pd.read_parquet(root / 'data').sort_values('index')
    fps = info['fps']
    require(manifest['status'] == 'ready' and info['codebase_version'] == 'v3.0' and fps == 15, 'Expected completed v3.0 / 15 fps')
    require(0 < args.episodes == len(episodes) == info['total_episodes'] == len(manifest['episodes']), 'Demo count mismatch')
    require(len(data) == info['total_frames'] and np.array_equal(data['index'], np.arange(len(data))), 'Dataset frame index mismatch')
    require(episodes['length'].sum() == len(data), 'Episode lengths do not cover the data table')
    for key in data:
        values = np.stack(data[key])
        require(np.isfinite(values).all(), f'Non-finite {key}')
        if key in ('observation.state', 'action'):
            require(values.shape == (len(data), 7), f'Expected seven dimensions for {key}')
            q01, q99 = np.quantile(values, [.01, .99], axis=0)
            print(key, 'q01', q01.tolist(), 'q99', q99.tolist())

    # Each camera file can contain multiple demos. Map actual PTS to declared ranges.
    segments = defaultdict(list)
    sheet = Image.new('RGB', (4 * 240, args.episodes * 2 * 205), 'white')
    draw = ImageDraw.Draw(sheet)
    for ep, (_, meta) in enumerate(episodes.iterrows()):
        rows = data[data.episode_index == ep]
        n = len(rows)
        require(meta.episode_index == ep and n == meta.length and n >= 100, f'Episode {ep} length {n}')
        require(np.array_equal(rows.frame_index, np.arange(n)) and
                np.allclose(rows.timestamp, np.arange(n) / fps, atol=1e-5, rtol=0), f'Episode {ep} time grid')
        proof = pd.read_parquet(args.bundle / f'provenance/episode_{ep:06d}.parquet')
        require(len(proof) == n and np.all(np.abs(np.diff(proof.tick_ns) - 1e9/fps) <= 1000), f'Episode {ep} source time gap')
        require(list(meta.tasks) == [args.task] and tasks.loc[args.task, 'task_index'] == rows.task_index.iloc[0]
                and rows.task_index.nunique() == 1, f'Episode {ep} task mismatch')
        width = np.stack(rows['observation.state'])[:, -1]
        # Review candidates: strongest closing and subsequent opening of measured gripper.
        grasp = int(np.argmin(np.diff(width))) + 1
        place = grasp + 1 + int(np.argmax(np.diff(width[grasp:]))) if grasp < n-1 else grasp
        for cam, name in enumerate(('global', 'wrist')):
            key = 'observation.images.' + name
            prefix = 'videos/' + key
            path = root / info['video_path'].format(video_key=key, chunk_index=int(meta[prefix+'/chunk_index']),
                                                   file_index=int(meta[prefix+'/file_index']))
            start, end = [round(meta[prefix+'/'+edge] * fps) for edge in ('from_timestamp', 'to_timestamp')]
            require(end - start == n, f'Episode {ep} {name} metadata range mismatch')
            segments[path].append((start, end, ep, cam, name, [0, grasp, place, n-1]))
        print(f'Episode {ep}: {n} frames, {n/fps:.1f} s')
    require(set(segments) == set((root / 'videos').rglob('*.mp4')), 'Video file inventory mismatch')
    for path, ranges in segments.items():
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            require(stream.codec_context.name == 'h264' and stream.pix_fmt == 'yuv420p', f'Unexpected codec or pixel format in {path}')
            frames = container.decode(stream)
            cursor = 0
            for start, end, ep, cam, name, picks in ranges:
                require(start == cursor, f'Shard gap or overlap in {path}')
                for i in range(end-start):
                    frame = next(frames, None)
                    require(frame is not None and abs(frame.time - cursor/fps) < 1e-4, f'Missing or mistimed frame {cursor} in {path}')
                    cursor += 1
                    for col, pick in enumerate(picks):
                        if i == pick:
                            tile = frame.to_image().convert('RGB')
                            tile.thumbnail((240, 180))
                            x, y = 240*col, 205*(2*ep+cam)
                            sheet.paste(tile, (x, y))
                            label = ('start', 'grasp?', 'place?', 'end')[col]
                            draw.text((x+4, y+182), f'{ep} {name} {label} #{i}', fill='black')
            require(next(frames, None) is None, f'Extra decoded frames in {path}')
    output = args.output or args.bundle / 'contact_sheet.jpg'
    sheet.save(output)
    print('PASS', output)


if __name__ == '__main__':
    main()
