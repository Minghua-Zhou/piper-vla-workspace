"""Single-arm PiPER data transform. No robot clients or inference execution."""
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from .common import STATE_NAMES, data_path, write_json


def image_uint8(image):
    image = np.asarray(image)
    if image.ndim != 3:
        raise ValueError('Expected three dimensional RGB image')
    if image.shape[0] == 3 and image.shape[-1] != 3:
        image = np.transpose(image, (1, 2, 0))
    if np.issubdtype(image.dtype, np.floating):
        if not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
            raise ValueError('Float images must be finite in [0,1] (LeRobot convention)')
        image = np.rint(image * 255).astype(np.uint8)
    if image.dtype != np.uint8 or image.shape[-1] != 3:
        raise ValueError('Expected RGB uint8 HxWx3')
    return image


@dataclass(frozen=True)
class PiperInputs:
    """Use in data_transforms for both inference and fine-tuning; no resizing on disk."""
    def __call__(self, data):
        base = image_uint8(data['observation/image'])
        wrist = image_uint8(data['observation/wrist_image'])
        state = np.asarray(data['observation/state'], dtype=np.float32)
        if state.shape != (7,) or not np.isfinite(state).all():
            raise ValueError('PiPER state must be joint1..joint6 rad + gripper m, shape (7,)')
        out = {'state': state,
               'image': {'base_0_rgb': base, 'left_wrist_0_rgb': wrist,
                         'right_wrist_0_rgb': np.zeros_like(base)},
               'image_mask': {'base_0_rgb': np.True_, 'left_wrist_0_rgb': np.True_, 'right_wrist_0_rgb': np.False_},
               'prompt': str(data['prompt'])}
        if 'actions' in data:
            actions = np.asarray(data['actions'], dtype=np.float32)
            if actions.shape[-1] != 7 or not np.isfinite(actions).all():
                raise ValueError('Expected absolute 7D PiPER actions')
            out['actions'] = actions
        return out


@dataclass(frozen=True)
class PiperOutputs:
    def __call__(self, data):
        return {'actions': np.asarray(data['actions'])[..., :7]}


def sample_input(export_dir, sample):
    export_dir = Path(export_dir)
    return {'observation/image': np.asarray(Image.open(export_dir / sample['observation']['global_rgb']['path']).convert('RGB')),
            'observation/wrist_image': np.asarray(Image.open(export_dir / sample['observation']['wrist_rgb']['path']).convert('RGB')),
            'observation/state': np.asarray(sample['state']['values'], dtype=np.float32),
            'prompt': sample['task']}


def model_image_entry(data, openpi_root='/home/minghuaz/pan1/openpi'):
    # The exact helper used by this checkout's transforms.ResizeImages(224,224).
    sys.path.insert(0, str(Path(openpi_root) / 'packages/openpi-client/src'))
    from openpi_client import image_tools
    return {**data, 'image': {k: image_tools.resize_with_pad(v, 224, 224) for k, v in data['image'].items()}}


def validate(args):
    path = data_path(args.export_dir)
    rows = [json.loads(line) for line in (path / 'samples.jsonl').open()]
    if not rows:
        raise ValueError('No samples')
    shapes = {}
    for row in rows:
        assert row['state']['names'] == STATE_NAMES
        original = sample_input(path, row)
        model = model_image_entry(PiperInputs()(original), args.openpi_root)
        for key, arr in model['image'].items():
            assert arr.dtype == np.uint8 and arr.shape == (224, 224, 3)
        assert model['state'].shape == (7,) and model['state'].dtype == np.float32
        assert not model['image_mask']['right_wrist_0_rgb']
        for key in ('global_rgb', 'wrist_rgb'):
            r = row['observation'][key]
            raw = original['observation/image' if key == 'global_rgb' else 'observation/wrist_image']
            assert raw.shape == (r['height'], r['width'], 3) and raw.dtype == np.uint8
            shapes[key] = list(raw.shape)
        for key in ('depth', 'aligned_depth'):
            if key not in row['observation']:
                continue
            depth = row['observation'][key]
            filename = path / depth['path']
            if filename.suffix == '.npy':
                arr = np.load(filename, allow_pickle=False)
                assert arr.dtype == np.dtype('float32' if depth['encoding'].upper() == '32FC1' else 'float64')
            else:
                import cv2
                arr = cv2.imread(str(filename), cv2.IMREAD_UNCHANGED)
                assert arr.dtype == np.uint16
            assert arr.shape == (depth['height'], depth['width'])
        assert model['prompt'] == row['task']
    report = {'samples_checked': len(rows), 'all_images_decode': True, 'original_rgb_shapes': shapes,
              'state_names': STATE_NAMES, 'state_shape': [7], 'state_dtype': 'float32',
              'model_image_fields': {k: {'shape': list(v.shape), 'dtype': str(v.dtype)} for k, v in model['image'].items()},
              'image_masks': {k: bool(v) for k, v in model['image_mask'].items()},
              'prompt': model['prompt'], 'resize_implementation': 'local openpi_client.image_tools.resize_with_pad(224,224)',
              'scope': 'image/state/task adapter validation; no checkpoint, normalization, tokenizer or policy inference run'}
    write_json(path / 'adapter_validation.json', report)
    # A real recorded sample at model image entry, before normalization/tokenization/padding.
    np.savez_compressed(path / 'openpi_observation_example.npz', state=model['state'],
                        **model['image'], prompt=np.asarray(model['prompt']))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report
