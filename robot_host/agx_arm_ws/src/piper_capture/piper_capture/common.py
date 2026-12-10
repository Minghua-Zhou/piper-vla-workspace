import json
import os
import re
from pathlib import Path

DATA_ROOT = Path(os.environ.get('PIPER_DATA_ROOT', '/home/minghuaz/pan1/piper_data')).expanduser()
JOINTS = [f'joint{i}' for i in range(1, 7)]
STATE_NAMES = JOINTS + ['gripper']
STREAMS = {
    'global_rgb': '/piper/global/image_raw',
    'wrist_rgb': '/piper/wrist/color/image_raw',
    'depth': '/piper/wrist/depth/image_rect_raw',
    'aligned_depth': '/piper/wrist/aligned_depth_to_color/image_raw',
    'state': '/feedback/joint_states',
}
CAMERA_INFO = {
    'global_rgb': '/piper/global/camera_info',
    'wrist_rgb': '/piper/wrist/color/camera_info',
    'depth': '/piper/wrist/depth/camera_info',
    'aligned_depth': '/piper/wrist/aligned_depth_to_color/camera_info',
}


WRIST_TONE_CURVE = bytes(round(255 * (level / 255) ** 0.50) for level in range(256))


def enhance_wrist_rgb(rgb):
    """Preserve dark stroke detail, then brighten wrist shadows and midtones."""
    import cv2
    import numpy as np
    contrast, dark_detail_gain = 1.04, 1.85
    blurred = cv2.GaussianBlur(rgb, (5, 5), 1.0)
    dark_detail = cv2.subtract(blurred, rgb)
    detailed = cv2.addWeighted(rgb, contrast, dark_detail, -dark_detail_gain,
                               128 * (1 - contrast))
    return cv2.LUT(detailed, np.frombuffer(WRIST_TONE_CURVE, dtype=np.uint8))


def canonical_task(value):
    if not isinstance(value, str):
        raise ValueError('Use an English task instruction.')
    value = ' '.join(value.strip().rstrip('.').lower().split())
    if not re.fullmatch(r"[a-z][a-z0-9 ',-]*", value):
        raise ValueError('Use an English task instruction.')
    return value


def data_path(path):
    """Resolve an explicit path; DATA_ROOT is a default, not a confinement rule."""
    return Path(path).expanduser().resolve()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def stamp_ns(msg):
    header = getattr(msg, 'header', None)
    return (int(header.stamp.sec) * 1_000_000_000 + int(header.stamp.nanosec)) if header else None


def state_vector(msg):
    if len(msg.name) != len(set(msg.name)):
        raise ValueError('Duplicate joint names')
    values = dict(zip(msg.name, msg.position))
    missing = set(STATE_NAMES) - values.keys()
    if missing:
        raise ValueError('Missing state joints: ' + ','.join(sorted(missing)))
    import math
    state = [float(values[n]) for n in STATE_NAMES]
    if not all(math.isfinite(x) for x in state):
        raise ValueError('Non-finite state')
    return state
