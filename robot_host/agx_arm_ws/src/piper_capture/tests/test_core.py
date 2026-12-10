from types import SimpleNamespace

import numpy as np
import pytest
from sensor_msgs.msg import Image, JointState

from piper_capture.adapter import PiperInputs
from piper_capture.common import JOINTS, STATE_NAMES, data_path, state_vector
from piper_capture.export import Timeline, action_at, assign_times, choose_time_base, decode_image, find_discontinuities
from piper_capture.lerobot_export import complete_runs


def test_state_order_and_units_are_by_name():
    state = JointState(name=['gripper'] + JOINTS[::-1], position=[0.023, 6., 5., 4., 3., 2., 1.])
    assert state_vector(state) == [1., 2., 3., 4., 5., 6., 0.023]
    state.name[-1] = 'other'
    with pytest.raises(ValueError, match='Missing state'):
        state_vector(state)


@pytest.mark.parametrize('encoding,dtype', [('16UC1', np.uint16), ('32FC1', np.float32), ('64FC1', np.float64)])
def test_depth_keeps_padding_big_endian_and_precision(encoding, dtype):
    original = np.array([[0, 65535], [1.25 if 'F' in encoding else 1, 32000]], dtype=dtype)
    be = original.astype(np.dtype(dtype).newbyteorder('>'))
    data = b''.join(row.tobytes() + b'\x00' * 8 for row in be)
    msg = Image(width=2, height=2, step=2 * np.dtype(dtype).itemsize + 8,
                encoding=encoding, is_bigendian=1, data=data)
    decoded = decode_image(msg)
    assert decoded.dtype == original.dtype
    assert np.array_equal(decoded, original)


def test_clock_fallback_is_global_and_explained():
    streams = {k: [{'header_stamp_ns': 1_000_000_000, 'bag_timestamp_ns': 1_000_000_010}]
               for k in ['global_rgb', 'wrist_rgb', 'depth', 'state']}
    streams['depth'][0]['header_stamp_ns'] = 0
    base, report = choose_time_base(streams, 'auto', 1000)
    assert base == 'bag' and 'depth' in report['reasons'][0]
    with pytest.raises(ValueError, match='Header pairing rejected'):
        choose_time_base(streams, 'header', 1000)


def test_one_stale_startup_frame_does_not_replace_clock_for_whole_bag():
    streams = {k: [{'header_stamp_ns': 1_000_000_000, 'bag_timestamp_ns': 1_000_000_010} for _ in range(100)]
               for k in ['global_rgb', 'wrist_rgb', 'depth', 'state']}
    streams['wrist_rgb'][0]['header_stamp_ns'] = 1
    base, report = choose_time_base(streams, 'auto', 1000)
    assert base == 'header'
    assert report['streams']['wrist_rgb']['usable_header_fraction'] == .99


def test_command_hold_is_causal_and_never_fills_from_state():
    arm = Timeline([{'event_id': 0, 'topic': '/control/move_j', 'matched_timestamp_ns': 100,
                     'targets': {'arm': [1., 2., 3., 4., 5., 6.]}}])
    gripper = Timeline([{'event_id': 1, 'topic': '/control/joint_states', 'matched_timestamp_ns': 200,
                         'targets': {'gripper': .02}}])
    assert action_at(150, arm, gripper, 1000, True)[0] is None
    assert action_at(250, arm, gripper, 1000, False)[0] is None
    row, reason = action_at(250, arm, gripper, 1000, True)
    assert reason is None and row['values'] == [1., 2., 3., 4., 5., 6., .02]
    assert action_at(2000, arm, gripper, 1000, True)[1] == 'target_hold_exceeds_max_age'


def test_no_stitching_over_missing_action_or_observation():
    rows = [{'tick_index': i, 'task': 'fixture', 'action': {'values': [0]*7}} for i in [0, 1, 3, 4, 5, 6, 7]]
    rows[4]['action'] = None
    assert [[r['tick_index'] for r in run] for run in complete_runs(rows)] == [[0, 1], [3, 4], [6, 7]]


def test_model_camera_roles_and_mask():
    data = PiperInputs()({'observation/image': np.zeros((20, 30, 3), dtype=np.uint8),
                          'observation/wrist_image': np.ones((3, 8, 10), dtype=np.float32),
                          'observation/state': np.arange(7), 'prompt': 'fixture'})
    assert data['image']['left_wrist_0_rgb'].shape == (8, 10, 3)
    assert data['image']['left_wrist_0_rgb'].max() == 255
    assert not data['image_mask']['right_wrist_0_rgb']
    assert data['state'].dtype == np.float32


def test_explicit_data_root_is_allowed(tmp_path):
    assert data_path(tmp_path / 'other') == tmp_path / 'other'


def test_command_clock_is_included_in_global_audit():
    streams = {k: [{'header_stamp_ns': 1_000_000_000, 'bag_timestamp_ns': 1_000_000_010}]
               for k in ['global_rgb', 'wrist_rgb', 'depth', 'state']}
    streams['commands'] = [{'header_stamp_ns': 0, 'bag_timestamp_ns': 1_000_000_010}]
    base, report = choose_time_base(streams, 'auto', 1000)
    assert base == 'bag' and any('commands' in r for r in report['reasons'])


def test_clock_reset_is_detected_before_timestamp_sorting():
    rows = [{'header_stamp_ns': h, 'bag_timestamp_ns': b, 'ordinal': i}
            for i, (h, b) in enumerate([(1_000_000_000, 1_001_000_000), (900_000_000, 1_067_000_000)])]
    cuts = find_discontinuities({'wrist_rgb': rows}, [], 250)
    assert 1_001_000_000 < cuts[0]['cut_receive_ns'] < 1_067_000_000
    assert 'header_clock_went_backwards' in cuts[0]['reasons']


def test_no_stitching_even_when_tick_indices_are_adjacent():
    rows = [{'tick_index': i, 'task': 'fixture', 'action': {'values': [0]*7},
             'segment_index': int(i >= 2), 'timestamp_ns': i * 100_000_000} for i in range(4)]
    assert [len(r) for r in complete_runs(rows, 10)] == [2, 2]
    for r in rows:
        r['segment_index'] = 0
    rows[2]['timestamp_ns'] += 500_000_000
    rows[3]['timestamp_ns'] += 500_000_000
    assert [len(r) for r in complete_runs(rows, 10)] == [2, 2]
