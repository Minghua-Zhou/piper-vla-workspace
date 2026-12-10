"""Count unique C960 images in receive-time windows; retain the raw measured rate."""
from bisect import bisect_left
from itertools import pairwise

GLOBAL_HZ = 30
SECOND_NS = 1_000_000_000


def rate_failure_text(window):
    labels = dict(insufficient_images='图像不足', publication_sequence_gap_or_reset='DDS 发布序号不连续',
                  source_timestamp_gap_or_reset='相机时间戳不连续', more_than_one_frame_short='实收缺口超过一帧',
                  missing_boundary_evidence='缺少窗口边界帧或发布序号', source_cadence_drift='源帧周期偏离标称频率',
                  delivery_stall='接收时序不稳定', no_frame_near_boundary='无相邻帧可解释窗口边界差异')
    return f'C960 实收 {window["received_hz"]:.2f} Hz，{labels.get(window["reason"], window["reason"])}'


def global_rate_window(samples, start, end):
    """Samples in arrival order: (callback ns, acquisition ns, DDS publication sequence)."""
    left = bisect_left(samples, (start,))
    right = bisect_left(samples, (end,))
    count = right - left
    duration = end - start
    deficit = GLOBAL_HZ * duration - count * SECOND_NS
    evidence = samples[max(0, left - 1):right + 1]

    def result(reason, passed=False):
        return dict(start_ns=start, end_ns=end, unique_frames=count,
                    received_hz=count * SECOND_NS / duration, reason=reason, passed=passed)

    if count < 2:
        return result('insufficient_images')
    for prev, cur in pairwise(evidence):
        if prev[2] is not None and cur[2] is not None and cur[2] != prev[2] + 1:
            return result('publication_sequence_gap_or_reset')
        interval = cur[1] - prev[1]
        if interval <= 0 or interval * GLOBAL_HZ > 1.5 * SECOND_NS:
            return result('source_timestamp_gap_or_reset')

    # The 15 Hz grid is rounded to ns. Ignore at most one ns of duration rounding.
    if deficit <= GLOBAL_HZ:
        return result('count_met', True)
    if deficit > SECOND_NS + GLOBAL_HZ:
        return result('more_than_one_frame_short')
    if left == 0 or right == len(samples) or any(row[2] is None for row in evidence):
        return result('missing_boundary_evidence')

    # With one frame falling across an edge, the source must still follow a
    # nominal 30 Hz grid. A quarter frame allows the C960's ~4 ms timestamp
    # quantization, while accumulated drift exposes sustained under-rate input.
    phase = [(header - evidence[0][1]) * GLOBAL_HZ - i * SECOND_NS
             for i, (_, header, _) in enumerate(evidence)]
    if max(phase) - min(phase) > SECOND_NS / 4:
        return result('source_cadence_drift')
    arrival_phase = [(received - evidence[0][0]) * GLOBAL_HZ - i * SECOND_NS
                     for i, (received, _, _) in enumerate(evidence)]
    if max(arrival_phase) - min(arrival_phase) > SECOND_NS / 2:
        return result('delivery_stall')
    edge_distance = min(start - samples[left - 1][0], samples[right][0] - end)
    if edge_distance * GLOBAL_HZ > SECOND_NS / 4:
        return result('no_frame_near_boundary')
    return result('verified_boundary_jitter', True)
