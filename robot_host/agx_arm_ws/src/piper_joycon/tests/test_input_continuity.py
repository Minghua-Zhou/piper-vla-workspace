"""Distinguish raw HID gaps from skipped controller snapshots."""
from test_hid import calibrated, report
from test_joycon_controller import Harness


def test_continuous_reports_during_gate_wait_do_not_pause():
    h = Harness()
    h.tick(['plus'], gap_count=0)
    # The gate service spins ROS while HID keeps receiving. The next control
    # snapshot is 270 ms later, but no adjacent raw reports were >150 ms apart.
    h.now += .25
    h.seq += 17
    out = h.tick(gap_count=0)
    assert out.state == 'READY'
    assert not h.controller.input_paused
    assert h.controller.diagnostics['snapshot_gap_s'] > .15


def test_raw_gap_survives_newer_reports_before_next_tick():
    h = Harness()
    h.tick(['plus'], gap_count=0)
    out = h.tick(['zr'], gap_count=1)
    assert not out.stop
    assert h.controller.input_paused
    assert h.controller.diagnostics['raw_gap_detected']
    h.tick(['zr'], gap_count=1)
    assert h.controller.input_paused
    h.tick(gap_count=1)
    assert not h.controller.input_paused


def test_stale_current_report_still_pauses_without_gap_event():
    h = Harness()
    h.tick(['plus'], gap_count=0)
    stamp, seq = h.now, h.seq
    h.now += .16
    h.tick(['zr'], stamp=stamp, seq=seq, gap_count=0)
    assert h.controller.input_paused


def test_gap_counter_cannot_go_backwards_or_change_on_same_frame():
    for change in ('backwards', 'same_frame'):
        h = Harness()
        h.tick(gap_count=2)
        kwargs = dict(gap_count=1) if change == 'backwards' else dict(
            gap_count=3, stamp=h.now, seq=h.seq)
        assert h.tick(**kwargs).stop


def test_live_gap_metadata_cannot_disappear():
    h = Harness()
    h.tick(gap_count=0)
    assert h.tick().stop


def test_reader_counts_real_gaps_and_keeps_event_through_burst():
    p = calibrated()
    assert p.frame.gap_count == 0
    stamp = p.frame.stamp
    p.accept(report(140), stamp + .16)
    assert p.frame.gap_count == 1
    for i in range(141, 150):
        p.accept(report(i), stamp + .16 + (i - 140) * .001)
    assert p.frame.gap_count == 1
    assert not p.accept(report(149), p.frame.stamp + .2)
    assert p.frame.gap_count == 1


def test_reader_ordinary_reports_do_not_count_controller_wait_as_gap():
    p = calibrated()
    start = p.frame.stamp
    for i in range(140, 160):
        p.accept(report(i), start + (i - 139) * .015)
    assert p.frame.stamp - start > .15
    assert p.frame.gap_count == 0
