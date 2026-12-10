import unittest

from piper_capture.camera_timing import SECOND_NS, global_rate_window


class C960RateWindowTest(unittest.TestCase):
    start = 10 * SECOND_NS

    def samples(self, duration=5, source_hz=30, received_hz=30):
        # Place a frame 1 ms inside each nominal window edge.
        return [(self.start + round(i * SECOND_NS / received_hz) + 1_000_000,
                 self.start + round(i * SECOND_NS / source_hz), i + 5)
                for i in range(-2, 30 * duration + 3)]

    def test_one_frame_across_edge_with_continuous_source(self):
        for duration in (2, 5, 60):
            frames = self.samples(duration)
            arrival, header, seq = frames[2]
            frames[2] = (arrival - 2_000_000, header, seq)
            gate = global_rate_window(frames, self.start, self.start + duration * SECOND_NS)
            self.assertEqual(gate['unique_frames'], 30 * duration - 1)
            self.assertEqual(gate['reason'], 'verified_boundary_jitter')
            self.assertTrue(gate['passed'])

    def test_source_loss_or_dds_loss_even_with_enough_arrivals(self):
        frames = self.samples(source_hz=31, received_hz=31)
        self.assertTrue(self.check(frames)['passed'])
        del frames[50]
        self.assertEqual(self.check(frames)['reason'], 'publication_sequence_gap_or_reset')
        frames = [(a, h, i) for i, (a, h, _) in enumerate(frames)]
        self.assertEqual(self.check(frames)['reason'], 'source_timestamp_gap_or_reset')

    def check(self, frames):
        return global_rate_window(frames, self.start, self.start + 5 * SECOND_NS)

    def test_no_waiver_for_missing_evidence_or_slow_cadence(self):
        frames = self.samples()
        a, h, s = frames[2]
        frames[2] = (a - 2_000_000, h, s)
        self.assertFalse(self.check(frames[:-3])['passed'])  # No right bracket.
        self.assertFalse(self.check([(a, h, None) for a, h, _ in frames])['passed'])
        for source, delivery in ((29.8, 29.8), (30, 29.8), (28, 28)):
            slow = self.samples(source_hz=source, received_hz=delivery)
            # Position the first frame outside the window to expose the deficit.
            slow = [(a - 2_000_000, h, s) for a, h, s in slow]
            self.assertFalse(self.check(slow)['passed'])
