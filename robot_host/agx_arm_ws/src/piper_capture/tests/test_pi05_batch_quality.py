from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from piper_capture.common import write_json
from piper_capture.pi05_batch_quality import clean_batch


class BatchQualityTest(unittest.TestCase):
    def test_pending_cached_rejected_and_explicit_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / 'raw'
            sessions = Path(tmp) / 'sessions'
            raw.mkdir()
            (raw / '.writer.lock').touch()
            entries = []
            for i in range(3):
                entry = dict(episode_index=i, request_id=str(i))
                session = sessions / str(i)
                if i != 1:  # One legacy session must be discovered by request ID.
                    entry['quality_session'] = str(session)
                entries.append(entry)
                write_json(session / 'compact_status.json', dict(dataset=str(raw), request_id=str(i),
                                                               status='complete', outcome='stop'))
            write_json(raw / 'manifest.json', dict(format='v3.0', status='ready', episodes=entries))
            def prepare(bundle, status, root, report):
                report.update(request_id=status['request_id'], cameras={
                    cam: dict(video_gate=dict(passed=True)) for cam in ('global', 'wrist')})
                if status['request_id'] == '1':
                    report['failures'].append('stationary_fraction')
                else:
                    root.mkdir()
                    (root.parent / 'depth').mkdir()
                    (root.parent / 'depth/index.parquet').touch()
            with patch('piper_capture.pi05_quality.prepare', side_effect=prepare) as worker:
                self.assertEqual(clean_batch(raw, sessions, []), 2)
                self.assertEqual(worker.call_count, 3)
                self.assertEqual(clean_batch(raw, sessions, []), 2)
                self.assertEqual(worker.call_count, 3)
                self.assertEqual(clean_batch(raw, sessions, [1]), 2)
                self.assertEqual(worker.call_count, 4)
                self.assertEqual(clean_batch(raw, sessions, [0, 2]), 0)
                self.assertEqual(worker.call_count, 4)
                self.assertTrue(json.loads((sessions / '2/pi05_quality/report.json').read_text())['passed'])
                (sessions / '2/compact_status.json').unlink()
                output = StringIO()
                with redirect_stdout(output):
                    self.assertEqual(clean_batch(raw, sessions, []), 1)
                self.assertEqual(output.getvalue().splitlines()[-1], '未清洗成功的 episode 编号：1 2')
                with self.assertRaisesRegex(ValueError, '编号'):
                    clean_batch(raw, sessions, [9])
