"""Offline regression coverage for coupled raw/qualified episode deletion."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import av
import pyarrow.parquet as pq
from unittest.mock import patch

from piper_capture.common import write_json
from piper_capture.episode_manage import main
from piper_capture.streaming_dataset import CompactDataset
from test_compact_storage import packet


class EpisodeDeleteTest(unittest.TestCase):
    def test_delete_follows_request_id_after_renumbering(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            dataset = directory / 'raw'
            sessions = directory / 'sessions'
            custom = directory / 'custom' / 'second'
            writer = CompactDataset(dataset, version='v3.0', synthetic=True)
            try:
                for index, session in enumerate((sessions / 'first', custom)):
                    key = f'request-{index}'
                    for i in range(3):
                        frame = packet(i)
                        frame['request_id'] = key
                        writer.add(frame)
                    entry = writer.finish(result='success', label='regrasp',
                                          quality_session=str(session) if index else None)
                    self.assertEqual(entry['label'], 'regrasp')
                    q = session / 'pi05_quality'
                    write_json(q / 'report.json', dict(source=str(dataset), request_id=key, source_episode=index))
                    (q / 'lerobot').mkdir()
                    (q / 'depth').mkdir()
            finally:
                writer.close()

            other = sessions / 'other' / 'pi05_quality'
            write_json(other / 'report.json', dict(source='/different/raw', request_id='request-0'))
            def delete(*flags):
                with patch.object(sys, 'argv', ['episode', 'delete', '0', '--dataset', str(dataset),
                                                '--save-dir', str(sessions), *flags]):
                    main()
            delete()
            first = sessions / 'first' / 'pi05_quality'
            self.assertTrue(first.exists())
            archives = directory / 'raw.deleted-episodes'
            self.assertFalse(archives.exists())
            original_manifest = (dataset / 'manifest.json').read_bytes()
            with patch('piper_capture.episode_manage.copy_clip', side_effect=OSError('simulated write failure')):
                with self.assertRaisesRegex(OSError, 'simulated'):
                    delete('--apply')
            self.assertEqual((dataset / 'manifest.json').read_bytes(), original_manifest)
            self.assertTrue(first.exists())
            self.assertEqual(list(archives.iterdir()), [])

            # Simulate a crash just after the swap. Retrying the same command
            # finishes the first delete instead of removing the new episode 0.
            with patch('piper_capture.episode_manage.finish_delete', side_effect=InterruptedError):
                with self.assertRaises(InterruptedError):
                    delete('--apply')
            self.assertTrue((dataset / '.delete-cleanup.json').is_file())
            delete('--apply')
            self.assertFalse((dataset / '.delete-cleanup.json').exists())
            self.assertFalse((archives / '.pending').exists())
            backups = list(archives.iterdir())
            self.assertEqual(len(backups), 1)
            backup = backups[0]
            removed = json.loads((backup / 'deleted.json').read_text())
            self.assertEqual((removed['source_episode'], removed['request_id']), (0, 'request-0'))
            copied = json.loads((backup / 'manifest.json').read_text())['episodes']
            self.assertEqual([(ep['episode_index'], ep['request_id'], ep['frames']) for ep in copied],
                             [(0, 'request-0', 3)])
            self.assertEqual(pq.read_table(backup / 'lerobot/data').num_rows, 3)
            self.assertEqual(pq.read_table(backup / 'depth/index.parquet').num_rows, 3)
            self.assertEqual(len(list((backup / 'depth').rglob('*.png'))), 3)
            videos = list((backup / 'lerobot/videos').rglob('*.mp4'))
            self.assertEqual(len(videos), 2)
            for video in videos:
                with av.open(str(video)) as stream:
                    self.assertEqual(len(list(stream.decode(video=0))), 3)
            self.assertFalse(first.exists())
            self.assertTrue((custom / 'pi05_quality/depth').exists())
            entries = json.loads((dataset / 'manifest.json').read_text())['episodes']
            self.assertEqual([(ep['episode_index'], ep['label']) for ep in entries], [(0, 'regrasp')])
            delete('--apply')
            self.assertFalse((custom / 'pi05_quality').exists())
            self.assertTrue((other / 'report.json').exists())
            self.assertEqual(len(list(archives.iterdir())), 2)
            self.assertFalse(list(directory.glob('*.before-delete-*')))
