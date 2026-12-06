"""Checkpoint integrity and resume tests for the read-only E1 dry-run runner."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.e1 import dry_run as d
from experiments.e1 import pipeline as p


class DryRunCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads(Path(p.__file__).with_name('config.json').read_text(encoding='utf-8'))
        self.keys = [(0, 0), (10, 0), (11, 0), (12, 0), (13, 0)]
        self.calls = []

    def fake_generate(self, sources, cfg, *, divisor, start, stop, on_sample, collect):
        requested = stop - start
        produced = 0
        failures = []
        for pos in range(start, stop):
            cid, ix = self.keys[pos]
            labels = list(p.CLASS_TO_LABELS[cid])
            target = None if len(labels) == 1 else cfg['overlap_bins'][ix % 4]
            self.calls.append(pos)
            if pos == 3:
                row = None
                statistic = {'accepted': False, 'attempts': cfg['max_attempts'],
                             'rejected': {'target_bin_not_met': cfg['max_attempts']},
                             'seconds': .02, 'fallback_v2_candidates_examined': [{'attempt': 2}]}
                failures.append({'class_id': cid, 'index': ix, 'target_bin': target,
                                 'attempts': cfg['max_attempts']})
            else:
                row = {'overlap_bin': target, 'png_sha256': ('a' if pos % 2 else 'b') * 64}
                statistic = {'accepted': True, 'attempts': 1, 'rejected': {}, 'seconds': .01}
                produced += 1
            on_sample(pos, row, np.zeros((36, 36), np.uint8), statistic)
        return [], [], {'requested': requested, 'produced': produced, 'failures': failures}

    def test_chunk_checkpoint_resume_skips_verified_chunks_and_aggregates_block(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'dry'
            with patch.object(d, 'plan', side_effect=lambda cfg, divisor: iter(self.keys)), \
                    patch.object(p, 'generate', side_effect=self.fake_generate):
                first = d.run_chunks({}, self.cfg, {'input': 'locked'}, root, chunk_size=2,
                                     max_new_chunks=1)
                self.assertEqual(first['status'], 'INCOMPLETE')
                first_chunk = (root / 'chunks' / 'chunk-00000.json').read_bytes()
                second = d.run_chunks({}, self.cfg, {'input': 'locked'}, root, chunk_size=2,
                                      resume=True, max_new_chunks=1)
                self.assertEqual(second['status'], 'INCOMPLETE')
                self.assertEqual((root / 'chunks' / 'chunk-00000.json').read_bytes(), first_chunk)
                final = d.run_chunks({}, self.cfg, {'input': 'locked'}, root, chunk_size=2,
                                     resume=True)
            self.assertEqual(self.calls, [0, 1, 2, 3, 4])
            self.assertEqual(final['checked'], 5)
            self.assertEqual(final['pass'], 4)
            self.assertEqual(final['blocked_count'], 1)
            self.assertEqual(final['blocked'][0]['sample_id'], 'e1-train-12-000000')
            self.assertEqual(final['blocked'][0]['rejection_gates'], {'target_bin_not_met': 256})
            self.assertEqual(final['status'], 'BLOCKED')
            self.assertEqual(json.loads((root / 'state.json').read_text())['status'], 'BLOCKED')
            for path in (root / 'chunks').glob('chunk-*.json'):
                if path.name.endswith('.sha256'):
                    continue
                sidecar = path.with_name(path.name + '.sha256').read_text()
                self.assertEqual(sidecar.split()[0], d.sha_bytes(path.read_bytes()))
            self.assertFalse(list(root.rglob('*.png')))
            self.assertFalse((root / 'manifest.jsonl').exists())

    def test_identity_change_and_chunk_corruption_fail_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'dry'
            with patch.object(d, 'plan', side_effect=lambda cfg, divisor: iter(self.keys)), \
                    patch.object(p, 'generate', side_effect=self.fake_generate):
                d.run_chunks({}, self.cfg, {'input': 'one'}, root, chunk_size=2, max_new_chunks=1)
                with self.assertRaisesRegex(ValueError, 'identity changed'):
                    d.run_chunks({}, self.cfg, {'input': 'two'}, root, chunk_size=2,
                                 resume=True, max_new_chunks=1)
                chunk = root / 'chunks' / 'chunk-00000.json'
                chunk.write_bytes(chunk.read_bytes() + b' ')
                with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                    d.run_chunks({}, self.cfg, {'input': 'one'}, root, chunk_size=2,
                                 resume=True, max_new_chunks=1)

    def test_incomplete_chunk_is_never_published_pass(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'dry'

            def interrupted(*args, **kwargs):
                kwargs['on_sample'](0, None, None, {'accepted': False, 'attempts': 1, 'rejected': {}, 'seconds': .1})
                raise RuntimeError('simulated interruption')

            with patch.object(d, 'plan', side_effect=lambda cfg, divisor: iter(self.keys)), \
                    patch.object(p, 'generate', side_effect=interrupted):
                with self.assertRaisesRegex(RuntimeError, 'simulated interruption'):
                    d.run_chunks({}, self.cfg, {'input': 'locked'}, root, chunk_size=2)
            self.assertFalse((root / 'chunks' / 'chunk-00000.json').exists())
            self.assertEqual(json.loads((root / 'state.json').read_text())['status'], 'INTERRUPTED')


if __name__ == '__main__':
    unittest.main()
