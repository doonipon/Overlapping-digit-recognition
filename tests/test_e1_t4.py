"""Gates notebook/benchmark; CPU tests không được coi là GPU benchmark."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import nbformat

from experiments.e1.t4_notebook import make_notebook
from experiments.e1.t4_benchmark import estimates,verify_pilot,run_benchmark,memory_snapshot

ROOT=Path(__file__).resolve().parents[1]


class T4PreparationTests(unittest.TestCase):
    def test_notebook_schema_defaults_and_no_training_command(self):
        notebook=make_notebook('a'*64);nbformat.validate(notebook)
        codes=[ ''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code']
        for code in codes:compile(code,'t4-cell','exec')
        combined='\n'.join(codes)
        self.assertIn("MODE='pilot'",combined);self.assertIn('DATA_BENCHMARK=False',combined)
        self.assertIn("os.environ['CUDA_VISIBLE_DEVICES']='0'",combined)
        self.assertNotIn('experiments.e1.train',combined.replace('from experiments.e1.train import cuda_preflight',''))
        self.assertNotIn("'--train'",combined);self.assertNotIn("'--divisor','1'",combined)
        self.assertIn('experiments.e1.cpu_pipeline',combined)
        self.assertIn('CPU_EVIDENCE=None',combined)
        self.assertIn('EXPECTED_CODE_SHA=\'aaaaaaaa',combined)

    def test_forecast_from_hand_computed_step_times(self):
        keys=['data_load_seconds','h2d_seconds','forward_loss_seconds','backward_seconds','optimizer_seconds','end_to_end_seconds']
        samples=[dict(zip(keys,[.01,.02,.03,.04,.05,v])) for v in (.2,.4,.6)]
        result=estimates(samples,8)
        self.assertEqual(result['median']['end_to_end_seconds'],.4)
        self.assertEqual(result['estimated_train_only_epoch_120000_seconds'],6000)
        self.assertEqual(result['estimated_train_only_20_epochs_seconds'],120000)
        with self.assertRaises(ValueError):estimates([],8)

    def test_no_cuda_rejected_before_model_allocation(self):
        cfg=json.loads((ROOT/'experiments/e1/config.json').read_text())
        with patch('torch.cuda.is_available',return_value=False),patch('experiments.e1.t4_benchmark.CapsNet') as model:
            with self.assertRaises(RuntimeError):run_benchmark(Path('not-read'),cfg,[])
            model.assert_not_called()

    def test_full_dataset_refused_without_reading_images(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory);(path/'config.json').write_bytes((ROOT/'experiments/e1/config.json').read_bytes())
            (path/'report.json').write_text(json.dumps({'status':'PASS','failures':[]}))
            (path/'manifest.jsonl').write_text('\n'.join('{}' for _ in range(241)))
            with self.assertRaisesRegex(ValueError,'240'):verify_pilot(path,Path('not-read'),Path('not-read'))

    def test_ram_unavailable_is_explicit_not_zero(self):
        with patch.object(Path,'is_file',return_value=False):result=memory_snapshot()
        self.assertIsNone(result['rss_mib']);self.assertIsNone(result['peak_rss_mib'])


if __name__=='__main__':unittest.main()
