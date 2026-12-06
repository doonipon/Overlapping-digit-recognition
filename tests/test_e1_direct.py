"""Direct input/CPU-GPU boundary tests; fixture không thay evidence dữ liệu thật."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.e1 import inputs as i
from experiments.e1.cpu_pipeline import Progress
from experiments.e1 import t4_benchmark as b


class DirectInputTests(unittest.TestCase):
    def test_oversized_payload_is_rejected_without_full_read(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);p=root/'oversized-labels'
            with p.open('wb') as handle:handle.truncate(1024**2+2)
            with self.assertRaisesRegex(ValueError,'Oversized'):i.mnist_bytes(p,'train-labels-idx1-ubyte')
    def test_subphase_deadline_and_empty_progress_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            progress=Progress(Path(directory)/'progress.json')
            with self.assertRaises(ValueError):progress.finish()
            with self.assertRaises(TimeoutError):
                with progress.phase('deadline',budget_seconds=0):progress.event(done=0,total=1)
            self.assertEqual(progress.state['status'],'FAILED')
    def test_progress_failure_or_interrupt_never_completes(self):
        for error in [ValueError('bad hash'),KeyboardInterrupt()]:
            with tempfile.TemporaryDirectory() as directory:
                path=Path(directory)/'progress.json';progress=Progress(path)
                with self.assertRaises(type(error)):
                    with progress.phase('fixture'):raise error
                self.assertNotEqual(json.loads(path.read_text())['status'],'COMPLETE')
                with self.assertRaises(ValueError):progress.finish()

    def test_mnist_descriptor_always_rehashes_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);incoming=root/'input';incoming.mkdir();a=incoming/'images';z=incoming/'labels';a.write_bytes(b'images fixture');z.write_bytes(b'labels fixture')
            names=list(i.MNIST_RAW);pins={names[0]:i.sha(a.read_bytes()),names[1]:i.sha(z.read_bytes())}
            with patch.object(i,'MNIST_RAW',pins):
                descriptor,report=i.prepare_mnist(a,z,root/'metadata')
                self.assertEqual(list((root/'metadata').iterdir()),[descriptor]);self.assertFalse(report['repacked'])
                self.assertEqual(i.read_mnist_payload(descriptor),[b'images fixture',b'labels fixture'])
                a.write_bytes(b'changed after preparation')
                with self.assertRaises(ValueError):i.read_mnist_payload(descriptor)

    def test_unverified_or_malformed_descriptor_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'descriptor.json';p.write_text(json.dumps({'schema':'e1-direct-mnist-v1','files':{},'verified':True}))
            with self.assertRaises(ValueError):i.read_mnist_payload(p)

    def test_cpu_evidence_version_and_full_verification_required(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);cpu=root/'cpu-session';gpu=root/'gpu-code'
            (cpu/'cpu/pilot').mkdir(parents=True);(cpu/'code').mkdir();(gpu/'experiments/e1').mkdir(parents=True)
            (cpu/'code/source_manifest.json').write_text(json.dumps({'files':{}}))
            (gpu/'source_manifest.json').write_text(json.dumps({'files':{}}))
            report={'status':'PASS','repacked_files':0,'E0':{'payload_sha256':'PASS','files':39007,'dataset_lock_sha256':i.E0_LOCK_SHA}}
            path=cpu/'cpu/receipt.json';path.write_text(json.dumps(report))
            with patch('experiments.e1.execution.verify_completed_session',return_value={'mode':'pilot','gpu_benchmark':'NOT RUN'}),patch.object(b,'__file__',str(gpu/'experiments/e1/t4_benchmark.py')),patch.object(i,'locked_registry',return_value={}),patch.object(i,'E0Reader',side_effect=AssertionError('GPU must not scan E0')):
                self.assertEqual(b.verify_cpu_evidence(cpu),cpu/'cpu/pilot')
                report['E0']['payload_sha256']='UNVERIFIED';path.write_text(json.dumps(report))
                with self.assertRaises(ValueError):b.verify_cpu_evidence(cpu)
                report['E0']['payload_sha256']='PASS';path.write_text(json.dumps(report))
                (gpu/'source_manifest.json').write_bytes(b'different version')
                with self.assertRaises(ValueError):b.verify_cpu_evidence(cpu)

    def test_registry_false_verified_flag_cannot_bypass_pin(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'registry.json';p.write_text(json.dumps({'verified':True,'train':[],'val':[],'test':[]}))
            with self.assertRaises(ValueError):i.locked_registry(p)
