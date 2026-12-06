"""Conflict logs dưới đây là fixture, không phải tám dòng log Kaggle thật."""
from importlib import metadata
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.e1 import environment as e

OWNERS=['bigframes','bigframes','google-colab','google-colab','dopamine-rl','moviepy','ydf','gradio']
FIXTURE='\n'.join(f'{name} 1.0 has requirement numpy<2, but you have numpy 2.1.' for name in OWNERS)+'\n'


class EnvironmentGateTests(unittest.TestCase):
    def test_eight_external_conflicts_remain_warning_exit_one(self):
        result=e.classify_pip(1,FIXTURE,'',{'torch','numpy','pillow'})
        self.assertEqual(result['status'],'WARNING_UNRELATED');self.assertEqual(result['exit_code'],1)
        self.assertEqual(len(result['conflicts']),8)

    def test_direct_transitive_unknown_or_essential_allowlisted_conflict_blocks(self):
        for name in ['torch','filelock','unknown-package','gradio']:
            with self.subTest(name=name):
                result=e.classify_pip(1,f'{name} 1.0 requires xyz, which is not installed.','',{'torch','filelock','gradio'})
                self.assertEqual(result['status'],'BLOCKED')

    def test_unrecognized_output_stderr_or_pip_error_fail_closed(self):
        for code,stdout,stderr in [(1,'unknown text',''),(1,FIXTURE,'warning'),(2,FIXTURE,''),(0,'',''),(1,'','')]:
            self.assertEqual(e.classify_pip(code,stdout,stderr,set())['status'],'BLOCKED')
        self.assertEqual(e.classify_pip(0,'No broken requirements found.\n','',set())['status'],'PASS')

    def test_metadata_missing_and_incompatible_dependency(self):
        with patch.object(e.metadata,'distribution',side_effect=metadata.PackageNotFoundError('torch')):
            with self.assertRaises(metadata.PackageNotFoundError):e.dependency_closure()
        with patch.object(e,'CORE',('torch',)),patch.object(e.metadata,'distribution',return_value=SimpleNamespace(version='2.0',requires=['numpy>=2'])),patch.object(e.metadata,'version',return_value='1.0'):
            with self.assertRaisesRegex(RuntimeError,'mismatch'):e.dependency_closure(False)

    def test_warning_requires_smoke_and_preserves_raw_log_exit(self):
        for fail in [False,True]:
            with self.subTest(fail=fail),tempfile.TemporaryDirectory() as directory:
                out=Path(directory)/'gate';process=subprocess.CompletedProcess([],1,FIXTURE,'')
                with patch.object(e.subprocess,'run',return_value=process),patch.object(e,'dependency_closure',return_value=({'torch'},{'torch':'fixture'})),patch.object(e,'functional_smoke',side_effect=RuntimeError('broken ABI') if fail else None,return_value={'status':'PASS','fixture':True}):
                    if fail:
                        with self.assertRaisesRegex(RuntimeError,'ABI'):e.gate(out)
                    else:e.gate(out)
                report=json.loads((out/'report.json').read_text())
                self.assertEqual(report['pip_exit_code'],1);self.assertEqual((out/'pip-check.stdout.txt').read_text(),FIXTURE)
                self.assertEqual(report['status'],'BLOCKED' if fail else 'PASS_WITH_ENVIRONMENT_WARNINGS')
                self.assertNotEqual(report['pip_check']['status'],'PASS')

    def test_missing_essential_keeps_pip_log_and_never_runs_smoke(self):
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory)/'gate'
            with patch.object(e.subprocess,'run',return_value=subprocess.CompletedProcess([],1,FIXTURE,'')),patch.object(e,'dependency_closure',side_effect=metadata.PackageNotFoundError('numpy')),patch.object(e,'functional_smoke') as smoke:
                with self.assertRaises(metadata.PackageNotFoundError):e.gate(out)
                smoke.assert_not_called()
            self.assertEqual(json.loads((out/'report.json').read_text())['status'],'BLOCKED')
            self.assertEqual((out/'pip-check.stdout.txt').read_text(),FIXTURE)

    def test_actual_cpu_functional_fixture_not_notebook_or_gpu(self):
        report=e.functional_smoke(require_notebook=False,mode='pilot')
        self.assertEqual(report['status'],'PASS');self.assertEqual(report['notebook_display'],'NOT CHECKED')
        self.assertIn('NOT RUN',report['CUDA'])
