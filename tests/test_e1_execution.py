"""Negative tests ledger, tài nguyên và GPU guards; không giả CUDA thực."""
import ast
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch,MagicMock

import torch

from experiments.e1 import execution as e
from experiments.e1.t4_benchmark import check_forward,check_gradients,run_benchmark
from experiments.e1.t4_notebook import make_notebook


class ExecutionTests(unittest.TestCase):
    def test_subprocess_exit_and_original_log_preserved(self):
        with tempfile.TemporaryDirectory() as directory,patch.object(e,'check_resources',return_value={}):
            root=Path(directory);runner=e.StageRunner(root,root,os.environ.copy())
            with self.assertRaises(RuntimeError):runner.run('failed',[sys.executable,'-c',"import sys; print('original failure'); sys.exit(7)"])
            state=json.loads((root/'session_state.json').read_text())
            self.assertEqual(state['stages'][0]['exit_code'],7);self.assertEqual(state['status'],'FAILED')
            self.assertIn('original failure',(root/'failed.log').read_text())
            with self.assertRaises(ValueError):runner.finalize({},['failed'])
            self.assertFalse((root/'receipt.json').exists())

    def test_startup_and_timeout_failures(self):
        for timeout in [False,True]:
            with self.subTest(timeout=timeout),tempfile.TemporaryDirectory() as directory,patch.object(e,'check_resources',return_value={}):
                root=Path(directory);runner=e.StageRunner(root,root,os.environ.copy())
                args=[sys.executable,'-c','import time; time.sleep(5)'] if timeout else [str(root/'missing-executable')]
                with self.assertRaises((TimeoutError,FileNotFoundError)):runner.run('negative',args,timeout=.02)
                self.assertEqual(json.loads((root/'session_state.json').read_text())['status'],'FAILED')

    def test_keyboard_interrupt_cleans_own_child_and_no_receipt(self):
        with tempfile.TemporaryDirectory() as directory,patch.object(e,'check_resources',return_value={}):
            root=Path(directory);runner=e.StageRunner(root,root,os.environ.copy());process=MagicMock()
            process.poll.return_value=None;process.returncode=-15
            with patch.object(e.subprocess,'Popen',return_value=process),patch.object(e.time,'sleep',side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):runner.run('interrupted',['fixture'])
            process.terminate.assert_called_once();self.assertFalse((root/'receipt.json').exists())
            self.assertEqual(json.loads((root/'session_state.json').read_text())['status'],'INTERRUPTED')

    def test_incomplete_session_not_resumed(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'session_state.json').write_text(json.dumps({'status':'RUNNING','stages':[]}))
            with self.assertRaises(ValueError):e.StageRunner(root,root,{})

    def test_complete_receipt_preserves_warning_and_detects_tampering(self):
        with tempfile.TemporaryDirectory() as directory,patch.object(e,'check_resources',return_value={}):
            root=Path(directory);runner=e.StageRunner(root,root,os.environ.copy())
            environment={'status':'PASS_WITH_ENVIRONMENT_WARNINGS','pip_exit_code':1,'pip_check':{'status':'WARNING_UNRELATED','exit_code':1},'functional_smoke':{'status':'PASS','fixture':True}}
            with self.assertRaises(ValueError):runner.note_environment(environment|{'pip_exit_code':0})
            with self.assertRaises(ValueError):runner.note_environment(environment|{'functional_smoke':{'status':'BLOCKED'}})
            runner.note_environment(environment)
            (root/'nested').mkdir();(root/'nested/receipt.json').write_text('nested evidence')
            runner.run('fixture',[sys.executable,'-c',"print('fixture evidence')"])
            with self.assertRaises(ValueError):runner.finalize({},['missing'])
            result=runner.finalize({'mode':'fixture'},['fixture'])
            self.assertEqual(result['pip_check']['exit_code'],1);e.verify_completed_session(root)
            self.assertIn('nested/receipt.json',json.loads((root/'session_hashes.json').read_text()))
            (root/'fixture.log').write_text('modified')
            with self.assertRaises(ValueError):e.verify_completed_session(root)

    def test_disk_and_ram_shortage_fail_before_spawn(self):
        with patch.object(e.shutil,'disk_usage',return_value=SimpleNamespace(free=1)),patch.object(e,'available_ram',return_value=None):
            with self.assertRaises(OSError):e.check_resources(Path.cwd())
        with patch.object(e.shutil,'disk_usage',return_value=SimpleNamespace(free=2*1024**3)),patch.object(e,'available_ram',return_value=1):
            with self.assertRaises(MemoryError):e.check_resources(Path.cwd())

    def test_nan_missing_zero_gradients_fail(self):
        with self.assertRaises(FloatingPointError):check_forward(torch.full((1,65),float('nan')),torch.tensor(1.),1)
        model=torch.nn.Linear(1,1)
        with self.assertRaises(FloatingPointError):check_gradients(model)
        for p in model.parameters():p.grad=torch.zeros_like(p)
        with self.assertRaises(FloatingPointError):check_gradients(model)
        for p in model.parameters():p.grad=torch.full_like(p,float('nan'))
        with self.assertRaises(FloatingPointError):check_gradients(model)

    def test_low_vram_mock_does_not_allocate_model(self):
        with patch('experiments.e1.t4_benchmark.cuda_preflight',return_value={}),patch('torch.cuda.device_count',return_value=1),patch('torch.cuda.mem_get_info',return_value=(1,10)),patch('experiments.e1.t4_benchmark.CapsNet') as model:
            with self.assertRaises(MemoryError):run_benchmark(Path('not-read'),{},[])
            model.assert_not_called()

    def test_gpu_receipt_incomplete_nan_or_false_checks_refused(self):
        template={'status':'PASS','environment':{'device':'Tesla T4','used_devices':[0],'gpu_count':1,'precision':'FP32',
                  'peak_cuda_allocated_bytes':1024,'peak_cuda_reserved_bytes':2048,'cuda_total_bytes':16000,'cuda_free_bytes':10000,
                  'memory':{'after_measurement':{'rss_mib':100,'peak_rss_mib':128}}},'steps':[]}
        for index in range(12):
            template['steps'].append(dict(step=index,warmup=index<2,batch_size=8,finite_gradients=True,optimizer_changed_parameter=True,
              loss=.1,data_load_seconds=.1,h2d_seconds=.1,forward_loss_seconds=.1,backward_seconds=.1,optimizer_seconds=.1,end_to_end_seconds=.5))
        e.validate_gpu_report(template)
        for kind in ['missing','nan','false']:
            report=copy.deepcopy(template)
            if kind=='missing':report['steps'].pop()
            if kind=='nan':report['steps'][2]['loss']=float('nan')
            if kind=='false':report['steps'][2]['finite_gradients']=False
            with self.assertRaises(ValueError):e.validate_gpu_report(report)

    def test_old_new_duplicate_inputs_and_missing_input_refused(self):
        code=''.join(make_notebook('a'*64,'b'*64)['cells'][2]['source'])
        function=next(n for n in ast.parse(code).body if isinstance(n,ast.FunctionDef) and n.name=='resolve_input')
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            env={'Path':lambda x:root if x=='/kaggle/input' else Path(x)}
            exec(compile(ast.Module(body=[function],type_ignores=[]),'resolver','exec'),env)
            with self.assertRaises(ValueError):env['resolve_input'](None,['e1-source.zip'],'source_manifest.json')
            for name in ['old','new']:
                folder=root/name;folder.mkdir();(folder/'source_manifest.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'exactly one'):env['resolve_input'](None,['e1-source.zip'],'source_manifest.json')
            env.update(MODE='benchmark',CPU_EVIDENCE=root/'old')
            self.assertEqual(env['resolve_input'](None,['e1-source.zip'],'source_manifest.json'),root/'new')
