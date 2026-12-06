"""Exercise the actual mapping cell using disposable clones and safe failures."""
import base64
import contextlib
import io
import importlib
import traceback
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
NOTEBOOK=json.loads((ROOT/'notebooks/explore_data.ipynb').read_text(encoding='utf-8'))
MAPPING_CELLS=[
    ''.join(cell.get('source', []))
    for cell in NOTEBOOK['cells']
    if cell.get('cell_type') == 'code'
    and 'MAPPING_COMMIT =' in ''.join(cell.get('source', []))
    and 'REPO_DIR = Path(' in ''.join(cell.get('source', []))
]
if len(MAPPING_CELLS) != 1:
    raise RuntimeError(f"Expected exactly one mapping checkout cell, found {len(MAPPING_CELLS)}")
CELL=MAPPING_CELLS[0]
COMMIT_MATCH=__import__('re').search(r"""MAPPING_COMMIT\s*=\s*["']([0-9a-f]{40})["']""", CELL)
if COMMIT_MATCH is None:
    raise RuntimeError("Mapping checkout cell does not pin a full Git commit.")
COMMIT=COMMIT_MATCH.group(1)

class MappingCheckoutTests(unittest.TestCase):
    def run_cell(self,destination,run):
        # Use file transport to avoid hardlinking shared Git objects into Windows fixtures.
        code=CELL.replace('https://github.com/doonipon/Overlapping-digit-recognition.git',ROOT.as_uri()).replace('/content/overlapping-digit-recognition',destination.as_posix())
        colab=types.ModuleType('google.colab');colab.userdata=types.SimpleNamespace(get=lambda key:'TEST_TOKEN_NOT_A_SECRET')
        modules={k:v for k,v in sys.modules.items() if k=='overlap_digits' or k.startswith('overlap_digits.')}
        paths=sys.path[:]
        try:
            with patch.dict(sys.modules,{'google.colab':colab}),patch('subprocess.run',side_effect=run):
                ns={}
                try:
                    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                        exec(compile(code,'cell_6','exec'),ns)
                finally:
                    self.observed_path=sys.path[:]
                    self.observed_modules={k:v for k,v in sys.modules.items() if k=='overlap_digits' or k.startswith('overlap_digits.')}
                    self.observed_bytecode=sys.dont_write_bytecode
                return ns
        finally:
            sys.path[:]=paths
            for k in list(sys.modules):
                if k=='overlap_digits' or k.startswith('overlap_digits.'):del sys.modules[k]
            sys.modules.update(modules)
    def test_fresh_clone_fetch_cache_and_repeat(self):
        original=subprocess.run; calls=[];missing=[True]
        def run(args,**kw):
            calls.append(args)
            if 'cat-file' in args and missing[0]:
                missing[0]=False
                raise subprocess.CalledProcessError(1,args)
            return original(args,**kw)
        stale=types.ModuleType('overlap_digits.labels');stale.encode_labels=lambda x:-1
        with tempfile.TemporaryDirectory() as tmp,patch.dict(sys.modules,{'overlap_digits.labels':stale}):
            dest=Path(tmp)/'clone';ns=self.run_cell(dest,run)
            self.assertEqual(ns['encode_labels']([8,3]),42)
            self.assertEqual(Path(ns['mapping_module'].__file__).resolve(),dest/'src/overlap_digits/labels.py')
            self.assertTrue(any('fetch' in c and COMMIT in c for c in calls))
            self.assertEqual(subprocess.check_output(['git','-C',str(dest),'rev-parse','HEAD'],text=True).strip(),COMMIT)
            self.run_cell(dest,original)
            original(['git','-C',str(dest),'config','status.showUntrackedFiles','no'],check=True)
            target=dest/'dirty.txt';target.write_text('preserve me')
            with self.assertRaisesRegex(RuntimeError,'Dirty'):
                self.run_cell(dest,original)
            self.assertEqual(target.read_text(),'preserve me')
    def failure_case(self, operation, reason):
        original=subprocess.run; reached=[]; out=io.StringIO(); err=io.StringIO()
        token='TEST_TOKEN_NOT_A_SECRET'
        encoded=base64.b64encode(('x-access-token:'+token).encode()).decode()
        def run(args,**kw):
            if operation=='fetch' and 'cat-file' in args:
                raise subprocess.CalledProcessError(1,args)
            if operation in args:
                reached.append(args)
                raise subprocess.CalledProcessError(128,args,output=token,stderr=reason+' '+encoded)
            return original(args,**kw)
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(out),contextlib.redirect_stderr(err):
            with self.assertRaises(RuntimeError) as caught:self.run_cell(Path(tmp)/'clone',run)
        self.assertEqual(len(reached),1)
        self.assertIn(operation,reached[0])
        if operation=='fetch':self.assertEqual(reached[0][-1],COMMIT)
        rendered=''.join(traceback.format_exception(caught.exception))
        for content in (str(caught.exception),out.getvalue(),err.getvalue(),rendered):
            self.assertNotIn(token,content);self.assertNotIn(encoded,content)
        self.assertTrue(caught.exception.__suppress_context__)

    def test_authentication_failures(self):
        for operation in ('clone','fetch'):
            with self.subTest(operation=operation):self.failure_case(operation,'Authentication failed')

    def test_network_failures(self):
        for operation in ('clone','fetch'):
            with self.subTest(operation=operation):self.failure_case(operation,'Could not resolve host')

    def test_git_config_preserved(self):
        original=subprocess.run;seen=[]
        inherited={'GIT_CONFIG_COUNT':'1','GIT_CONFIG_KEY_0':'core.autocrlf','GIT_CONFIG_VALUE_0':'false'}
        def run(args,**kw):
            if 'cat-file' in args:raise subprocess.CalledProcessError(1,args)
            if 'clone' in args or 'fetch' in args:
                env=kw['env'];seen.append(args)
                for key,value in inherited.items():
                    if key!='GIT_CONFIG_COUNT':self.assertEqual(env[key],value)
                self.assertEqual(env['GIT_CONFIG_COUNT'],'2')
                self.assertEqual(env['GIT_CONFIG_KEY_1'],'http.https://github.com/.extraHeader')
                self.assertTrue(env['GIT_CONFIG_VALUE_1'].startswith('AUTHORIZATION: basic '))
            return original(args,**kw)
        with tempfile.TemporaryDirectory() as tmp,patch.dict(os.environ,inherited):
            self.run_cell(Path(tmp)/'clone',run)
            for key,value in inherited.items():self.assertEqual(os.environ[key],value)
        self.assertTrue(any('clone' in c for c in seen));self.assertTrue(any('fetch' in c for c in seen))

    def test_dirty_tracked_and_staged(self):
        original=subprocess.run
        for staged in (False,True):
            with self.subTest(staged=staged),tempfile.TemporaryDirectory() as tmp:
                dest=Path(tmp)/'clone';self.run_cell(dest,original)
                target=dest/'src/overlap_digits/labels.py';target.write_bytes(target.read_bytes()+b'\n# preserve local change\n')
                if staged:original(['git','-C',str(dest),'add',str(target)],check=True,capture_output=True)
                before=target.read_bytes()
                status=subprocess.check_output(['git','-C',str(dest),'status','--porcelain'])
                with self.assertRaisesRegex(RuntimeError,'Dirty'):self.run_cell(dest,original)
                self.assertEqual(target.read_bytes(),before)
                self.assertEqual(subprocess.check_output(['git','-C',str(dest),'status','--porcelain']),status)

    def import_failure_case(self, wrong_path):
        original=subprocess.run;before_path=sys.path[:];before_flag=sys.dont_write_bytecode
        stale=types.ModuleType('overlap_digits.labels');real_import=importlib.import_module
        def broken(name,*args,**kwargs):
            if name=='overlap_digits.labels':
                sys.modules[name]=types.ModuleType(name)
                if not wrong_path:raise ImportError('controlled import failure')
                result=types.ModuleType(name);result.__file__=str(ROOT/'wrong/labels.py');return result
            return real_import(name,*args,**kwargs)
        with tempfile.TemporaryDirectory() as tmp,patch.dict(sys.modules,{'overlap_digits.labels':stale}),patch('importlib.import_module',side_effect=broken):
            with self.assertRaisesRegex(RuntimeError if wrong_path else ImportError,'Unexpected|controlled'):
                self.run_cell(Path(tmp)/'clone',original)
            self.assertEqual(self.observed_path,before_path)
            self.assertIs(self.observed_modules['overlap_digits.labels'],stale)
            self.assertEqual(self.observed_bytecode,before_flag)

    def test_wrong_module_path_rejected(self):self.import_failure_case(True)
    def test_import_failure_restores_state(self):self.import_failure_case(False)

if __name__=='__main__':unittest.main()
