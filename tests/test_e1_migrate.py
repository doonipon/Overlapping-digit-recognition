"""Migration/resume trên fixture2ảnh; không thao tác run10.040 ảnh thật."""
from contextlib import closing
import copy
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from experiments.e1 import pipeline as p,full_generation as f
from experiments.e1 import migrate as m

ROOT=Path(__file__).resolve().parents[1]


class MigrationApplyTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.source=self.root/'old';self.target=self.root/'new';self.evidence=self.root/'new-evidence'
        self.cfg=json.loads((ROOT/'experiments/e1/config.json').read_text());self.sources={}
        for label in range(10):
            for j in range(2):
                raw=np.zeros((28,28),np.uint8);raw[5:20,8:13]=100+label*10+j
                sid=f'mnist-train-{label*2+j:06}';self.sources[sid]=p.Source(sid,'mnist',label,'train',raw)
        audit=patch.object(p,'audit_sources',return_value={'excluded_train_ids':[]});audit.start();self.addCleanup(audit.stop)
        glyph=patch.object(p,'digit_patch',side_effect=lambda raw,*args:raw[4:22,4:22].astype(np.float32)/255);glyph.start();self.addCleanup(glyph.stop)
        files=list((ROOT/'experiments/e1').glob('*.py'))+list((ROOT/'src/overlap_digits').rglob('*.py'))
        self.identity={'config_sha256':p.digest(p.canonical_json(self.cfg)),'fixture_runtime':'fixed',
                       'source_sha256':{file.relative_to(ROOT).as_posix():p.file_hash(file) for file in files}}
        old=copy.deepcopy(self.identity);old['source_sha256']['experiments/e1/pipeline.py']='0'*64
        f.run(self.sources,self.cfg,self.source,old,divisor=500,stop_after=2)
        self.original=self.snapshot(self.source)
        self.index=self.root/'trusted-parent-checksums.json'
        self.index.write_text(json.dumps({n:p.digest(data) for n,data in self.original.items() if n!='.run.lock'}))
        self.pin=p.file_hash(self.index)

    def snapshot(self,root):return {x.relative_to(root).as_posix():x.read_bytes() for x in root.rglob('*') if x.is_file()}
    def apply(self,**kwargs):
        args=dict(source=self.source,destination=self.target,evidence=self.evidence,hash_index=self.index,index_pin=self.pin,sources=self.sources,cfg=self.cfg,target_identity=self.identity)
        args.update(kwargs);return m.migrate(**args)
    def assert_rolled_back(self):
        self.assertFalse(self.target.exists());self.assertEqual(list(self.root.glob('.new.migration-*')),[])
        self.assertEqual(self.snapshot(self.source),self.original)
        self.assertEqual(json.loads((self.evidence/'migration-receipt.json').read_text())['status'],'ABORTED')

    def test_success_lineage_byte_copy_and_fixture_resume(self):
        mtimes={x.relative_to(self.source).as_posix():x.stat().st_mtime_ns for x in self.source.rglob('*') if x.is_file()}
        result=self.apply();self.assertEqual(result['status'],'PUBLISHED');self.assertFalse(result['resume_performed'])
        copied=json.loads((self.evidence/'copied-checksums.json').read_text())
        for name,sha in copied.items():
            self.assertEqual((self.target/name).read_bytes(),self.original[name]);self.assertEqual(p.file_hash(self.target/name),sha)
        self.assertNotEqual((self.target/'run_identity.json').read_bytes(),self.original['run_identity.json'])
        self.assertEqual(self.snapshot(self.source),self.original)
        self.assertEqual(result['old_identity_sha256'],p.digest(self.original['run_identity.json']))
        self.assertEqual(result['new_identity_sha256'],p.file_hash(self.target/'run_identity.json'))
        self.assertEqual((self.evidence/'parent-run-identity.json').read_bytes(),self.original['run_identity.json'])
        self.assertEqual(p.file_hash(self.evidence/'parent-checksums.json'),self.pin)
        for name,wanted in json.loads((self.evidence/'migration-evidence-hashes.json').read_text()).items():
            self.assertEqual(p.file_hash(self.evidence/name),wanted)
        self.assertEqual(mtimes,{x.relative_to(self.source).as_posix():x.stat().st_mtime_ns for x in self.source.rglob('*') if x.is_file()})
        with self.assertRaisesRegex(ValueError,'Resume source/config/input/environment changed'):
            f.run(self.sources,self.cfg,self.source,self.identity,divisor=500,resume=True,stop_after=1)
        # Chỉ resume fixture2→3, không dùng dữ liệu hoặc run E1 thật.
        f.run(self.sources,self.cfg,self.target,self.identity,divisor=500,resume=True,stop_after=1)
        with closing(sqlite3.connect(self.target/'journal.sqlite3')) as db:
            self.assertEqual(db.execute('SELECT count(*),count(DISTINCT sample_id) FROM samples').fetchone(),(3,3))
        for name in copied:
            if name.startswith('images/'):self.assertEqual((self.target/name).read_bytes(),self.original[name])
        self.assertEqual(self.snapshot(self.source),self.original)

    def test_copy_error_rolls_back_owned_staging(self):
        real=m.copy_exact;calls=0
        def failure(src,dst):
            nonlocal calls
            real(src,dst);calls+=1
            if calls==2:raise OSError('simulated disk/copy failure')
        with patch.object(m,'copy_exact',side_effect=failure),self.assertRaises(OSError):self.apply()
        self.assert_rolled_back();self.assertTrue((self.evidence/'migration-receipt.json').exists())

    def test_keyboard_interrupt_rolls_back_staging(self):
        with patch.object(m,'copy_exact',side_effect=KeyboardInterrupt('simulated interrupt')),self.assertRaises(KeyboardInterrupt):self.apply()
        self.assert_rolled_back()

    def test_wrong_pin_and_wrong_identity_fail_before_copy(self):
        for name,kwargs in [('pin',{'index_pin':'0'*64}),('identity',{'target_identity':self.identity|{'fixture_runtime':'different'}})]:
            evidence=self.root/('evidence-'+name)
            with patch.object(m,'copy_exact',side_effect=AssertionError('must not copy')),self.assertRaises(ValueError):self.apply(evidence=evidence,**kwargs)
            self.assertFalse(self.target.exists());self.assertEqual(self.snapshot(self.source),self.original)

    def test_tampered_source_checksum_refused(self):
        image=next((self.source/'images').iterdir());image.write_bytes(image.read_bytes()+b'changed')
        with patch.object(m,'copy_exact',side_effect=AssertionError('must not copy')),self.assertRaises(ValueError):self.apply()
        self.assertFalse(self.target.exists());self.assertEqual(list(self.root.glob('.new.migration-*')),[])

    def test_tampered_copy_refused_and_rolled_back(self):
        real=m.copy_exact
        def corrupt(src,dst):real(src,dst);dst.write_bytes(dst.read_bytes()+b'changed')
        with patch.object(m,'copy_exact',side_effect=corrupt),self.assertRaises(ValueError):self.apply()
        self.assert_rolled_back()

    def test_target_publish_race_never_overwrites_existing_empty_directory(self):
        real=m.publish_no_replace
        def racing(stage,target):target.mkdir();real(stage,target)
        with patch.object(m,'publish_no_replace',side_effect=racing),self.assertRaises(OSError):self.apply()
        self.assertTrue(self.target.is_dir());self.assertEqual(list(self.target.iterdir()),[])
        self.assertEqual(list(self.root.glob('.new.migration-*')),[]);self.assertEqual(self.snapshot(self.source),self.original)

    def test_existing_or_nested_paths_refused(self):
        for destination,evidence in [(self.source/'nested',self.evidence),(self.target,self.source/'evidence'),(self.source,self.evidence)]:
            with self.assertRaises(ValueError):self.apply(destination=destination,evidence=evidence)
        self.target.mkdir()
        with self.assertRaises(FileExistsError):self.apply()
        self.assertEqual(self.snapshot(self.source),self.original)

    def test_source_writer_lock_blocks_migration(self):
        with f.writer_lock(self.source),self.assertRaises(OSError):self.apply()
        self.assertFalse(self.target.exists());self.assertEqual(self.snapshot(self.source),self.original)

    def test_external_source_change_before_publish_is_detected(self):
        real=m.copy_exact;changed=False
        def mutate(src,dst):
            nonlocal changed
            real(src,dst)
            if not changed:(self.source/'config.json').write_bytes(b'changed by simulated outside writer');changed=True
        with patch.object(m,'copy_exact',side_effect=mutate),self.assertRaises(ValueError):self.apply()
        self.assertFalse(self.target.exists());self.assertEqual(list(self.root.glob('.new.migration-*')),[])
        self.assertEqual((self.source/'config.json').read_bytes(),b'changed by simulated outside writer')

    def test_post_publish_check_failure_keeps_target_and_reports_needs_review(self):
        real=m.verify_payload
        def failure(root,index):
            if root==self.target:raise OSError('simulated read error after publish')
            return real(root,index)
        with patch.object(m,'verify_payload',side_effect=failure),self.assertRaises(OSError):self.apply()
        self.assertTrue(self.target.exists());self.assertEqual(self.snapshot(self.source),self.original)
        self.assertEqual(json.loads((self.evidence/'migration-receipt.json').read_text())['status'],'PUBLISHED_NEEDS_REVIEW')

    def test_low_disk_refuses_before_staging(self):
        with patch.object(m.shutil,'disk_usage',return_value=type('Disk',(),{'free':0})()),self.assertRaises(OSError):self.apply()
        self.assert_rolled_back()

    def test_cleanup_failure_quarantines_staging_never_removes_target_or_parent(self):
        real=m.copy_exact
        def failure(src,dst):real(src,dst);raise OSError('copy interrupted')
        with patch.object(m,'copy_exact',side_effect=failure),patch.object(m,'cleanup_owned_staging',side_effect=OSError('locked staging')),self.assertRaises(OSError):self.apply()
        self.assertFalse(self.target.exists());self.assertEqual(self.snapshot(self.source),self.original)
        self.assertEqual(len(list(self.root.glob('.new.migration-*'))),1)
        self.assertTrue(json.loads((self.evidence/'migration-receipt.json').read_text())['rollback'].startswith('quarantined'))

    def test_cleanup_refuses_unowned_directory(self):
        unrelated=self.root/'user-data';unrelated.mkdir();(unrelated/'important').write_bytes(b'keep')
        with self.assertRaises(ValueError):m.cleanup_owned_staging(unrelated,self.root,'.owned-staging')
        self.assertEqual((unrelated/'important').read_bytes(),b'keep')

    def test_staged_identity_tamper_is_rejected_before_publish(self):
        real=m.atomic
        def tamper(path,payload):
            real(path,payload)
            if path.name=='run_identity.json' and path.parent.name.startswith('.new.migration-'):
                path.write_bytes(p.canonical_json({'schema':'wrong'}))
        with patch.object(m,'atomic',side_effect=tamper),self.assertRaises(ValueError):self.apply()
        self.assert_rolled_back()


class MigrationCLITests(unittest.TestCase):
    def test_help_with_windows_legacy_pipe_encoding(self):
        env=os.environ.copy();env['PYTHONIOENCODING']='cp1252';env['PYTHONPATH']=str(ROOT/'src')+os.pathsep+str(ROOT)
        result=subprocess.run([sys.executable,'-B','-m','experiments.e1.migrate','--help'],cwd=ROOT,env=env,capture_output=True)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn(b'--apply',result.stdout)
        self.assertNotIn(b'UnicodeEncodeError',result.stderr)
