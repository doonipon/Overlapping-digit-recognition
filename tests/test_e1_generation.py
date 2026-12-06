"""Journal/resume trên fixture nhỏ; không sinh 120k hoặc giả dữ liệu thực."""
import copy
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from experiments.e1 import pipeline as p
from experiments.e1 import full_generation as f


class GenerationJournalTests(unittest.TestCase):
    def setUp(self):
        self.cfg=json.loads(Path(f.__file__).with_name('config.json').read_text())
        self.sources={}
        for label in range(10):
            for i in range(2):
                raw=np.zeros((28,28),np.uint8);raw[5:20,8:13]=100+label*10+i
                sid=f'mnist-train-{label*2+i:06}'
                self.sources[sid]=p.Source(sid,'mnist',label,'train',raw)
        self.audit=patch.object(p,'audit_sources',return_value={'excluded_train_ids':[]})
        self.audit.start();self.addCleanup(self.audit.stop)
        self.patch=patch.object(p,'digit_patch',side_effect=lambda raw,*args:raw[4:22,4:22].astype(np.float32)/255)
        self.patch.start();self.addCleanup(self.patch.stop)

    def test_streaming_cursors_preserve_rng_and_records(self):
        rows,images,_=p.generate(self.sources,self.cfg,divisor=500,start=0,stop=6)
        received=[]
        p.generate(self.sources,self.cfg,divisor=500,start=0,stop=2,collect=False,on_sample=lambda pos,r,im,s:received.append((r,im)))
        p.generate(self.sources,self.cfg,divisor=500,start=2,stop=6,collect=False,on_sample=lambda pos,r,im,s:received.append((r,im)))
        self.assertEqual(rows,[r for r,_ in received])
        for expected,(_,actual) in zip(images,received):self.assertTrue(np.array_equal(expected,actual))

    def test_bad_cursor_and_stream_sink_fail(self):
        for kw in [{'start':True},{'stop':240001},{'start':2,'stop':1},{'collect':False}]:
            with self.assertRaises(ValueError):p.generate(self.sources,self.cfg,**kw)

    def test_interrupt_resume_is_exact_prefix_and_no_duplicates(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'run';identity={'fixture':'only'}
            f.run(self.sources,self.cfg,root,identity,divisor=500,stop_after=2)
            original={x.name:x.read_bytes() for x in (root/'images').iterdir()}
            f.run(self.sources,self.cfg,root,identity,divisor=500,resume=True,stop_after=2)
            with closing(sqlite3.connect(root/'journal.sqlite3')) as db:
                self.assertEqual(db.execute('SELECT count(*),count(DISTINCT sample_id) FROM samples').fetchone(),(4,4))
            for name,b in original.items():self.assertEqual((root/'images'/name).read_bytes(),b)
            self.assertFalse((root/'manifest.jsonl').exists())
            self.assertEqual(json.loads((root/'state.json').read_text())['status'],'INCOMPLETE')

    def test_mutated_input_identity_or_png_refuses_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'run'
            f.run(self.sources,self.cfg,root,{},divisor=500,stop_after=1)
            with self.assertRaises(ValueError):f.run(self.sources,self.cfg,root,{'different':True},divisor=500,resume=True,stop_after=1)
            image=next((root/'images').iterdir());image.write_bytes(image.read_bytes()+b'changed')
            with self.assertRaises(ValueError):f.run(self.sources,self.cfg,root,{},divisor=500,resume=True,stop_after=1)

    def test_committed_image_missing_and_journal_gap_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'run';f.run(self.sources,self.cfg,root,{},divisor=500,stop_after=2)
            image=next((root/'images').iterdir());raw=image.read_bytes();image.unlink()
            with self.assertRaises(FileNotFoundError):f.run(self.sources,self.cfg,root,{},divisor=500,resume=True,stop_after=1)
            image.write_bytes(raw)
            with closing(sqlite3.connect(root/'journal.sqlite3')) as db:db.execute('DELETE FROM samples WHERE position=0');db.commit()
            with self.assertRaises(ValueError):f.run(self.sources,self.cfg,root,{},divisor=500,resume=True,stop_after=1)

    def test_orphan_same_bytes_adopted_but_changed_bytes_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'run';f.run(self.sources,self.cfg,root,{},divisor=500,stop_after=2)
            orphan=root/'images/e1-train-00-000001.png';original=orphan.read_bytes()
            with closing(sqlite3.connect(root/'journal.sqlite3')) as db:db.execute('DELETE FROM samples WHERE position=1');db.commit()
            f.run(self.sources,self.cfg,root,{},divisor=500,resume=True,stop_after=1)
            self.assertEqual(orphan.read_bytes(),original)
            with closing(sqlite3.connect(root/'journal.sqlite3')) as db:db.execute('DELETE FROM samples WHERE position=1');db.commit()
            orphan.write_bytes(original+b'changed')
            with self.assertRaises(ValueError):f.run(self.sources,self.cfg,root,{},divisor=500,resume=True,stop_after=1)
            self.assertEqual(orphan.read_bytes(),original+b'changed')

    def test_second_writer_and_unknown_files_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'run';f.run(self.sources,self.cfg,root,{},divisor=500,stop_after=1)
            with f.writer_lock(root):
                with self.assertRaises(OSError):
                    with f.writer_lock(root):pass
            (root/'unexpected.txt').write_text('not ours')
            with self.assertRaises(ValueError):f.run(self.sources,self.cfg,root,{},divisor=500,resume=True,stop_after=1)

    def test_bounded_rejection_does_not_publish_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'run'
            def failure(sources,cfg,**kw):kw['on_sample'](0,None,None,{'accepted':False})
            with patch.object(p,'generate',side_effect=failure),self.assertRaises(ValueError):f.run(self.sources,self.cfg,root,{},divisor=500)
            self.assertFalse((root/'manifest.jsonl').exists())
            self.assertEqual(json.loads((root/'state.json').read_text())['status'],'INTERRUPTED')

    def test_interrupt_after_png_before_commit_recovers_exact_orphan(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'run';original=f.atomic
            def interrupted(path,payload):
                original(path,payload)
                if Path(path).parent.name=='images':raise KeyboardInterrupt('simulated crash window')
            with patch.object(f,'atomic',side_effect=interrupted),self.assertRaises(KeyboardInterrupt):
                f.run(self.sources,self.cfg,root,{},divisor=500,stop_after=1)
            image=next((root/'images').iterdir());raw=image.read_bytes()
            f.run(self.sources,self.cfg,root,{},divisor=500,resume=True,stop_after=1)
            self.assertEqual(image.read_bytes(),raw)

    def test_low_disk_fails_before_generating(self):
        with tempfile.TemporaryDirectory() as temp,patch.object(f.shutil,'disk_usage',return_value=type('Disk',(),{'free':0})()):
            root=Path(temp)/'run'
            with self.assertRaises(OSError):f.run(self.sources,self.cfg,root,{},divisor=500)
            self.assertFalse((root/'journal.sqlite3').exists())

    def test_full_quota_arithmetic_without_generating_images(self):
        from collections import Counter
        keys=list(f.plan(self.cfg,1))
        self.assertEqual(len(keys),120000)
        counts=Counter(cid for cid,index in keys)
        self.assertTrue(all(counts[i]==(1000 if i<10 else 2000) for i in range(65)))
        bins=Counter(self.cfg['overlap_bins'][index%4] for cid,index in keys if cid>=10)
        self.assertEqual(bins,dict.fromkeys(self.cfg['overlap_bins'],27500))

    def test_source_leakage_and_wrong_blend_rejected(self):
        rows,images,_=p.generate(self.sources,self.cfg,divisor=500,start=0,stop=1)
        row=rows[0];raw=p.png_bytes(images[0]);keys=list(f.plan(self.cfg,500))
        with self.assertRaises(ValueError):f.validate_row(row,0,keys,self.sources,set(),self.cfg,raw)
        wrong=row|{'blend_mode':'max'}
        with self.assertRaises(ValueError):f.validate_row(wrong,0,keys,self.sources,set(self.sources),self.cfg,raw)
