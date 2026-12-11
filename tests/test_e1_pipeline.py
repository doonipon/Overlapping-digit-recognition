"""E1 unit fixtures; không coi hình nét giả/CPU optimizer unit là Kaggle training."""
import copy
import io
import json
from pathlib import Path
import random
import tempfile
import unittest
import zipfile
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from experiments.e1 import pipeline as p
from experiments.e1.train import (capture_state,restore_state,metric_report,cuda_preflight,
                                 within_budget,loader,PngData,report_progress,record_budget_stop,
                                 benchmark_estimates,default_loader_workers,seed_epoch_sampler)
from overlap_digits.training.checkpoint import create_checkpoint,save_epoch_checkpoints,load_checkpoint
from overlap_digits.inference import P04_PREPROCESSING

CONFIG=Path(__file__).resolve().parents[1]/'experiments/e1/config.json'


def glyph(shift=0):
    image=np.zeros((28,28),np.uint8);image[5:23,9+shift:12+shift]=255;image[5:8,9+shift:17+shift]=255
    return image


def source(index,split='train',label=1,writer=None,image=None,dataset='mnist'):
    return p.Source(f'{dataset}-train-{index:06d}',dataset,label,split,glyph(index%2) if image is None else image,writer)


class E1Tests(unittest.TestCase):
    def setUp(self):self.cfg=json.loads(CONFIG.read_text())

    def test_target_120000_and_mapping(self):
        self.assertEqual(10*self.cfg['single_per_class']+55*self.cfg['pair_per_class'],120000)
        p.validate_config(self.cfg)
        from overlap_digits.labels import encode_labels
        self.assertNotEqual(encode_labels([3]),encode_labels([3,3]))
        self.assertEqual(encode_labels([3,8]),encode_labels([8,3]))

    def test_config_bad_types_and_distortion(self):
        for key,value in [('max_attempts',True),('scale',[.7,1.4]),('noise_std',.5),('single_per_class',999)]:
            with self.subTest(key=key),self.assertRaises(ValueError):p.validate_config(self.cfg|{key:value})

    def test_source_validation(self):
        for s in [source(60000),source(0,label=True),source(0,image=np.zeros((28,28),np.uint8)),source(0,image=np.zeros((36,36),np.uint8)),source(0,split='test')]:
            with self.assertRaises(ValueError):p.validate_source(s)

    def test_cross_split_pixel_and_writer_quarantine(self):
        values=[source(0),source(1,'val',image=glyph()),source(2,writer='nist:w'),source(3,'val',writer='nist:w',image=np.rot90(glyph()).copy())]
        audit=p.audit_sources(values)
        self.assertEqual(set(audit['excluded_train_ids']),{values[0].id,values[2].id})
        self.assertEqual(audit['source_counts'],{'train':2,'val':2})
        self.assertFalse(audit['writer_disjoint_verified'])

    def test_conflicting_labels_on_duplicate_pixels_fail(self):
        with self.assertRaises(ValueError):p.audit_sources([source(0),source(1,label=7,image=glyph())])

    def test_orientation_and_emnist_provenance_gate(self):
        raw=np.zeros((28,28),np.uint8);raw[3,9]=255;raw[5,7]=100
        self.assertTrue(np.array_equal(p.orient_emnist(raw,approved=True),raw.T))
        self.assertFalse(np.array_equal(raw,raw.T))
        with self.assertRaises(ValueError):p.orient_emnist(raw,approved=False)
        with self.assertRaises(ValueError):p.emnist_gate({})

    def test_augmentation_deterministic_no_input_mutation(self):
        raw=glyph();before=raw.copy();accepted=0
        for seed in range(6):
            try:a=p.digit_patch(raw,seed,True,self.cfg)
            except ValueError as error:
                with self.assertRaisesRegex(ValueError,str(error)):p.digit_patch(raw,seed,True,self.cfg)
                continue
            b=p.digit_patch(raw,seed,True,self.cfg);accepted+=1
            self.assertTrue(np.array_equal(a,b));self.assertTrue(np.isfinite(a).all())
            self.assertGreater((a>.1).sum(),0);self.assertLessEqual(max(a.shape),34)
            self.assertGreaterEqual(float(a.min()),0);self.assertLessEqual(float(a.max()),1)
        self.assertTrue(np.array_equal(raw,before))
        self.assertGreater(accepted,0)

    def test_clean_patch_preserves_foreground(self):
        a=p.digit_patch(glyph(),42,False,self.cfg)
        self.assertEqual((a>.1).sum(),(glyph()>25).sum())
        self.assertTrue(np.array_equal(a,p.digit_patch(glyph(),100,False,self.cfg)))

    def test_replay_hash_and_png_pixels(self):
        s=source(0);lookup={s.id:s};seed=55
        image,ratio,pixels=p.render([s.id],[seed],[[5,5]],True,99,lookup,self.cfg)
        row={'source_ids':[s.id],'augmentation_seeds':[seed],'offsets':[[5,5]],'augmented':True,
             'split':'train','labels':[1],'class_id':1,'digit_count':1,
             'photometric_seed':99,'overlap_ratio':ratio,'overlap_pixels':pixels,'png_sha256':p.digest(p.png_bytes(image))}
        self.assertTrue(np.array_equal(p.reconstruct(row,lookup,self.cfg),image))
        with Image.open(io.BytesIO(p.png_bytes(image))) as read:self.assertTrue(np.array_equal(np.asarray(read),image))
        with self.assertRaises(ValueError):p.reconstruct(row|{'class_id':3},lookup,self.cfg)
        with self.assertRaises(ValueError):p.reconstruct(row|{'split':'val'},lookup,self.cfg)
        row['png_sha256']='0'*64
        with self.assertRaises(ValueError):p.reconstruct(row,lookup,self.cfg)

    def test_overlap_boundaries_reuse_p02(self):
        from overlap_digits.data.image_ops import get_overlap_bin,calculate_overlap
        for value,expected in [(0,'none'),(.15,'low'),(.35,'medium'),(.351,'high')]:self.assertEqual(get_overlap_bin(value),expected)
        a=np.zeros((36,36),bool);a[2:6,2:6]=True;b=np.zeros_like(a);b[4:8,2:6]=True
        self.assertEqual(calculate_overlap(a,b),(.5,8))

    def test_bounded_rejection_never_relabels_bin(self):
        sources={}
        for d in range(10):
            im=glyph();im[10,d+3]=127
            for k in range(2):sources[f'mnist-train-{d*2+k:06d}']=source(d*2+k,label=d,image=np.roll(im,k,axis=1))
        cfg=self.cfg|{'max_attempts':1}
        with patch.object(p,'digit_patch',side_effect=ValueError('cannot fit')):
            rows,images,report=p.generate(sources,cfg,divisor=500)
        self.assertEqual(rows,[]);self.assertEqual(images,[])
        self.assertEqual(report['status'],'INCOMPLETE');self.assertEqual(report['attempts_total'],240)
        self.assertEqual(len(report['failures']),240)
        self.assertEqual(len(report['sampling_stats']),240)
        self.assertTrue(all(not s['accepted'] and s['attempts']==1 for s in report['sampling_stats']))

    def test_metrics_hand_calculated_and_groups(self):
        rows=[{'overlap_bin':None},{'overlap_bin':'high'},{'overlap_bin':'none'}]
        r=metric_report([3,37,42],[3,3,42],rows)
        self.assertEqual(r['overall']['N'],3);self.assertAlmostEqual(r['overall']['all_label_accuracy'],2/3)
        self.assertAlmostEqual(r['overall']['digit_count_accuracy'],2/3)
        self.assertEqual(sum(sum(x) for x in r['confusion_65']),3)
        self.assertEqual(r['groups']['repeated']['all_label_accuracy'],0)

    def test_cpu_training_blocked_and_budget_bounded(self):
        with patch('torch.cuda.is_available',return_value=False),self.assertRaises(RuntimeError):cuda_preflight()
        with self.assertRaises(TimeoutError):list(within_budget([1],0))

    def test_epoch_seed_shuffle_repeatable(self):
        data=torch.utils.data.TensorDataset(torch.arange(20),torch.arange(20))
        cfg=self.cfg|{'batch_size':4}
        a=torch.cat([x for x,_ in loader(data,cfg,3,True)])
        legacy_generator=torch.Generator().manual_seed(cfg['model_seed']+3)
        legacy=torch.cat([x for x,_ in torch.utils.data.DataLoader(data,batch_size=4,shuffle=True,generator=legacy_generator,num_workers=0)])
        b=torch.cat([x for x,_ in loader(data,cfg,3,True)])
        c=torch.cat([x for x,_ in loader(data,cfg,4,True)])
        self.assertTrue(torch.equal(a,legacy));self.assertTrue(torch.equal(a,b));self.assertFalse(torch.equal(a,c))

    def test_parallel_prefetch_loader_preserves_seeded_sample_order(self):
        data=torch.utils.data.TensorDataset(torch.arange(32),torch.arange(32))
        cfg=self.cfg|{'batch_size':4}
        self.assertLessEqual(default_loader_workers(),4)
        first=torch.cat([x for x,_ in loader(data,cfg,5,True,num_workers=2,persistent_workers=False)])
        second=torch.cat([x for x,_ in loader(data,cfg,5,True,num_workers=2,persistent_workers=False)])
        other=torch.cat([x for x,_ in loader(data,cfg,6,True,num_workers=2,persistent_workers=False)])
        self.assertTrue(torch.equal(first,second));self.assertFalse(torch.equal(first,other))

    def test_persistent_prefetch_loader_can_be_reseeded_for_epoch_replay(self):
        data=torch.utils.data.TensorDataset(torch.arange(32),torch.arange(32))
        cfg=self.cfg|{'batch_size':4};generator=torch.Generator()
        batches=loader(data,cfg,shuffle=True,num_workers=2,generator=generator,persistent_workers=True)
        seed_epoch_sampler(generator,cfg['model_seed'],5);first=torch.cat([x for x,_ in batches])
        seed_epoch_sampler(generator,cfg['model_seed'],5);replay=torch.cat([x for x,_ in batches])
        seed_epoch_sampler(generator,cfg['model_seed'],6);next_epoch=torch.cat([x for x,_ in batches])
        self.assertTrue(torch.equal(first,replay));self.assertFalse(torch.equal(first,next_epoch))

    def test_progress_reports_completed_batch_counts(self):
        from contextlib import redirect_stdout
        import io as text_io
        output=text_io.StringIO()
        with redirect_stdout(output):
            values=list(report_progress([1,2,3],'train',2,3))
        self.assertEqual(values,[1,2,3])
        self.assertIn('batches=1/3',output.getvalue())
        self.assertIn('batches=3/3',output.getvalue())
        self.assertIn('E1_PROGRESS_FINAL phase=train epoch=2 batches=3/3',output.getvalue())

    def test_timeout_without_first_checkpoint_is_failure_and_keeps_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)
            with self.assertRaisesRegex(RuntimeError,'before the first completed epoch'):
                record_budget_stop(output,1)
            stop=json.loads((output/'budget_stop.json').read_text())
            self.assertEqual(stop['status'],'STOPPED');self.assertEqual(stop['incomplete_epoch'],1)
            (output/'last.pt').write_bytes(b'previous completed epoch')
            record_budget_stop(output,2)
            self.assertEqual(json.loads((output/'budget_stop.json').read_text())['incomplete_epoch'],2)
            self.assertEqual((output/'last.pt').read_bytes(),b'previous completed epoch')

    def test_epoch_estimate_includes_train_and_validation_input_time(self):
        estimate=benchmark_estimates([.10,.12,.11],[.04,.06,.05],120,24,8)
        self.assertAlmostEqual(estimate['estimated_train_only_seconds'],1.65)
        self.assertAlmostEqual(estimate['estimated_validation_seconds'],.15)
        self.assertAlmostEqual(estimate['estimated_train_epoch_seconds'],1.8)
        self.assertEqual(estimate['training_batches_per_epoch'],15)
        self.assertEqual(estimate['validation_batches_per_epoch'],3)

    def test_validation_zip_handle_reused_and_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'val.zip';raw=p.png_bytes(np.zeros((36,36),np.uint8))
            with zipfile.ZipFile(path,'w') as archive:archive.writestr('images/a.png',raw)
            data=PngData([{'image_path':'images/a.png','class_id':3}],zip_path=path)
            a,label=data[0];handle=data._archive;b,_=data[0]
            self.assertIs(handle,data._archive);self.assertTrue(torch.equal(a,b));self.assertEqual(label,3)
            data.close();self.assertIsNone(data._archive);self.assertIsNone(handle.fp)

    def test_checkpoint_resume_rng_optimizer_scheduler(self):
        previous=capture_state(None,0);self.addCleanup(restore_state,previous,None)
        torch.manual_seed(42);np.random.seed(42);random.seed(42)
        model=torch.nn.Linear(2,3);opt=torch.optim.Adam(model.parameters(),lr=.01)
        scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',patience=0)
        x=torch.tensor([[.2,.8]])
        def step(m,o):o.zero_grad();m(x).square().sum().backward();o.step()
        step(model,opt);scheduler.step(.5)
        cp=create_checkpoint(model=model,optimizer=opt,epoch=1,seed=42,best_val_all_label_accuracy=.5,
             run_id='unit-only',code_commit=p.BASE_COMMIT,config=self.cfg,preprocessing=dict(P04_PREPROCESSING),
             input_size=[1,36,36],dataset_version='fixture',manifest_hash='a'*64,class_mapping_version=p.MAPPING)
        cp['e1_state']=capture_state(scheduler,1)
        with tempfile.TemporaryDirectory() as d:
            paths=save_epoch_checkpoints(cp,d,is_best=True)
            expected=(random.random(),float(np.random.random()),torch.rand(2))
            step(model,opt);scheduler.step(.4)
            restored=torch.nn.Linear(2,3);other=torch.optim.Adam(restored.parameters(),lr=.01)
            other_scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(other,mode='max',patience=0)
            loaded=load_checkpoint(paths['last'],model=restored,optimizer=other)
            self.assertEqual(restore_state(loaded['e1_state'],other_scheduler),1)
            actual=(random.random(),float(np.random.random()),torch.rand(2))
            self.assertEqual(expected[:2],actual[:2]);self.assertTrue(torch.equal(expected[2],actual[2]))
            step(restored,other);other_scheduler.step(.4)
            self.assertTrue(all(torch.equal(a,b) for a,b in zip(model.parameters(),restored.parameters())))
            self.assertEqual(opt.param_groups[0]['lr'],other.param_groups[0]['lr'])


if __name__=='__main__':unittest.main()
