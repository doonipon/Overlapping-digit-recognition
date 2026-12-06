"""Fallback final, RNG inchangé et migration chỉ đọc; fixtures không phải training."""
from collections import Counter
from contextlib import closing
import copy
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from experiments.e1 import pipeline as p,full_generation as f
from experiments.e1.placement import find_offsets,POLICY,FALLBACK_V2_POLICY,validate_record
from experiments.e1.migration_review import assess,validate_sampling_metadata

ROOT=Path(__file__).resolve().parents[1]
CFG=ROOT/'experiments/e1/config.json'


class PlacementTests(unittest.TestCase):
    def test_all_bins_nearest_solution_matches_brute_force(self):
        glyph=np.zeros((30,30),np.float32);glyph[12:15,12:15]=1
        original=[[2,2],[2,2]]
        for target in ['none','low','medium','high']:
            expected=None
            for y1 in range(1,6):
                for x1 in range(1,6):
                    for y2 in range(1,6):
                        for x2 in range(1,6):
                            a=np.zeros((36,36),bool);b=a.copy();p.place_mask(a,glyph>.1,x1,y1);p.place_mask(b,glyph>.1,x2,y2)
                            ratio,_=p.calculate_overlap(a,b)
                            if ratio>.9 or p.get_overlap_bin(ratio)!=target:continue
                            key=(abs(x1-2)+abs(y1-2)+abs(x2-2)+abs(y2-2),x1,y1,x2,y2)
                            if expected is None or key<expected:expected=key
            actual,details=find_offsets([glyph,glyph],target,original,.9)
            self.assertEqual(actual,[[expected[1],expected[2]],[expected[3],expected[4]]])
            self.assertEqual(details['offset_L1_distance'],expected[0])
            self.assertLessEqual(details['relative_positions_checked'],4489)

    def test_no_solution_cap_and_bad_inputs(self):
        full=np.ones((33,33),np.float32)
        for target in ['none','low','medium','high']:
            selected,info=find_offsets([full,full],target,[[1,1],[1,1]],.9)
            self.assertIsNone(selected);self.assertFalse(info['found'])
        with self.assertRaises(ValueError):find_offsets([full,full],'none',[[0,1],[1,1]],.9)
        with self.assertRaises(ValueError):find_offsets([full,np.zeros_like(full)],'none',[[1,1],[1,1]],.9)

    def test_no_rng_or_input_mutation_and_deterministic(self):
        glyph=np.zeros((30,30),np.float32);glyph[12:15,12:15]=1;before=glyph.copy();original=[[2,2],[2,2]]
        with patch('numpy.random.default_rng',side_effect=AssertionError('fallback must not draw RNG')):
            a=find_offsets([glyph,glyph],'none',original,.9);b=find_offsets([glyph,glyph],'none',original,.9)
        self.assertEqual(a,b);self.assertTrue(np.array_equal(glyph,before));self.assertEqual(original,[[2,2],[2,2]])

    def test_committed_fallback_provenance_must_match_row(self):
        glyph=np.zeros((30,30),np.float32);glyph[12:15,12:15]=1
        offsets,record=find_offsets([glyph,glyph],'none',[[2,2],[2,2]],.9)
        cfg={'max_attempts':256,'max_overlap':.9};row={'attempt':255,'offsets':offsets,'overlap_bin':'none','overlap_ratio':0.,'overlap_pixels':0}
        validate_record(row,{'placement_fallback':record},cfg)
        for field,value in [('policy','unknown'),('found',False),('selected_offsets',[[0,0],[1,1]]),('relative_positions_checked',99999)]:
            with self.assertRaises(ValueError):validate_record(row,{'placement_fallback':record|{field:value}},cfg)

    def test_v2_provenance_and_legacy_v1_both_validate(self):
        cfg={'max_attempts':3,'max_overlap':.9};offsets=[[1,2],[3,4]]
        solver={'policy':POLICY,'found':True,'relative_positions_checked':12,'selected_offsets':offsets,
                'target_bin':'none','max_overlap':.9,'overlap_pixels':0,'overlap_ratio':0.}
        row={'attempt':1,'offsets':offsets,'overlap_bin':'none','overlap_ratio':0.,'overlap_pixels':0}
        stat={'attempts':3,'rejected':{'target_bin_not_met':1,'Excessive stroke change':1},'placement_fallback':{
            'policy':FALLBACK_V2_POLICY,'candidate_attempt':1,'exhaustion_attempt':2,
            'recovered_gate':'target_bin_not_met','pre_fallback_rejected':{'target_bin_not_met':2,'Excessive stroke change':1},
            'candidates_examined':[{'candidate_attempt':1,'found':True,'original_gate':'target_bin_not_met'}], 'solver':solver}}
        validate_record(row,stat,cfg)
        legacy_cfg={'max_attempts':256,'max_overlap':.9};legacy={'attempt':255,'offsets':offsets,'overlap_bin':'none','overlap_ratio':0.,'overlap_pixels':0}
        validate_record(legacy,{'placement_fallback':solver},legacy_cfg)
        bad=copy.deepcopy(stat);bad['placement_fallback']['candidate_attempt']=253
        with self.assertRaises(ValueError):validate_record(row,bad,cfg)


class TriggerAndMigrationTests(unittest.TestCase):
    def setUp(self):
        self.cfg=json.loads(CFG.read_text());self.sources={}
        for label in range(10):
            for j in range(2):
                raw=np.zeros((28,28),np.uint8);raw[5:20,8:13]=100+label*10+j
                sid=f'mnist-train-{label*2+j:06}';self.sources[sid]=p.Source(sid,'mnist',label,'train',raw)
        audit=patch.object(p,'audit_sources',return_value={'excluded_train_ids':[]});audit.start();self.addCleanup(audit.stop)
        glyph=patch.object(p,'digit_patch',side_effect=lambda raw,*args:raw[4:22,4:22].astype(np.float32)/255);glyph.start();self.addCleanup(glyph.stop)

    def test_only_last_mismatch_invokes_fallback_no_solution_stays_incomplete(self):
        cfg=self.cfg|{'max_attempts':3}
        with patch.object(p,'render',return_value=(np.zeros((36,36),np.uint8),.1,1)),patch('experiments.e1.placement.find_offsets',return_value=(None,{'found':False,'relative_positions_checked':1})) as solve:
            rows,images,report=p.generate(self.sources,cfg,divisor=1,start=12000,stop=12001)
        self.assertEqual(solve.call_count,4);self.assertEqual(rows,[]);self.assertEqual(report['status'],'INCOMPLETE')
        self.assertEqual(report['rejected_attempts'],{'target_bin_not_met':3})

    def test_first_success_and_patch_error_do_not_use_fallback_cap_uses_v2_only_on_exhaustion(self):
        cfg=self.cfg|{'max_attempts':2}
        with patch('experiments.e1.placement.find_offsets',side_effect=AssertionError('wrong trigger')):
            with patch.object(p,'render',return_value=(np.zeros((36,36),np.uint8),0.,0)):
                rows,_,_=p.generate(self.sources,cfg,divisor=1,start=12000,stop=12001)
                self.assertEqual(rows[0]['attempt'],0)
            with patch.object(p,'render',return_value=(np.zeros((36,36),np.uint8),.95,10)),patch('experiments.e1.placement.find_offsets',return_value=(None,{'found':False,'relative_positions_checked':1})) as solve:
                rows,_,report=p.generate(self.sources,cfg,divisor=1,start=12000,stop=12001)
                self.assertEqual(rows,[]);self.assertEqual(report['rejected_attempts'],{'ambiguous_overlap_above_cap':2});self.assertEqual(solve.call_count,2)
            with patch('experiments.e1.placement.find_offsets',side_effect=AssertionError('no valid patches')),patch.object(p,'digit_patch',side_effect=ValueError('Empty/clipped foreground')):
                rows,_,_=p.generate(self.sources,cfg,divisor=1,start=12000,stop=12001);self.assertEqual(rows,[])

    def test_v2_scans_prior_valid_candidates_after_last_attempt_patch_rejection(self):
        cfg=self.cfg|{'max_attempts':3};calls={'patch':0};selected=[[1,1],[20,20]]
        def make_patch(raw,*args):
            calls['patch']+=1
            if calls['patch']==5:raise ValueError('Excessive stroke change')
            return raw[4:22,4:22].astype(np.float32)/255
        solver={'policy':POLICY,'found':True,'relative_positions_checked':100,'selected_offsets':selected,
                'target_bin':'none','max_overlap':.9,'overlap_pixels':0,'overlap_ratio':0.,'offset_L1_distance':5}
        def render(ids,seeds,offsets,*args,**kwargs):
            return np.zeros((36,36),np.uint8),(0. if offsets==selected else .1),(0 if offsets==selected else 1)
        with patch.object(p,'digit_patch',side_effect=make_patch),patch.object(p,'render',side_effect=render),\
             patch('experiments.e1.placement.find_offsets',return_value=(selected,solver)) as find,\
             patch('numpy.random.default_rng',wraps=np.random.default_rng) as rng:
            rows,images,report=p.generate(self.sources,cfg,divisor=1,start=12000,stop=12001)
        self.assertEqual(report['status'],'PASS');self.assertEqual(len(rows),1);self.assertEqual(len(images),1)
        row=rows[0];stat=report['sampling_stats'][0];fb=stat['placement_fallback']
        self.assertEqual(row['attempt'],1);self.assertEqual(stat['attempts'],3)
        self.assertEqual(fb['policy'],FALLBACK_V2_POLICY);self.assertEqual(fb['candidate_attempt'],1)
        self.assertEqual(fb['exhaustion_attempt'],2);self.assertEqual(fb['recovered_gate'],'target_bin_not_met')
        self.assertEqual(fb['pre_fallback_rejected'],{'target_bin_not_met':2,'Excessive stroke change':1})
        self.assertEqual(stat['rejected'],{'target_bin_not_met':1,'Excessive stroke change':1});self.assertEqual(find.call_count,1)
        self.assertEqual(rng.call_count,3);validate_record(row,stat,cfg)

    def test_v2_journal_record_replays_on_read_only_resume(self):
        cfg=self.cfg|{'max_attempts':256};ids=['mnist-train-000000','mnist-train-000001']
        seed=p.stable_seed(cfg['generation_seed'],10,448);augmented=seed%100>=int(cfg['clean_fraction']*100)
        seeds=[101,202];photo=303;patches=[p.digit_patch(self.sources[s].image,sd,augmented,cfg) for s,sd in zip(ids,seeds)]
        original=[[1,1],[1,1]];selected,solver=find_offsets(patches,'none',original,cfg['max_overlap'])
        image,ratio,pixels=p.render(ids,seeds,selected,augmented,photo,self.sources,cfg,patches=patches)
        row={'schema_version':cfg['schema'],'sample_id':'e1-train-10-000448','split':'train','domain':'synthetic',
             'labels':[0,0],'class_id':10,'digit_count':2,'source_ids':ids,'source_datasets':['mnist','mnist'],
             'seed':seed,'attempt':254,'augmentation_seeds':seeds,'photometric_seed':photo,'augmented':augmented,
             'offsets':selected,'blend_mode':'sum_clip','overlap_ratio':ratio,'overlap_pixels':pixels,
             'overlap_bin':'none','overlap_basis':'clean_augmented_masks_threshold_0.1','config_id':'config.json',
             'image_path':'images/e1-train-10-000448.png','label_status':'pending','exclusion_reason':None,
             'png_sha256':p.digest(p.png_bytes(image))}
        stat={'class_id':10,'index':448,'target_bin':'none','attempts':256,'accepted':True,'seconds':.01,
              'rejected':{'target_bin_not_met':254,'Excessive stroke change':1},
              'placement_fallback':{'policy':FALLBACK_V2_POLICY,'candidate_attempt':254,'exhaustion_attempt':255,
                 'recovered_gate':'target_bin_not_met','pre_fallback_rejected':{'target_bin_not_met':255,'Excessive stroke change':1},
                 'candidates_examined':[{'candidate_attempt':254,'original_gate':'target_bin_not_met','found':True,
                                            'relative_positions_checked':solver['relative_positions_checked']}],
                 'solver':solver}}
        validate_sampling_metadata(row,stat,[(10,448)],0,cfg)
        with self.assertRaisesRegex(ValueError,'Migration sampling metadata differs'):
            validate_sampling_metadata(row,stat|{'attempts':255},[(10,448)],0,cfg)
        identity=self.identity()
        def fake_generate(source_map,config,**kwargs):
            if kwargs['start']<kwargs['stop']:kwargs['on_sample'](kwargs['start'],row,image,stat)
            return [],[],{'status':'PASS','requested':1,'produced':1,'rejected_attempts':stat['rejected']}
        with tempfile.TemporaryDirectory() as temp,patch.object(f,'plan',side_effect=lambda *args:iter([(10,448)])),patch.object(p,'generate',side_effect=fake_generate):
            target=Path(temp)/'v2-run';first=f.run(self.sources,cfg,target,identity,divisor=1,stop_after=1)
            self.assertEqual(first['status'],'PASS');self.assertEqual(first['placement_fallback_count'],1)
            before=(target/'journal.sqlite3').read_bytes()
            resumed=f.run(self.sources,cfg,target,identity,divisor=1,resume=True,stop_after=1)
            self.assertEqual(resumed['status'],'PASS');self.assertEqual(resumed['placement_fallback_count'],1)
            self.assertEqual(before,(target/'journal.sqlite3').read_bytes())

    def test_v2_can_rescue_over_cap_candidate_only_if_final_geometry_passes(self):
        cfg=self.cfg|{'max_attempts':2};selected=[[1,1],[20,20]]
        patches=[self.sources['mnist-train-000000'].image[4:22,4:22].astype(np.float32)/255,
                 self.sources['mnist-train-000001'].image[4:22,4:22].astype(np.float32)/255]
        _,solver=find_offsets(patches,'none',[[1,1],[1,1]],cfg['max_overlap'])
        render_results=[]
        def render(ids,seeds,offsets,*args,**kwargs):
            ratio=0. if offsets==selected else .95
            render_results.append(ratio)
            return np.zeros((36,36),np.uint8),ratio,0 if ratio==0 else 20
        details=solver|{'selected_offsets':selected,'found':True,'target_bin':'none','max_overlap':.9,
                        'overlap_pixels':0,'overlap_ratio':0.}
        with patch.object(p,'render',side_effect=render),patch('experiments.e1.placement.find_offsets',return_value=(selected,details)):
            rows,_,report=p.generate(self.sources,cfg,divisor=1,start=12000,stop=12001)
        self.assertEqual(report['status'],'PASS');row=rows[0];stat=report['sampling_stats'][0];fb=stat['placement_fallback']
        self.assertEqual(row['attempt'],1);self.assertEqual(row['overlap_bin'],'none');self.assertEqual(row['overlap_ratio'],0.)
        self.assertEqual(fb['recovered_gate'],'ambiguous_overlap_above_cap')
        self.assertEqual(fb['pre_fallback_rejected'],{'ambiguous_overlap_above_cap':2})
        self.assertEqual(stat['rejected'],{'ambiguous_overlap_above_cap':1});validate_record(row,stat,cfg)
        bad=details|{'overlap_ratio':.95,'overlap_pixels':20}
        with patch.object(p,'render',return_value=(np.zeros((36,36),np.uint8),.95,20)),patch('experiments.e1.placement.find_offsets',return_value=(selected,bad)):
            with self.assertRaisesRegex(ValueError,'Fallback v2 geometry verification'):
                p.generate(self.sources,cfg,divisor=1,start=12000,stop=12001)

    def identity(self):
        files=list((ROOT/'experiments/e1').glob('*.py'))+list((ROOT/'src/overlap_digits').rglob('*.py'))
        return {'config_sha256':p.digest(p.canonical_json(self.cfg)),'fixture_runtime':'unchanged',
                'source_sha256':{x.relative_to(ROOT).as_posix():p.file_hash(x) for x in files}}

    def old_fixture(self,root):
        target=self.identity();old=copy.deepcopy(target);old['source_sha256']['experiments/e1/pipeline.py']='0'*64
        f.run(self.sources,self.cfg,root,old,divisor=500,stop_after=2)
        index={x.relative_to(root).as_posix():p.file_hash(x) for x in root.rglob('*') if x.is_file() and x.name!='.run.lock'}
        path=root.parent/'trusted-index.json';path.write_text(json.dumps(index));return path,p.file_hash(path),target

    def test_migration_is_read_only_and_normal_resume_still_refuses_old_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'old';index,pin,target=self.old_fixture(root);before={x.relative_to(root).as_posix():x.read_bytes() for x in root.rglob('*') if x.is_file()}
            report=assess(root,index,pin,self.sources,self.cfg,target)
            self.assertEqual(report['prefix_replayed'],2);self.assertFalse(report['migration_applied'])
            with self.assertRaisesRegex(ValueError,'identity changed|environment changed'):
                f.run(self.sources,self.cfg,root,target,divisor=500,resume=True,stop_after=1)
            self.assertEqual(before,{x.relative_to(root).as_posix():x.read_bytes() for x in root.rglob('*') if x.is_file()})

    def test_migration_allows_only_isolated_dry_run_source_addition(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'old';index,pin,target=self.old_fixture(root)
            old=json.loads((root/'run_identity.json').read_text())
            old['identity']['source_sha256'].pop('experiments/e1/dry_run.py')
            (root/'run_identity.json').write_bytes(p.canonical_json(old))
            hashes=json.loads(index.read_text());hashes['run_identity.json']=p.file_hash(root/'run_identity.json')
            index.write_text(json.dumps(hashes))
            report=assess(root,index,p.file_hash(index),self.sources,self.cfg,target)
            self.assertIn('experiments/e1/dry_run.py',report['source_changes'])

    def test_migration_rejects_modified_dry_run_module(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'old';index,pin,target=self.old_fixture(root)
            old=json.loads((root/'run_identity.json').read_text())
            old['identity']['source_sha256']['experiments/e1/dry_run.py']='0'*64
            (root/'run_identity.json').write_bytes(p.canonical_json(old))
            hashes=json.loads(index.read_text());hashes['run_identity.json']=p.file_hash(root/'run_identity.json')
            index.write_text(json.dumps(hashes))
            with self.assertRaisesRegex(ValueError,'Unexpected migration source'):
                assess(root,index,p.file_hash(index),self.sources,self.cfg,target)

    def test_migration_rejects_wrong_pin_payload_runtime_and_extra_file(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'old';index,pin,target=self.old_fixture(root)
            with self.assertRaises(ValueError):assess(root,index,'0'*64,self.sources,self.cfg,target)
            with self.assertRaises(ValueError):assess(root,index,pin,self.sources,self.cfg,target|{'fixture_runtime':'changed'})
            (root/'unexpected').write_bytes(b'x')
            with self.assertRaises(ValueError):assess(root,index,pin,self.sources,self.cfg,target)
            (root/'unexpected').unlink();image=next((root/'images').iterdir());image.write_bytes(image.read_bytes()+b'changed')
            with self.assertRaises(ValueError):assess(root,index,pin,self.sources,self.cfg,target)

    def test_migration_rejects_forged_target_source_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'old';index,pin,target=self.old_fixture(root);wrong=copy.deepcopy(target);wrong['source_sha256']['experiments/e1/numeric.py']='0'*64
            with self.assertRaisesRegex(ValueError,'current checkout'):assess(root,index,pin,self.sources,self.cfg,wrong)

    def test_stable_E0_identity_excludes_only_three_timing_fields(self):
        original={'payload_sha256':'PASS','dataset_lock_sha256':'a'*64,'files':39007,
                  'archive_sha256':None,'format':'direct_directory','listing_seconds':1.,'hash_seconds':2.,'total_seconds':3.}
        before=copy.deepcopy(original)
        repeat=original|{'listing_seconds':7.,'hash_seconds':8.,'total_seconds':9.}
        self.assertEqual(f.stable_e0_identity(original),f.stable_e0_identity(repeat))
        for key,value in [('dataset_lock_sha256','b'*64),('files',39006),('payload_sha256','FAIL'),('format','archive')]:
            self.assertNotEqual(f.stable_e0_identity(original),f.stable_e0_identity(repeat|{key:value}))
        self.assertEqual(original,before)

    def test_migration_rejects_unexpected_old_source_change(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'old';index,pin,target=self.old_fixture(root)
            old=json.loads((root/'run_identity.json').read_text());old['identity']['source_sha256']['experiments/e1/numeric.py']='0'*64
            (root/'run_identity.json').write_bytes(p.canonical_json(old))
            hashes=json.loads(index.read_text());hashes['run_identity.json']=p.file_hash(root/'run_identity.json');index.write_text(json.dumps(hashes))
            with self.assertRaisesRegex(ValueError,'Unexpected migration source'):assess(root,index,p.file_hash(index),self.sources,self.cfg,target)


class RealBlockedRegression(unittest.TestCase):
    def test_e1_train_10_000040_same_rng_sources_and_only_offsets_change(self):
        source=ROOT/'output/e1-120000-v1-20261203T134332Z-dfd2b7fe';evidence=source.with_name(source.name+'-evidence')
        trace_path=ROOT/'output/e1-blocked-geometry-diagnosis-20261203-210052/final/attempts.jsonl'
        if not evidence.exists() or not trace_path.exists():self.skipTest('Original blocked artifact/diagnostic not supplied')
        meta=json.loads((evidence/'execution.json').read_text());raw=Path(meta['command'][meta['command'].index('--mnist-root')+1])
        if not raw.exists():self.skipTest('Original verified MNIST raw not available')
        from experiments.e1.inputs import locked_registry
        e0=Path(meta['command'][meta['command'].index('--e0-input')+1]);registry=locked_registry(e0/'source_split_registry.json')
        sources={s.id:s for s in p.load_mnist_train(raw,registry)};cfg=json.loads(CFG.read_text());prior=[json.loads(s) for s in trace_path.read_text().splitlines()][255]
        generated=[]
        for _ in range(2):
            rows,images,report=p.generate(sources,cfg,divisor=1,start=10040,stop=10041)
            self.assertEqual(report['status'],'PASS');self.assertEqual(report['attempts_total'],256)
            row=rows[0];self.assertEqual(row['source_ids'],prior['source_ids']);self.assertEqual(row['augmentation_seeds'],prior['augmentation_seeds'])
            self.assertEqual(row['photometric_seed'],prior['photometric_seed']);self.assertEqual(row['attempt'],255)
            self.assertEqual(row['offsets'],[[2,5],[15,10]]);self.assertEqual(row['overlap_pixels'],0);self.assertEqual(row['overlap_bin'],'none')
            stat=report['sampling_stats'][0];self.assertEqual(stat['rejected'],{'target_bin_not_met':254,'Empty/clipped foreground':1})
            self.assertEqual(stat['placement_fallback']['policy'],POLICY)
            self.assertTrue(np.array_equal(p.reconstruct(row,sources,cfg),images[0]));generated.append((row,images[0]))
        self.assertEqual(generated[0][0],generated[1][0]);self.assertTrue(np.array_equal(generated[0][1],generated[1][1]))

    def test_e1_train_10_000448_real_mnist_replays_and_v2_recovers(self):
        diagnostic=ROOT/'output/e1-blocked-second-diagnosis-20261203/diagnosis.json'
        if not diagnostic.exists():self.skipTest('Real MNIST diagnostic/input locations unavailable')
        evidence=json.loads(diagnostic.read_text(encoding='utf-8'))
        descriptor=Path(evidence['mnist_input_descriptor']);e0_path=Path(evidence['e0_path'])
        if not descriptor.exists() or not e0_path.exists():self.skipTest('Locked real MNIST/E0 source not available')
        from experiments.e1.inputs import E0Reader
        with E0Reader(e0_path,workers=4) as reader:
            registry,_,_=__import__('experiments.e1.run',fromlist=['e0_bundle']).e0_bundle(reader)
            sources_list=p.load_mnist_train(descriptor,registry)
        sources={s.id:s for s in sources_list};cfg=json.loads(CFG.read_text(encoding='utf-8'));replays=[]
        for _ in range(2):
            rows,images,report=p.generate(sources,cfg,divisor=1,start=10448,stop=10449)
            self.assertEqual(report['status'],'PASS');self.assertEqual(report['attempts_total'],256)
            self.assertEqual(report['rejected_attempts'],{'target_bin_not_met':186,'Excessive stroke change':65,'ambiguous_overlap_above_cap':4})
            row=rows[0];stat=report['sampling_stats'][0];fb=stat['placement_fallback']
            self.assertEqual(row['sample_id'],'e1-train-10-000448');self.assertEqual(row['labels'],[0,0])
            self.assertEqual(row['attempt'],254);self.assertEqual(row['overlap_bin'],'none')
            self.assertEqual(row['offsets'],[[2,15],[2,1]]);self.assertEqual(row['overlap_pixels'],0)
            self.assertEqual(stat['attempts'],256);self.assertEqual(stat['rejected'],{'target_bin_not_met':186,'Excessive stroke change':65,'ambiguous_overlap_above_cap':4})
            self.assertEqual(fb['policy'],FALLBACK_V2_POLICY);self.assertEqual(fb['candidate_attempt'],254)
            self.assertEqual(fb['exhaustion_attempt'],255);self.assertEqual(fb['recovered_gate'],'target_bin_not_met')
            self.assertEqual(fb['pre_fallback_rejected'],{'Excessive stroke change':65,'ambiguous_overlap_above_cap':4,'target_bin_not_met':187})
            self.assertTrue(np.array_equal(p.reconstruct(row,sources,cfg),images[0]))
            validate_record(row,stat,cfg);replays.append((row,p.digest(images[0].tobytes())))
        self.assertEqual(replays[0],replays[1])
