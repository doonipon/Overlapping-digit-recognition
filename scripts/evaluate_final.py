import argparse
import json, hashlib, zipfile, os, csv, io, re, statistics, sys, platform, time, gzip, itertools, shutil, math
from pathlib import Path, PurePosixPath
from collections import Counter
import numpy as np
from PIL import Image
import torch
from overlap_digits.training.checkpoint import validate_inference_metadata
from overlap_digits.models import CapsNet, capsule_lengths
from overlap_digits.inference import MAPPING_VERSION,P04_PREPROCESSING,InferenceSession,predict_request,read_p04_png
from overlap_digits.predict import _read_real_config
from overlap_digits.preprocessing import PreprocessingConfig,preprocess_image
from overlap_digits.labels import decode_class_id, encode_labels
from overlap_digits.losses import MarginLoss
from overlap_digits.predictions import load_evaluation_manifest, write_prediction_csv, read_prediction_csv
from overlap_digits.metrics import all_label_accuracy,digit_count_accuracy

H={'E0':'71b96182adb268eb5da52c9b8ac05494f2767a98e9efb4fe10c3a3c194c0a553','E1':'b43725fba02f6ceb2237c691c8937f7395fa639ed3b1ba45620f37beae4556f5','E2':'6f22e811455e6ff96898a66547443d50a4ff0798ed7b3b1a2a05abf91b4e3166','E2last':'ee49c35febd49aed53708b79ac68682c845357acf773b1241cab2d40096df673'}
IDS={'E0':('experiment-32500-val3250-test3250-wd-es-v1',5,5),'E1':('e1-120k-20261204-run01',11,11),'E2':('e2e-120k-run01',25,25),'E2last':('e2e-120k-run01',30,25)}
SIZES={'synthetic_val':3250,'real_dev':100,'synthetic_test':3250,'real_test':50}
REAL_HASH='08e87cb3f00d3b2694dc888c079bc372f60115986d156dbd4a370dd30a0f9430'
def digest(raw): return hashlib.sha256(raw).hexdigest()
def hashfile(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,data): p.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
def load(p):return json.loads(p.read_bytes())
def lines(raw):return [json.loads(row) for row in raw.splitlines() if row.strip()]
def safe(name):
    p=PurePosixPath(name)
    assert not p.is_absolute() and not any(x in ('..','.') for x in p.parts) and '\\' not in name and ':' not in name
    return p.as_posix()
def csvout(path,records):
    if not records:return
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,list(records[0]));w.writeheader();w.writerows(records)
def group(r):
    a=r['labels'];return 'single' if len(a)==1 else 'double_same' if a[0]==a[1] else 'double_diff'
def binof(v):return 'none' if v==0 else 'low' if v<=.15 else 'medium' if v<=.35 else 'high'
def independent_raw(train_ids,val_ids,test_ids):
    folder=MNIST
    def idx(name,count,md5):
        gz=folder/(name+'.gz')
        raw=(folder/name).read_bytes()
        assert hashlib.md5(gz.read_bytes(),usedforsecurity=False).hexdigest()==md5 and gzip.decompress(gz.read_bytes())==raw
        assert tuple(np.frombuffer(raw[:16],dtype='>i4'))==(2051,count,28,28)
        return np.frombuffer(raw[16:],dtype=np.uint8).reshape(count,784)
    tr=idx('train-images-idx3-ubyte',60000,'f68b3c2dcbeaaa9fbdd348bbdeb94873')
    te=idx('t10k-images-idx3-ubyte',10000,'9fb629c4189551a2d022fa330f9573f3')
    def index(ids,images):
        d={}
        for name in sorted(ids):
            d.setdefault(digest(images[int(name.split('-')[-1])].tobytes()),[]).append(name)
        return d
    a,b,c=index(train_ids,tr),index(val_ids,tr),index(test_ids,te)
    def intersections(x,y): return [{'left':x[k],'right':y[k]} for k in sorted(x.keys()&y.keys())]
    return {'train_test':intersections(a,c),'val_test':intersections(b,c),'train_val':intersections(a,b)}
def audit():
    assert hashfile(ARCH)=='21f24d11f8603d8e15c0af4b39342e57476cc4a3d0f52cdc7633575bd4d06868'
    z=zipfile.ZipFile(ARCH); assert len(z.namelist())==len(set(z.namelist()))
    lk=z.read('dataset_lock.json');assert digest(lk)=='7e3fbe2557b1e571d9fbe1d150261d9c8c307d3cd32c7f86bae684793f748120'
    lock=json.loads(lk); filehash=lock['file_sha256']
    inputs={}; src={}; canonical={}; syn_hash={}; all_ids=set()
    def freeze(name,blob,expected,version,split):
        assert digest(blob)==expected
        folder=O/'manifests';folder.mkdir(exist_ok=True)
        dst=folder/(name+'.jsonl');dst.write_bytes(blob)
        m=load_evaluation_manifest(dst,expected_sha256=expected,dataset_version=version,split=split)
        assert len(m.records())==SIZES[name]
        return m
    registry_blob=z.read('source_split_registry.json')
    assert digest(registry_blob)==filehash['source_split_registry.json']
    assert digest(z.read('configs/mnist_generator_39000_v1.json'))==filehash['configs/mnist_generator_39000_v1.json']
    registry={k:set(v) for k,v in json.loads(registry_blob).items()}
    assert {k:len(v) for k,v in registry.items()}==dict(train=54000,val=6000,test=10000)
    assert all(not registry[x]&registry[y] for x,y in itertools.combinations(registry,2))
    manifest_bytes={}
    for split,n in [('train',32500),('val',3250),('test',3250)]:
        blob=z.read(split+'.jsonl'); manifest_bytes[split]=blob
        assert digest(blob)==lock['manifest_hashes'][split]
        data=lines(blob);assert len(data)==n and Counter(x['class_id'] for x in data)=={i:n//65 for i in range(65)}
        ids={x['sample_id'] for x in data};assert len(ids)==n and not(ids&all_ids)
        all_ids|=ids
        src[split]={sid for row in data for sid in row['source_ids']}
        assert src[split]<=registry[split] and all(x['split']==split and encode_labels(x['labels'])==x['class_id'] and x['label_status']=='verified' for x in data)
        for x in data:
            if len(x['labels'])==2: assert x['overlap_bin']==binof(x['overlap_ratio'])
            else: assert x['overlap_bin'] is None and x['overlap_ratio'] is None
        syn_hash[split]={filehash[safe(x['image_path'])] for x in data}
        assert len({x['image_path'] for x in data})==n
        if split!='train':
            name='synthetic_'+split
            inputs[name]=freeze(name,blob,lock['manifest_hashes'][split],lock['dataset_version'],split)
    assert all(not src[x]&src[y] for x,y in itertools.combinations(src,2))
    e1m=D/'manifest.jsonl'; assert hashfile(e1m)=='a6c8ce5485ef4dcad1d1e8b78371425a539056c9ee490d0f4b540a809446aabb'
    assert hashfile(D/'config.json')=='0bb7762ce5047aec1f9b027f00814c7e5f302131932713df8037eae422c3529a'
    e1ids=set();e1src=set();e1class=Counter();e1png=set()
    with e1m.open(encoding='utf-8') as stream:
        for line in stream:
            row=json.loads(line)
            assert row['split']=='train' and row['sample_id'] not in e1ids and row['sample_id'] not in all_ids
            assert encode_labels(row['labels'])==row['class_id']
            e1ids.add(row['sample_id']);e1src.update(row['source_ids']);e1class[row['class_id']]+=1;e1png.add(row['png_sha256'])
    assert len(e1ids)==120000 and len(e1class)==65 and e1src<=registry['train']
    assert not e1src & (src['val']|src['test'])
    raw_check=independent_raw(src['train']|e1src,src['val'],src['test'])
    syn_duplicates={k:len((syn_hash['train']|e1png|syn_hash['val'])&syn_hash[k]) for k in ['test']}
    val_duplicates=len((syn_hash['train']|e1png)&syn_hash['val'])
    final=load(R/'.p06-final-real-v2.json')
    slock=R/'.p06-split-real-v2.json'
    assert final['status']=='finalized' and final['selected_config']=='global'
    assert final['split_lock_sha256']==hashfile(slock)=='553ba5ae9c968f05fed600befe505670fd3dc01674b0616c372efe57ae028a0a'
    assert final['config_sha256']==hashfile(R/final['config_id'])==REAL_HASH
    assert final['metadata_sha256']==hashfile(R/'collection.csv')
    assert final['final_report_sha256']==hashfile(REAL/'final-report.json')
    comp=REAL/'comparison/comparison.json'
    assert hashfile(comp)==final['comparison_sha256']
    cc=load(comp);print('comparison keys',list(cc),flush=True)
    cl=cc['rows']
    assert len(cl)==400 and all(x['sample_id'].startswith(('ph_','qa_')) for x in cl)
    cids={x['sample_id'] for x in cl}
    rl=load(slock);assert rl['allocation']=={'qa':'val','ph':'val','th':'test'}
    rsrc={}; raw_real={}; paths={}
    for split,name,groups in [('val','real_dev',{'ph':50,'qa':50}),('test','real_test',{'th':50})]:
        x=final['splits'][split]
        anchor={'val':'b6f01f7bcdfcfd13f174a80953791c52b2deb3434a014a6e8fa821c4ad36c977','test':'dce5ed866a918d1b8bf3d629dc6109982c9c6ff71c93c7ff567c2981fb7553a9'}[split]
        assert x['sha256']==anchor
        m=freeze(name,(R/x['manifest']).read_bytes(),anchor,'real-v2',split);rr=m.records()
        assert Counter(r['source_group'] for r in rr)==groups
        assert hashfile(R/f'planning-{split}.jsonl')==rl['splits'][split]['sha256']
        plan={r['sample_id']:r for r in lines((R/f'planning-{split}.jsonl').read_bytes())}
        for r in rr:
            assert all(plan[r['sample_id']][k]==r[k] for k in ['labels','class_id','source_ids','source_group','split','image_path'])
            assert r['overlap_bin'] is None and r['overlap_ratio'] is None
        rsrc[split]={s for r in rr for s in r['source_ids']}
        if split=='val': assert rsrc[split]==cids
        raw_real[split]={rl['verification'][r['sample_id']]['sha256'] for r in rr}
        for r in rr:assert safe(r['image_path']).split('/')[0]==r['source_group']
        inputs[name]=m
    assert not rsrc['test'] & rsrc['val']
    blocked={}
    if raw_check['train_test'] or raw_check['val_test'] or syn_duplicates['test']:
        blocked['synthetic_test']='Phát hiện trùng pixel nguồn hoặc hash PNG với train/validation.'
    if raw_check['train_val'] or val_duplicates:
        blocked['synthetic_val']='Phát hiện trùng pixel nguồn hoặc hash PNG với train.'
    if raw_real['test']&raw_real['val']:
        blocked['real_test']='Có ảnh trùng byte giữa QA/PH và TH.'
    audit={'e0_archive_sha256':hashfile(ARCH),'e0_dataset_lock_sha256':digest(lk),'e0_combined_manifest_hash':lock['combined_manifest_hash'],'e0_split_manifest_hashes':lock['manifest_hashes'],
           'e0_registry_sha256':digest(registry_blob),'registry_counts':{k:len(v) for k,v in registry.items()},'actual_mnist_source_counts':{k:len(v) for k,v in src.items()}|{'e1_train':len(e1src)},
           'e1_e2_train_manifest_sha256':hashfile(e1m),'e1_train_records':len(e1ids),'raw_mnist_exact_pixel_collisions':raw_check,'png_hash_collisions':syn_duplicates|{'val':val_duplicates},
           'real_final_lock_sha256':hashfile(R/'.p06-final-real-v2.json'),'real_split_lock_sha256':hashfile(slock),'real_preprocessing_sha256':REAL_HASH,
           'real_source_groups':rl['allocation'],'real_dev_only_preprocessing_comparison_records':len(cl),'writer_disjoint_mnist_verified':False,'blocked':blocked}
    dump(O/'data_audit.json',audit);print('dataset gates',blocked, 'raw matches',{k:len(v) for k,v in raw_check.items()},flush=True)
    return z, inputs, filehash, rl, audit


def models(audit):
    info={}
    sessions={}
    ev=load(E2_VERIFICATION)
    assert hashfile(E2_EVIDENCE_ZIP)==ev['zip_sha256']
    for n,h in ev['hashes'].items(): assert hashfile(E2_ARTIFACTS/n)==h
    receipt=load(E1_ARTIFACTS/'checkpoint_receipt.json')
    for n,h in receipt['files'].items():assert hashfile(E1_ARTIFACTS/n)==h
    assert receipt['manifest_sha256']==audit['e1_e2_train_manifest_sha256']
    for key,path in P.items():
        assert hashfile(path)==H[key],key
        raw=torch.load(path,map_location='cpu',weights_only=True)
        assert (raw['run_id'],raw['epoch'],raw['best_epoch'])==IDS[key]
        torchmodel=CapsNet().to(device='cpu',dtype=torch.float32)
        checked=validate_inference_metadata(raw,class_mapping_version=MAPPING_VERSION,input_size=[1,36,36],preprocessing=dict(P04_PREPROCESSING))
        torchmodel.load_state_dict(checked['model_state'],strict=True)
        assert all(t.dtype==torch.float32 and torch.isfinite(t).all() for t in torchmodel.parameters())
        sessions[key]=InferenceSession(torchmodel,run_id=raw['run_id'])
        assert raw['manifest_hash']==audit['e0_combined_manifest_hash' if key=='E0' else 'e1_e2_train_manifest_sha256']
        assert [h['epoch'] for h in raw['history']]==list(range(1,raw['epoch']+1))
        if key=='E2last': assert raw['history']==load(E2_ARTIFACTS/'history.json')
        if key=='E1': assert raw['history']==load(E1_ARTIFACTS/'history.json')[:11]
        if key=='E2': assert raw['history']==load(E2_ARTIFACTS/'history.json')[:25]
        dump(O/('config-'+key+'.json'),raw['config'])
        dump(O/('history-'+key+'-checkpoint.json'),raw['history'])
        info[key]={k:raw[k] for k in ('run_id','epoch','best_epoch','code_commit','manifest_hash','dataset_version','class_mapping_version','preprocessing','input_size','best_val_all_label_accuracy')}|{'checkpoint_sha256':H[key],'history_epochs_in_checkpoint':len(raw['history']),'config_embedded_verified':True,'strict_load_cpu_fp32':'PASS'}
        if 'e1_state' in raw:
            info[key]['state_provenance']={k:v for k,v in raw['e1_state'].items() if isinstance(v,(str,int,bool))}
        print('strict-load',key,info[key]['epoch'],flush=True)
    assert info['E2']['best_epoch']==max(load(E2_ARTIFACTS/'history.json'),key=lambda h:h['validation']['all_label_accuracy'])['epoch']==25
    dump(O/'models.json',info)
    shutil.copy2(E1_ARTIFACTS/'history.json',O/'history-E1-full.json')
    shutil.copy2(E2_ARTIFACTS/'history.json',O/'history-E2-full.json')
    return sessions
def stats(rows):
    ts=[r['true_class_id'] for r in rows];ps=[r['pred_class_id'] for r in rows];ss=[r['status'] for r in rows]
    n=len(rows)
    a=sum(t==p and s=='ok' for t,p,s in zip(ts,ps,ss))
    b=sum(p is not None and len(decode_class_id(t))==len(decode_class_id(p)) and s=='ok' for t,p,s in zip(ts,ps,ss))
    ca=all_label_accuracy(ts,ps,ss) if n else None
    cb=digit_count_accuracy(ts,ps,ss) if n else None
    if n:assert math.isclose(ca,a/n) and math.isclose(cb,b/n)
    ms=sorted(r['inference_ms'] for r in rows if r['status']=='ok')
    return dict(N=n,error_count=ss.count('error'),all_label_correct=a,all_label_incorrect=n-a,digit_count_correct=b,digit_count_incorrect=n-b,
                all_label_accuracy=ca,digit_count_accuracy=cb,median_inference_ms=statistics.median(ms) if ms else None,p95_inference_ms=ms[math.ceil(.95*len(ms))-1] if ms else None)
def run():
    torch.set_num_threads(2)
    z,inputs,fh,rl,report=audit()
    sessions=models(report)
    config=PreprocessingConfig(**_read_real_config(str(R/'locked-preprocessing-real-v2.json')))
    assert hashfile(R/'locked-preprocessing-real-v2.json')==REAL_HASH
    losses={k:[] for k in ('E2','E2last')}
    margin=MarginLoss()
    error_index=[]; diffs=[]; diagnostics=[]; flat=[]; metrics={}
    identifiers={}
    oldmetrics=load(OLD/'metrics.json') if OLD else {'splits': {}}
    prior_e1={r['sample_id']:r for r in load(PRIOR_E1)} if PRIOR_E1 else {}
    e1_parity=0
    run_start=time.perf_counter()
    for split in SIZES:
        if split in report['blocked']: continue
        manifest=inputs[split]; rows=manifest.records()
        raw_map={}
        # Verify exact bytes before using a split. CRC/missing/hash errors are evidence faults.
        for row in rows:
            path=safe(row['image_path'])
            blob=z.read(path) if split.startswith('synthetic') else (R/path).read_bytes()
            assert digest(blob)==(fh[path] if split.startswith('synthetic') else rl['verification'][row['sample_id']]['sha256']), (split,row['sample_id'])
            raw_map[row['sample_id']]=blob
        collected={k:[] for k in list(sessions)[:3]}
        oldrows={}
        if OLD and split in ('synthetic_val','real_dev'):
            with (OLD/(split+'-predictions.csv')).open(encoding='utf8',newline='') as fp:
                oldrows={(x['sample_id'],x['model'].replace('E2-E','E2')):x for x in csv.DictReader(fp)}
            assert len(oldrows)==len(rows)*3
        for i,row in enumerate(rows,1):
            sid=row['sample_id']; blob=raw_map[sid]; truth=row['class_id']
            try:
                if split.startswith('synthetic'):
                    image=read_p04_png(io.BytesIO(blob))
                else:
                    with Image.open(io.BytesIO(blob)) as opened:
                        opened.load();image=preprocess_image(opened,config).unsqueeze(0)
                image_error=None
            except (ValueError,OSError,RuntimeError,SyntaxError) as exc:
                image_error=type(exc).__name__
            keys=tuple(sessions) if split=='synthetic_val' else tuple(collected)
            for k in keys:
                timing=None; pred=None; reason=image_error
                if reason is None:
                    started=time.perf_counter()
                    answer=predict_request(sessions[k],image,input_mode='tensor')
                    timing=(time.perf_counter()-started)*1000
                    if answer['status']=='ok':
                        pred=answer['prediction']['class_id']
                        if k in losses and split=='synthetic_val':
                            losses[k].append((answer['prediction']['scores'],truth))
                    else:
                        reason=answer['error']['code']
                if k=='E2last': continue
                item=dict(run_id=f'final-20261206-{k}-{split}',sample_id=sid,true_class_id=truth,pred_class_id=pred,inference_ms=timing,status='error' if reason else 'ok')
                collected[k].append(item)
                if reason: diagnostics.append(dict(split=split,model=k,sample_id=sid,reason=reason))
                if oldrows:
                    old_row=oldrows[sid,k]; assert int(old_row['true_class_id'])==truth
                    if int(old_row['pred_class_id'])!=pred:
                        diffs.append(dict(split=split,model=k,sample_id=sid,previous=old_row['pred_class_id'],current=pred))
                if prior_e1 and k=='E1' and split=='real_dev':
                    old_e1=prior_e1[sid]; assert old_e1['true_class_id']==truth
                    e1_parity+=int(old_e1['pred_class_id']==pred)
            if i%250==0 or i==len(rows):print(f'{split} {i}/{len(rows)} elapsed={time.perf_counter()-run_start:.1f}s',flush=True)
        index={r['sample_id']:r for r in rows}
        metrics[split]={}
        for k,pred in collected.items():
            path=O/f'predictions-{split}-{k}.csv'
            run_id=pred[0]['run_id']
            if path.exists():
                previous=read_prediction_csv(path,manifest,run_id=run_id)
                assert [(r['sample_id'],r['pred_class_id'],r['status']) for r in previous]==[(r['sample_id'],r['pred_class_id'],r['status']) for r in pred]
            else:
                write_prediction_csv(path,pred,manifest,run_id=run_id)
            checked=read_prediction_csv(path,manifest,run_id=run_id)
            ref=lambda x:index[x['sample_id']]
            sections={
                'overall':stats(checked),
                'groups':{g:stats([r for r in checked if group(ref(r))==g]) for g in ('single','double_diff','double_same')},
                'overlap':{g:stats([r for r in checked if ref(r)['overlap_bin']==g]) for g in ('none','low','medium','high')} if split.startswith('synthetic') else {},
            }
            mt=np.zeros((65,66),dtype=int);mc=np.zeros((2,3),dtype=int)
            for r in checked:
                t,p=r['true_class_id'],r['pred_class_id']
                mt[t,65 if p is None else p]+=1
                mc[len(decode_class_id(t))-1,2 if p is None else len(decode_class_id(p))-1]+=1
            assert int(mt.sum())==int(mc.sum())==len(rows)
            metrics[split][k]=sections|dict(class_confusion=mt.tolist(),digit_count_confusion=mc.tolist(),prediction_csv=path.name,manifest_sha256=manifest.sha256)
            identifiers[split,k]={r['sample_id']:r for r in checked}
            flat.extend([dict(split=split,model=k,breakdown='overall',category='all',**sections['overall'])]+[dict(split=split,model=k,breakdown=sect,category=g,**v) for sect in ('groups','overlap') for g,v in sections[sect].items()])
            if k!='E2': continue
            wrong=sorted((r for r in checked if r['true_class_id']!=r['pred_class_id'] or r['status']=='error'),key=lambda r:r['sample_id'])
            folder=O/'errors'/split;folder.mkdir(parents=True,exist_ok=True)
            for r in wrong[:20]:
                sid=r['sample_id'];row=ref(r)
                fname=folder/(sid+'.png');fname.write_bytes(raw_map[sid])
                error_index.append(dict(split=split,sample_id=sid,true_labels=row['labels'],pred_labels=None if r['pred_class_id'] is None else decode_class_id(r['pred_class_id']),group=group(row),overlap_bin=row['overlap_bin'],status=r['status'],file=fname.relative_to(O).as_posix(),sha256=hashfile(fname),total_errors_in_split=len(wrong)))
        dump(O/'metrics.json',metrics)
    ld={}
    for k,rec in losses.items():
        if len(rec)==3250:
            values,labels=zip(*rec)
            ld['25' if k=='E2' else '30']=margin(torch.tensor(values,dtype=torch.float32),torch.tensor(labels,dtype=torch.long)).item()
    dump(O/'recomputed-validation-loss.json',dict(values=ld,source="CPU FP32 P06-B scores + MarginLoss on E0 validation, no interpolation"))
    agreements=[]
    for split in metrics:
        if split not in oldmetrics['splits']:continue
        for k in collected:
            prior_m=oldmetrics['splits'][split]['E2-E' if k=='E2' else k]['overall']
            now=metrics[split][k]['overall']
            agreements.append(dict(split=split,model=k,previous_all=prior_m['all_label_correct'],current_all=now['all_label_correct'],previous_count=prior_m['digit_count_correct'],current_count=now['digit_count_correct'],sample_prediction_differences=sum(x['split']==split and x['model']==k for x in diffs)))
    dump(O/'previous-comparison.json',dict(previous_e2e_evaluation=agreements,prior_E1_real_dev_prediction_matches=e1_parity,prior_E1_real_dev_records=len(prior_e1),prediction_differences=diffs))
    diffs2=[]
    for split in metrics:
        for sid,a in identifiers[split,'E2'].items():
            for mod in ('E0','E1'):
                b=identifiers[split,mod][sid]
                ax=a['pred_class_id']==a['true_class_id']; bx=b['pred_class_id']==b['true_class_id']
                if ax!=bx:diffs2.append(dict(split=split,sample_id=sid,comparison=mod,correct_model='E2' if ax else mod,true_class_id=a['true_class_id'],E2_pred_class_id=a['pred_class_id'],other_pred_class_id=b['pred_class_id']))
    csvout(O/'metrics.csv',flat)
    csvout(O/'correctness-disagreements.csv',diffs2)
    csvout(O/'errors/index.csv',error_index)
    dump(O/'errors/index.json',dict(selection='20 mã sample_id sai đầu tiên theo thứ tự từ điển, riêng từng tập, gồm cả lỗi xử lý',records=error_index))
    dump(O/'summary.json',dict(checked={s:{m:metrics[s][m]['overall'] for m in metrics[s]} for s in metrics},blocked=report['blocked'],processing_errors=diagnostics,elapsed_seconds=time.perf_counter()-run_start,python=sys.version,torch=torch.__version__,cpu_threads=torch.get_num_threads(),platform=platform.platform(),wall_time_protocol='predict_request, excludes preprocessing and raw input hash / read'))
    z.close()
def main():
    parser = argparse.ArgumentParser(description="Đánh giá checkpoint E0/E1/E2 đã khóa trên CPU.")
    for name in ("e0-zip", "mnist-raw", "e0-checkpoint", "e1-train", "e1-artifacts",
                 "e2-artifacts", "e2-evidence-zip", "e2-verification", "real-evidence", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--previous-evaluation", type=Path)
    parser.add_argument("--prior-e1-predictions", type=Path)
    args = parser.parse_args()
    global O, ARCH, MNIST, D, E1_ARTIFACTS, E2_ARTIFACTS, E2_EVIDENCE_ZIP, E2_VERIFICATION, REAL, R, OLD, PRIOR_E1, P
    O, ARCH, MNIST, D = args.out, args.e0_zip, args.mnist_raw, args.e1_train
    E1_ARTIFACTS, E2_ARTIFACTS = args.e1_artifacts, args.e2_artifacts
    E2_EVIDENCE_ZIP, E2_VERIFICATION = args.e2_evidence_zip, args.e2_verification
    REAL, R = args.real_evidence, args.real_evidence / "real-v2"
    OLD, PRIOR_E1 = args.previous_evaluation, args.prior_e1_predictions
    P = {"E0": args.e0_checkpoint, "E1": E1_ARTIFACTS / "best.pt",
         "E2": E2_ARTIFACTS / "best.pt", "E2last": E2_ARTIFACTS / "last.pt"}
    O.mkdir(parents=True, exist_ok=False)
    run()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run the evidence checker without Python -O")
    main()
