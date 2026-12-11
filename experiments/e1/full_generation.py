"""Ghi E1 tuần tự; journal bền vững, resume fail-closed, không training."""
import argparse
from collections import Counter
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import time
import uuid

from . import pipeline as p
from .inputs import E0Reader, mnist_source_hashes, tree_files
from .run import e0_bundle


def atomic(path, payload):
    """Ghi file tạm cùng volume rồi replace; không sửa input."""
    path=Path(path);temporary=path.parent/('.pending-'+uuid.uuid4().hex)
    with temporary.open('xb') as stream:
        stream.write(payload);stream.flush();os.fsync(stream.fileno())
    os.replace(temporary,path)


@contextmanager
def writer_lock(root):
    """Khóa OS tự nhả khi process chết; không dựa vào PID/lock mồ côi."""
    with (root/'.run.lock').open('a+b') as stream:
        if stream.tell()==0:stream.write(b'0');stream.flush()
        stream.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:yield
        finally:
            stream.seek(0)
            if os.name=='nt':msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(stream,fcntl.LOCK_UN)


def stable_e0_identity(e0):
    """Timing là số đo từng phiên, không phải identity; các hash/gates giữ nguyên."""
    return {k:v for k,v in e0.items() if k not in {'listing_seconds','hash_seconds','total_seconds'}}


def source_identity(cfg, mnist, e0):
    import numpy, PIL
    root=Path(__file__).resolve().parents[2]
    files=list((root/'experiments/e1').glob('*.py'))+list((root/'src/overlap_digits').rglob('*.py'))
    return {'config_sha256':p.digest(p.canonical_json(cfg)),
            'source_sha256':{f.relative_to(root).as_posix():p.file_hash(f) for f in sorted(files)},
            'MNIST':mnist_source_hashes(mnist),'E0':stable_e0_identity(e0),
            'environment':{'python':sys.version,'numpy':numpy.__version__,'pillow':PIL.__version__},
            'PNG_encoder_probe':p.digest(p.png_bytes(__import__('numpy').arange(1296,dtype='uint16').reshape(36,36).astype('uint8'))),
            'numeric_backend':__import__('experiments.e1.numeric',fromlist=['BACKEND']).BACKEND}


def plan(cfg, divisor):
    p.validate_config(cfg)
    if type(divisor) is not int or divisor<1 or any(cfg[k]%divisor for k in ['single_per_class','pair_per_class']):
        raise ValueError('Invalid balanced divisor')
    for cid,labels in enumerate(p.CLASS_TO_LABELS):
        for index in range(cfg['single_per_class' if len(labels)==1 else 'pair_per_class']//divisor):
            yield cid,index


def validate_row(row, position, keys, sources, allowed, cfg, image_bytes):
    cid,index=keys[position];labels=list(p.CLASS_TO_LABELS[cid]);sid=f'e1-train-{cid:02}-{index:06}'
    if (row['sample_id']!=sid or row['class_id']!=cid or row['labels']!=labels
        or row['digit_count']!=len(labels) or row['split']!='train'
        or row['domain']!='synthetic' or row['image_path']!=f'images/{sid}.png'
        or row['config_id']!='config.json' or not set(row['source_ids'])<=allowed
        or row['schema_version']!=cfg['schema'] or row['label_status']!='pending'
        or row['exclusion_reason'] is not None
        or row['blend_mode']!=('sum_clip' if len(labels)==2 else None)
        or row['source_datasets']!=[sources[s].dataset for s in row['source_ids']]
        or row['seed']!=p.stable_seed(cfg['generation_seed'],cid,index)
        or row['augmented']!=(row['seed']%100>=int(cfg['clean_fraction']*100))):
        raise ValueError('Journal identity/label/seed/leakage')
    target=None if len(labels)==1 else cfg['overlap_bins'][index%4]
    if row['overlap_bin']!=target:raise ValueError('Overlap quota')
    if len(labels)==2 and row['overlap_ratio']>cfg['max_overlap']:raise ValueError('Overlap cap')
    return p.reconstruct(row,sources,cfg,reference_png=image_bytes)


def run(sources,cfg,output,identity,*,divisor=1,resume=False,stop_after=None):
    """Mỗi callback commit đúng một ảnh; checkpoint là prefix liên tục đã replay."""
    output=Path(output)
    if stop_after is not None and (type(stop_after) is not int or stop_after<1):raise ValueError('Bad stop-after')
    if not resume:output.mkdir(parents=True,exist_ok=False)
    if not output.is_dir():raise ValueError('Missing resume directory')
    # tree_files từ chối junction/symlink, kể cả trong images.
    tree_files(output)
    if shutil.disk_usage(output).free<2*1024**3:raise OSError('Require 2 GiB free; no partial quota fallback')
    keys=list(plan(cfg,divisor));total=len(keys)
    meta={'schema':'e1-generation-journal-v1','identity':identity,'divisor':divisor,'requested':total}
    audit=p.audit_sources(list(sources.values()));allowed={s.id for s in sources.values() if s.split=='train'}-set(audit['excluded_train_ids'])
    with writer_lock(output):
        if resume:
            if json.loads((output/'run_identity.json').read_text())!=meta:raise ValueError('Resume source/config/input/environment changed')
            if (output/'config.json').read_bytes()!=p.canonical_json(cfg):raise ValueError('Stored config changed')
            if not (output/'journal.sqlite3').is_file():raise ValueError('Missing journal; no unchecked cache recovery')
        else:
            atomic(output/'config.json',p.canonical_json(cfg))
            atomic(output/'run_identity.json',p.canonical_json(meta));(output/'images').mkdir()
        known={'config.json','run_identity.json','journal.sqlite3','journal.sqlite3-journal','.run.lock','images',
               'state.json','manifest.jsonl','sampling.jsonl','report.json','hashes.json'}
        if any(f.name not in known and not f.name.startswith('.pending-') for f in output.iterdir()):raise ValueError('Unexpected output file')
        db=sqlite3.connect(output/'journal.sqlite3')
        try:
            db.execute('PRAGMA synchronous=FULL')
            if not resume:db.execute('CREATE TABLE samples (position INTEGER PRIMARY KEY, sample_id TEXT UNIQUE, record TEXT, statistic TEXT, pixel_sha TEXT)');db.commit()
            if db.execute('PRAGMA integrity_check').fetchone()[0]!='ok':raise ValueError('Corrupt journal')
            cursor=0;seen=set()
            for pos,sid,record,stat,pixel in db.execute('SELECT * FROM samples ORDER BY position'):
                if pos!=cursor or pos>=total:raise ValueError('Journal gap/extra')
                row=json.loads(record);statistic=json.loads(stat)
                if sid!=row['sample_id']:raise ValueError('Journal sample ID mismatch')
                fallback=statistic.get('placement_fallback',{})
                v2=fallback.get('policy')=='exhaustion-reverse-eligible-pair-v2'
                if (statistic['class_id']!=row['class_id'] or statistic['index']!=keys[pos][1]
                    or statistic['target_bin']!=row['overlap_bin'] or statistic['accepted'] is not True
                    or statistic['attempts']!=(cfg['max_attempts'] if v2 else row['attempt']+1)
                    or sum(statistic['rejected'].values())!=statistic['attempts']-1
                    or not math.isfinite(statistic['seconds']) or statistic['seconds']<0):
                    raise ValueError('Journal sampling metadata changed')
                from .placement import validate_record
                validate_record(row,statistic,cfg)
                data=(output/row['image_path']).read_bytes()
                image=validate_row(row,pos,keys,sources,allowed,cfg,data)
                if p.digest(image.tobytes())!=pixel:raise ValueError('Journal pixel hash changed')
                seen.add(row['image_path']);cursor+=1
            # Có thể còn đúng một PNG được publish trước khi transaction commit.
            orphan={f.relative_to(output).as_posix() for f in (output/'images').iterdir()}-seen
            expected_orphan=set() if cursor==total else {f'images/e1-train-{keys[cursor][0]:02}-{keys[cursor][1]:06}.png'}
            if not orphan<=expected_orphan:raise ValueError('Unexpected/missing image or non-prefix orphan')
            start=cursor;end=total if stop_after is None else min(total,start+stop_after);started=time.perf_counter()
            def sink(position,row,image,statistic):
                nonlocal cursor
                if position%1000==0 and shutil.disk_usage(output).free<1024**3:raise OSError('Disk headroom below 1 GiB; resume after freeing space')
                if row is None:raise ValueError('Bounded rejection exhausted; no replacement/drop/bin change: '+str(statistic))
                raw=p.png_bytes(image);replayed=validate_row(row,position,keys,sources,allowed,cfg,raw)
                target=output/row['image_path']
                if target.exists():
                    if target.read_bytes()!=raw:raise ValueError('Orphan PNG differs; never overwrite')
                else:atomic(target,raw)
                with db:db.execute('INSERT INTO samples VALUES (?,?,?,?,?)',(position,row['sample_id'],json.dumps(row,sort_keys=True),json.dumps(statistic,sort_keys=True),p.digest(replayed.tobytes())))
                cursor=position+1
                if cursor%100==0 or cursor==end:
                    atomic(output/'state.json',p.canonical_json({'status':'RUNNING','committed':cursor,'requested':total,'invocation_seconds':time.perf_counter()-started}))
                    print(json.dumps({'committed':cursor,'requested':total,'invocation_seconds':time.perf_counter()-started}),flush=True)
            try:
                p.generate(sources,cfg,divisor=divisor,start=start,stop=end,on_sample=sink,collect=False)
            except BaseException:
                atomic(output/'state.json',p.canonical_json({'status':'INTERRUPTED','committed':cursor,'requested':total}))
                raise
            if cursor<total:
                atomic(output/'state.json',p.canonical_json({'status':'INCOMPLETE','committed':cursor,'requested':total}))
                return {'status':'INCOMPLETE','committed':cursor,'requested':total}
            classes=Counter();overlap=Counter();augmentation=Counter();rejected=Counter();attempts=0;fallback_count=0
            # Manifest chỉ publish sau đủ quota; streaming, không giữ 120k record/ảnh trong RAM.
            temporary=output/('.pending-'+uuid.uuid4().hex)
            with temporary.open('xb') as stream:
                for record,stat in db.execute('SELECT record,statistic FROM samples ORDER BY position'):
                    row=json.loads(record);stat=json.loads(stat)
                    if p.file_hash(output/row['image_path'])!=row['png_sha256']:raise ValueError('Final PNG changed')
                    stream.write(p.canonical_json(row)+b'\n');classes[row['class_id']]+=1;overlap[row['overlap_bin'] or 'single']+=1
                    augmentation[str(row['augmented'])]+=1;rejected.update(stat['rejected']);attempts+=stat['attempts']
                    fallback_count+=int('placement_fallback' in stat)
                stream.flush();os.fsync(stream.fileno())
            if classes!=Counter(cid for cid,_ in keys):raise ValueError('Final class quotas')
            if len(list((output/'images').iterdir()))!=total:raise ValueError('Final image coverage')
            os.replace(temporary,output/'manifest.jsonl')
            temporary=output/('.pending-'+uuid.uuid4().hex)
            with temporary.open('xb') as stream:
                for (stat,) in db.execute('SELECT statistic FROM samples ORDER BY position'):stream.write(p.canonical_json(json.loads(stat))+b'\n')
                stream.flush();os.fsync(stream.fileno())
            os.replace(temporary,output/'sampling.jsonl')
            report={'status':'PASS','requested':total,'produced':cursor,'replay_verified':cursor,'failures':[],
                    'class_counts':dict(classes),'overlap_counts':dict(overlap),'augmented_counts':dict(augmentation),
                    'attempts_total':attempts,'rejected_attempts':dict(rejected),'rejection_rate':sum(rejected.values())/attempts,
                    'source_audit':audit,'manifest_sha256':p.file_hash(output/'manifest.jsonl'),
                    'placement_policy':__import__('experiments.e1.placement',fromlist=['POLICY']).POLICY,'placement_fallback_count':fallback_count,
                    'config_sha256':p.digest(p.canonical_json(cfg)),'identity':identity,'source_registry_ref':'E0 pinned source_split_registry.json',
                    'test_images_read':0,'validation_policy':'Unmodified external E0 validation bound by the pinned E0 dataset_lock',
                    'training':'NOT RUN','human_qa':'PENDING for full dataset; pilot acceptance is separate'}
            atomic(output/'report.json',p.canonical_json(report))
        finally:db.close()
        atomic(output/'hashes.json',p.canonical_json({f.relative_to(output).as_posix():p.file_hash(f) for f in output.rglob('*') if f.is_file() and f.name in {'config.json','run_identity.json','manifest.jsonl','report.json','sampling.jsonl','journal.sqlite3'}}))
        atomic(output/'state.json',p.canonical_json({'status':'COMPLETE','committed':cursor,'requested':total,'report_sha256':p.file_hash(output/'report.json')}))
        return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mnist-root',type=Path,required=True);parser.add_argument('--e0-input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--generate',action='store_true')
    parser.add_argument('--resume',action='store_true');parser.add_argument('--stop-after',type=int)
    parser.add_argument('--divisor',type=int,default=1)
    args=parser.parse_args();cfg=json.loads(Path(__file__).with_name('config.json').read_text())
    from .execution import available_ram
    ram=available_ram()
    if ram is not None and ram<512*1024**2:raise MemoryError('Need at least 512 MiB available; prefer 2 GiB headroom')
    if cfg['emnist_enabled']:raise ValueError('This preparation is MNIST-only')
    with E0Reader(args.e0_input) as store:
        registry,_,_=e0_bundle(store)
        sources={s.id:s for s in p.load_mnist_train(args.mnist_root,registry)}
        identity=source_identity(cfg,args.mnist_root,store.provenance)
    audit=p.audit_sources(list(sources.values()))
    ancestor=args.output.resolve()
    while not ancestor.exists():ancestor=ancestor.parent
    if shutil.disk_usage(ancestor).free<2*1024**3:raise OSError('Require 2 GiB free before generation')
    if not args.generate:
        print(json.dumps({'preflight':'PASS','requested':len(list(plan(cfg,args.divisor))),'source_audit':audit,'identity':identity,'generation':'NOT RUN'}));return
    # Không tạo model, không train và không đọc real/synthetic test để tuning.
    print(json.dumps(run(sources,cfg,args.output,identity,divisor=args.divisor,resume=args.resume,stop_after=args.stop_after)))


if __name__=='__main__':main()
