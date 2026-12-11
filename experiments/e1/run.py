"""CLI E1: audit và pilot thật, chỉ đọc E0 train/val; không training CPU."""
import argparse
from collections import Counter, defaultdict
import io
import json
from pathlib import Path
import time
import zipfile

import numpy as np
from PIL import Image, ImageDraw

from .pipeline import (E0_DATASET_SHA, BASE_COMMIT, audit_sources, canonical_json, digest, file_hash,
                       generate, load_mnist_train, png_bytes, reconstruct)


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def geometry(image):
    y,x=np.where(image>.1)
    if not len(x):raise ValueError('Empty foreground')
    return [float(x.max()-x.min()+1),float(y.max()-y.min()+1),float(len(x)),float(x.mean()),float(y.mean())]


def summary(values):
    return dict(zip(['bbox_width','bbox_height','foreground_pixels','centroid_x','centroid_y'],
                    np.quantile(np.asarray(values),[.1,.5,.9],axis=0).T.tolist()))


def e0_bundle(path):
    from .inputs import E0Reader
    borrowed=isinstance(path,E0Reader)
    z=path if borrowed else E0Reader(path)
    try:
        if not z.verified:raise ValueError('Unverified E0 reader')
        registry=json.loads(z.read('source_split_registry.json'))
        lock=json.loads(z.read('dataset_lock.json'));rows={}
        for split in ['train','val']:
            raw=z.read(split+'.jsonl')
            if digest(raw)!=lock['manifest_hashes'][split]:raise ValueError('E0 Manifest hash')
            rows[split]=[json.loads(line) for line in raw.splitlines()]
            if len(rows[split])!={'train':32500,'val':3250}[split]:raise ValueError('E0 split count')
        return registry,rows,lock
    finally:
        if not borrowed:z.close()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--mnist-root',required=True,type=Path)
    parser.add_argument('--e0-zip',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--real-dev',type=Path)
    parser.add_argument('--divisor',type=int,default=500)
    parser.add_argument('--config',type=Path,default=Path(__file__).with_name('config.json'))
    parser.add_argument('--skip-e0-pixel-audit',action='store_true')
    args=parser.parse_args()
    execute(args)


def execute(args,store=None):
    from .inputs import E0Reader,mnist_source_hashes
    owned=store is None
    store=E0Reader(args.e0_zip) if owned else store
    try:
        return _execute(args,store,mnist_source_hashes)
    finally:
        if owned:store.close()


def _execute(args,store,mnist_source_hashes):
    args.output.mkdir(parents=True,exist_ok=False);started=time.perf_counter()
    import torch
    torch.set_num_threads(1)
    cfg=json.loads(args.config.read_text())
    if cfg['emnist_enabled']:raise ValueError('MNIST pilot only')
    registry,e0rows,lock=e0_bundle(store)
    sources=load_mnist_train(args.mnist_root,registry);lookup={s.id:s for s in sources}
    source_report=audit_sources(sources);write(args.output/'source_audit.json',source_report)
    geometry_rows=defaultdict(list);read_members=[]
    if not args.skip_e0_pixel_audit and store.geometry_rows is not None:
        geometry_rows.update(store.geometry_rows)
        read_members=[r['image_path'] for split in ['train','val'] for r in e0rows[split]]
    elif not args.skip_e0_pixel_audit:
        with __import__('contextlib').nullcontext(store) as z:
            for split in ['train','val']:
                for row in e0rows[split]:
                    name=row['image_path']
                    if not name.startswith('images/') or '..' in Path(name).parts:raise ValueError('Unsafe E0 path')
                    raw=z.read(name);read_members.append(name)
                    if digest(raw)!=lock['file_sha256'][name]:raise ValueError('E0 PNG hash')
                    with Image.open(io.BytesIO(raw)) as im:
                        if im.mode!='L' or im.size!=(36,36):raise ValueError('E0 image contract')
                        array=np.asarray(im,np.float32)/255
                    labels=row['labels'];group='single' if len(labels)==1 else ('repeated' if labels[0]==labels[1] else 'different')
                    geometry_rows[split+'/'+group].append(geometry(array))
    if args.real_dev:
        from overlap_digits.preprocessing import preprocess_image
        from .evaluate_real import locked_real_dev
        realrows,real_cfg=locked_real_dev(args.real_dev)
        for row in realrows:
            path=(args.real_dev/row['image_path']).resolve()
            if not path.is_relative_to(args.real_dev.resolve()) or path.parent.name not in {'qa','ph'}:raise ValueError('Non-dev real source blocked')
            tensor=preprocess_image(path,real_cfg).numpy()[0];labels=row['labels']
            group='single' if len(labels)==1 else ('repeated' if labels[0]==labels[1] else 'different')
            geometry_rows['real-dev/'+group].append(geometry(tensor))
    write(args.output/'geometry_audit.json',{k:{'N':len(v),'p10_p50_p90':summary(v)} for k,v in geometry_rows.items()})
    generation_start=time.perf_counter()
    rows,images,report=generate(lookup,cfg,divisor=args.divisor)
    generation_seconds=time.perf_counter()-generation_start
    (args.output/'images').mkdir()
    for row,image in zip(rows,images):
        (args.output/row['image_path']).write_bytes(png_bytes(image))
        if not np.array_equal(reconstruct(row,lookup,cfg),image):raise ValueError('Replay pixels')
    manifest=b''.join(canonical_json(row)+b'\n' for row in rows)
    (args.output/'manifest.jsonl').write_bytes(manifest);write(args.output/'config.json',cfg)
    write(args.output/'source_registry.json',registry)
    for row,image in zip(rows,images):
        labels=row['labels'];g='single' if len(labels)==1 else ('repeated' if labels[0]==labels[1] else 'different')
        geometry_rows['e1-pilot/'+g].append(geometry(image.astype(np.float32)/255))
    write(args.output/'geometry_before_after.json',{k:{'N':len(v),'p10_p50_p90':summary(v)} for k,v in geometry_rows.items()})
    displayed=[];perclass=Counter()
    for row,image in zip(rows,images):
        if perclass[row['class_id']]<4:displayed.append((row,image));perclass[row['class_id']]+=1
    sheet=Image.new('RGB',(12*100,((len(displayed)+11)//12)*62),'white');draw=ImageDraw.Draw(sheet)
    for i,(row,image) in enumerate(displayed):
        x,y=i%12*100,i//12*62;sheet.paste(Image.fromarray(image).resize((45,45)),(x,y))
        draw.text((x+46,y+2),str(row['labels']),fill='black');draw.text((x,y+46),str(row['overlap_bin']),fill='black')
    sheet.save(args.output/'montage.png')
    report.update(class_counts=dict(Counter(r['class_id'] for r in rows)),
                  overlap_counts=dict(Counter(r['overlap_bin'] or 'single' for r in rows)),
                  source_counts=dict(Counter(d for r in rows for d in r['source_datasets'])),
                  augmented_counts=dict(Counter(str(r['augmented']) for r in rows)),
                  replay_verified=len(rows),manifest_sha256=digest(manifest),
                  e0_val_manifest_sha256=lock['manifest_hashes']['val'],e0_val_unchanged=True,
                  e0_pngs_verified=len(read_members),test_pixels_read=0,real_dev_read=100 if args.real_dev else 0,
                  seconds=time.perf_counter()-started,generation_seconds=generation_seconds,
                  montage_samples=len(displayed),training='NOT RUN',human_qa='PENDING',
                  numeric_backend=__import__('experiments.e1.numeric',fromlist=['BACKEND']).BACKEND,
                  environment={'python':__import__('sys').version,'numpy':np.__version__,'torch':torch.__version__,'pillow':Image.__version__},
                  raw_source_hashes=mnist_source_hashes(args.mnist_root),
                  base_code_commit=BASE_COMMIT,e1_source_hashes={p.name:file_hash(p) for p in Path(__file__).parent.glob('*.py')},
                  config_sha256=digest(canonical_json(cfg)),e0_input_provenance=store.provenance,
                  e0_zip_sha256=store.provenance['archive_sha256'],
                  e0_original_zip_sha256_verified=store.provenance['original_zip_sha256']=='PASS',
                  e0_archive_kind=store.provenance['format'])
    write(args.output/'report.json',report)
    write(args.output/'hashes.json',{p.relative_to(args.output).as_posix():file_hash(p) for p in sorted(args.output.rglob('*')) if p.is_file()})
    print(json.dumps({k:report[k] for k in ['status','requested','produced','replay_verified','seconds','failures']}))
    if report['status']!='PASS':raise RuntimeError('Pilot data gates incomplete')
    return report


if __name__=='__main__':main()
