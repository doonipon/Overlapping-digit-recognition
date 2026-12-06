"""Chỉ verify pilot và benchmark một T4; không có chế độ train hoặc checkpoint."""
import argparse
import json
import math
import platform
from pathlib import Path
import sys
import time

import numpy as np
import torch

from overlap_digits.models import CapsNet,capsule_lengths
from overlap_digits.losses import MarginLoss
from .pipeline import canonical_json,digest,file_hash,load_mnist_train,reconstruct
from .run import e0_bundle,write
from .train import cuda_preflight,seed_all,PngData,loader


def memory_snapshot():
    """Linux process RSS/HWM từ kernel; không giả số đo khi platform khác."""
    path=Path('/proc/self/status')
    if not path.is_file():return {'rss_mib':None,'peak_rss_mib':None,'method':'NOT AVAILABLE on this platform'}
    values={line.split(':',1)[0]:line.split(':',1)[1].strip() for line in path.read_text().splitlines() if ':' in line}
    return {'rss_mib':float(values['VmRSS'].split()[0])/1024,
            'peak_rss_mib':float(values['VmHWM'].split()[0])/1024,'method':'/proc/self/status, process lifetime HWM'}


def verify_pilot(data,mnist_root,e0_zip,*,registry_file=None):
    """Tái tạo pixel từ MNIST train thật, chỉ chấp nhận pilot đúng 240 mẫu."""
    data=Path(data);cfg=json.loads((data/'config.json').read_text());report=json.loads((data/'report.json').read_text())
    if cfg!=json.loads(Path(__file__).with_name('config.json').read_text()):raise ValueError('Benchmark config differs from reviewed config')
    raw=(data/'manifest.jsonl').read_bytes();rows=[json.loads(line) for line in raw.splitlines()]
    if len(rows)!=240 or report['status']!='PASS' or report['failures']:raise ValueError('Only PASS pilot of 240 samples permitted')
    if digest(raw)!=report['manifest_sha256'] or digest(canonical_json(cfg))!=report['config_sha256']:raise ValueError('Pilot Manifest/config hash')
    if cfg['emnist_enabled']:raise ValueError('MNIST-only benchmark')
    counts={i:sum(r['class_id']==i for r in rows) for i in range(65)}
    if any(counts[i]!=(2 if i<10 else 4) for i in counts):raise ValueError('Pilot class quotas')
    ids=[r['sample_id'] for r in rows];paths=[r['image_path'] for r in rows]
    if len(set(ids))!=240 or len(set(paths))!=240:raise ValueError('Duplicate pilot sample/path')
    if registry_file is None:registry,_,_=e0_bundle(e0_zip)
    else:
        from .inputs import locked_registry
        registry=locked_registry(registry_file)
    sources={s.id:s for s in load_mnist_train(mnist_root,registry)}
    allowed=set(registry['train'])-set(report['source_audit']['excluded_train_ids'])
    replay_hashes={}
    for row in rows:
        if row['split']!='train' or not set(row['source_ids'])<=allowed:raise ValueError('Pilot source leakage')
        path=(data/row['image_path']).resolve()
        if not path.is_relative_to(data.resolve()) or file_hash(path)!=row['png_sha256']:raise ValueError('Pilot image path/hash')
        replay=reconstruct(row,sources,cfg,reference_png=path.read_bytes())
        replay_hashes[row['sample_id']]=digest(replay.tobytes())
    if {p.relative_to(data).as_posix() for p in (data/'images').glob('*.png')}!=set(paths):raise ValueError('Extra/missing pilot PNG')
    for name,wanted in json.loads((data/'hashes.json').read_text()).items():
        path=(data/name).resolve()
        if not path.is_relative_to(data.resolve()) or file_hash(path)!=wanted:raise ValueError('Pilot output hash index')
    return cfg,rows,{'status':'PASS','samples':240,'reconstructed':240,'manifest_sha256':digest(raw),
                    'config_sha256':digest(canonical_json(cfg)),'test_images_read':0,'real_dev_read':0,
                    'PNG_checksums_verified':len(rows),'pixel_replay_exact':len(rows),'pixel_SHA256':replay_hashes,
                    'numeric_backend':__import__('experiments.e1.numeric',fromlist=['BACKEND']).BACKEND,
                    'comparison':'original PNG SHA256 + exact regenerated uint8 bytes and pixel SHA256; no tolerance',
                    'human_qa':'PENDING; benchmark is not approval'}


def verify_cpu_evidence(session):
    from .execution import verify_completed_session
    from .inputs import E0_LOCK_SHA,locked_registry
    session=Path(session);receipt=verify_completed_session(session)
    if receipt.get('mode')!='pilot' or receipt.get('gpu_benchmark')!='NOT RUN':raise ValueError('Expected completed CPU pilot receipt')
    report=json.loads((session/'cpu/receipt.json').read_text())
    if report.get('status')!='PASS' or report.get('repacked_files')!=0:raise ValueError('CPU input verification incomplete')
    e0=report.get('E0',{})
    if e0.get('payload_sha256')!='PASS' or e0.get('files')!=39007 or e0.get('dataset_lock_sha256')!=E0_LOCK_SHA:raise ValueError('CPU E0 provenance mismatch')
    manifest=session/'code/source_manifest.json'
    current=Path(__file__).resolve().parents[2]/'source_manifest.json'
    legacy='f5a98ea4bf4de1039a9f86e53bda6c501af80b8d185406ef4f92f87516381eda'
    if not current.is_file() or file_hash(manifest) not in (file_hash(current),legacy):raise ValueError('CPU/GPU source version differs')
    # Legacy migration is one independently pinned release, not a general bypass.
    # All legacy source payloads remain mandatory; only runtime caches are optional.
    for name,wanted in json.loads(manifest.read_text())['files'].items():
        path=(session/'code'/name).resolve()
        if not path.is_relative_to((session/'code').resolve()) or file_hash(path)!=wanted:raise ValueError('CPU source payload changed')
    locked_registry(session/'cpu/pilot/source_registry.json')
    return session/'cpu/pilot'


def estimates(measured,batch_size):
    if not measured or batch_size<=0:raise ValueError('Nonempty measured steps and positive batch required')
    fields=['data_load_seconds','h2d_seconds','forward_loss_seconds','backward_seconds','optimizer_seconds','end_to_end_seconds']
    medians={key:float(np.median([row[key] for row in measured])) for key in fields}
    epoch=medians['end_to_end_seconds']*math.ceil(120000/batch_size)
    return {'median':medians,'estimated_train_only_epoch_120000_seconds':epoch,
            'estimated_train_only_20_epochs_seconds':20*epoch,
            'limitations':'Pilot extrapolation, not full run; excludes validation/checkpoint/generation and quota overhead; timing includes synchronization/finite checks'}


def check_forward(scores,value,batch):
    if scores.shape!=(batch,65) or not torch.isfinite(scores).all() or not torch.isfinite(value):raise FloatingPointError('Nonfinite/invalid forward')


def check_gradients(model):
    gradients=[p.grad for p in model.parameters() if p.requires_grad]
    if not gradients or any(g is None or not torch.isfinite(g).all() for g in gradients):raise FloatingPointError('Missing/nonfinite gradient')
    if not any(torch.count_nonzero(g)>0 for g in gradients):raise FloatingPointError('All gradients zero')


def run_benchmark(data,cfg,rows,*,warmup=2,measured=10,budget_seconds=600):
    if (warmup,measured)!=(2,10) or budget_seconds<=0:raise ValueError('Fixed 2 warmup + 10 measured benchmark only')
    environment=cuda_preflight()
    if torch.cuda.device_count()!=1:raise RuntimeError('Expose CUDA_VISIBLE_DEVICES=0 before starting Python; benchmark one device only')
    if torch.cuda.mem_get_info(0)[0]<2*1024**3:raise MemoryError('Require 2 GiB free VRAM headroom; no batch/config fallback')
    environment.update(python=sys.version,platform=platform.platform(),torch=torch.__version__,cuda=torch.version.cuda,
                       cpu_threads=1,precision='FP32',warmup_steps=warmup,measured_steps=measured,
                       model='fresh CapsNet, seed 42; no E0 weights loaded',training='NOT RUN: benchmark optimizer steps only')
    torch.set_num_threads(1);seed_all(cfg['model_seed']);snapshots={'imports_loaded':memory_snapshot()}
    model=CapsNet().to('cuda:0');loss_fn=MarginLoss();cls={'Adam':torch.optim.Adam,'AdamW':torch.optim.AdamW}[cfg['optimizer']]
    optimizer=cls(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay']);model.train()
    snapshots['model_optimizer_loaded']=memory_snapshot();torch.cuda.reset_peak_memory_stats(0)
    dataset=PngData(rows,root=Path(data));batches=iter(loader(dataset,cfg,shuffle=True))
    samples=[];deadline=time.perf_counter()+budget_seconds
    def timed(function):
        torch.cuda.synchronize(0);started=time.perf_counter();value=function();torch.cuda.synchronize(0)
        return value,time.perf_counter()-started
    try:
        for step in range(warmup+measured):
            if time.perf_counter()>=deadline:raise TimeoutError('Benchmark 600-second budget reached; no full training fallback')
            started=time.perf_counter();images,labels=next(batches);load_seconds=time.perf_counter()-started
            (images,labels),h2d=timed(lambda:(images.to('cuda:0'),labels.to('cuda:0')))
            optimizer.zero_grad(set_to_none=True)
            def forward():
                scores=capsule_lengths(model(images))
                if scores.shape!=(len(labels),65):raise ValueError('CapsNet output contract')
                return scores,loss_fn(scores,labels)
            (scores,value),forward_time=timed(forward)
            check_forward(scores,value,len(labels))
            _,backward=timed(value.backward)
            check_gradients(model)
            candidate=next((p for p in model.parameters() if p.grad is not None and torch.count_nonzero(p.grad)>0),None)
            if candidate is None:raise FloatingPointError('All gradients zero')
            before=candidate.detach().clone()
            _,optimizer_time=timed(optimizer.step)
            changed=not torch.equal(before,candidate.detach())
            if not changed:raise FloatingPointError('Optimizer did not change sampled parameter tensor')
            if any(not torch.isfinite(p).all() for p in model.parameters()):raise FloatingPointError('Nonfinite optimizer output')
            torch.cuda.synchronize(0)
            record={'step':step,'warmup':step<warmup,'batch_size':len(labels),'loss':float(value.detach()),
                    'optimizer_changed_parameter':changed,'finite_gradients':True,
                    'data_load_seconds':load_seconds,'h2d_seconds':h2d,'forward_loss_seconds':forward_time,
                    'backward_seconds':backward,'optimizer_seconds':optimizer_time,'end_to_end_seconds':time.perf_counter()-started}
            samples.append(record)
            if step==warmup-1:snapshots['after_warmup']=memory_snapshot()
        snapshots['after_measurement']=memory_snapshot()
        free,total=torch.cuda.mem_get_info(0)
        environment.update(memory=snapshots,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(0),
                           peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(0),cuda_free_bytes=free,cuda_total_bytes=total)
        return {'status':'PASS','environment':environment,'steps':samples,'forecast':estimates(samples[warmup:],cfg['batch_size']),
                'checkpoint_written':False,'accuracy':'NOT MEASURED','human_qa':'PENDING'}
    finally:dataset.close()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--data',required=True,type=Path)
    parser.add_argument('--mnist-root',required=True,type=Path);parser.add_argument('--e0-zip',type=Path)
    parser.add_argument('--cpu-evidence',type=Path)
    parser.add_argument('--output',required=True,type=Path);parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args()
    if not args.verify_only:cuda_preflight()  # Không chạy lại CPU gates rồi ngầm benchmark CPU.
    if args.cpu_evidence:
        expected=verify_cpu_evidence(args.cpu_evidence)
        if args.data.resolve()!=expected.resolve():raise ValueError('Pilot not bound to CPU evidence')
        cfg,rows,verification=verify_pilot(args.data,args.mnist_root,None,registry_file=args.data/'source_registry.json')
        from .execution import runtime_cache
        cpu_source=file_hash(args.cpu_evidence/'code/source_manifest.json')
        replay_source=file_hash(Path(__file__).resolve().parents[2]/'source_manifest.json')
        index=json.loads((args.cpu_evidence/'session_hashes.json').read_text())
        verification.update(cpu_source_manifest_sha256=cpu_source,replay_source_manifest_sha256=replay_source,
            source_compatibility='exact-source' if cpu_source==replay_source else 'explicitly-pinned legacy CPU release; reference arithmetic replay',
            optional_runtime_cache_entries=[name for name in index if runtime_cache(name)])
    else:
        if args.e0_zip is None:raise ValueError('Provide original E0 input or verified CPU evidence')
        cfg,rows,verification=verify_pilot(args.data,args.mnist_root,args.e0_zip)
    args.output.mkdir(parents=True,exist_ok=False)
    write(args.output/'pilot_verification.json',verification)
    if args.verify_only:print('PILOT VERIFY PASS; GPU BENCHMARK NOT RUN');return
    report=run_benchmark(args.data,cfg,rows)
    report.update(run_id=args.output.name,verification=verification,source_sha256=file_hash(Path(__file__)))
    write(args.output/'gpu_benchmark.json',report)
    write(args.output/'hashes.json',{p.name:file_hash(p) for p in args.output.iterdir() if p.is_file()})
    print('T4 BENCHMARK PASS; no epoch training, checkpoint, test evaluation or human approval')


if __name__=='__main__':main()
