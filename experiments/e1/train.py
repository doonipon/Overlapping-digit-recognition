"""Orchestration E1 một GPU; dùng nguyên engine/loss/model/checkpoint P04."""
import argparse
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import io
import json
import math
from pathlib import Path
from pathlib import PurePosixPath
import random
import time
import zipfile
import hashlib

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler, SequentialSampler

from overlap_digits.models import CapsNet, capsule_lengths
from overlap_digits.losses import MarginLoss
from overlap_digits.labels import decode_class_id, encode_labels
from overlap_digits.metrics import all_label_accuracy, digit_count_accuracy
from overlap_digits.training.engine import train_one_epoch
from overlap_digits.training.checkpoint import create_checkpoint, save_epoch_checkpoints, load_checkpoint
from overlap_digits.inference import P04_PREPROCESSING
from .pipeline import MAPPING, BASE_COMMIT, canonical_json, digest, file_hash
from .run import e0_bundle, write


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():
        with torch.cuda.device(0):torch.cuda.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False


def capture_state(scheduler, bad_epochs):
    npstate=np.random.get_state()
    return {'scheduler':scheduler.state_dict() if scheduler else None,'bad_epochs':bad_epochs,
            'python_rng':random.getstate(),'torch_rng':torch.get_rng_state(),
            'numpy_rng':[npstate[0],torch.tensor(npstate[1].astype(np.int64)),int(npstate[2]),int(npstate[3]),float(npstate[4])],
            'cuda_rng':[torch.cuda.get_rng_state(0)] if torch.cuda.is_available() else []}


def restore_state(state, scheduler):
    if (state['scheduler'] is None)!=(scheduler is None):raise ValueError('Scheduler mismatch')
    if scheduler:scheduler.load_state_dict(state['scheduler'])
    random.setstate(state['python_rng']);torch.set_rng_state(state['torch_rng'].cpu())
    name,keys,pos,has_gauss,cached=state['numpy_rng']
    np.random.set_state((name,keys.cpu().numpy().astype(np.uint32),pos,has_gauss,cached))
    if state['cuda_rng']:
        if not torch.cuda.is_available() or len(state['cuda_rng'])!=1:raise ValueError('CUDA RNG device mismatch')
        torch.cuda.set_rng_state(state['cuda_rng'][0].cpu(),device=0)
    return state['bad_epochs']


def cuda_preflight():
    if not torch.cuda.is_available():raise RuntimeError('BLOCKED: no CUDA; CPU training prohibited')
    name=torch.cuda.get_device_name(0)
    if 'T4' not in name:raise RuntimeError('T4 benchmark required first; no automatic device/config substitution')
    return {'device':name,'gpu_count':torch.cuda.device_count(),'used_devices':[0],'DDP':'NOT IMPLEMENTED / NOT RUN'}


class PngData(Dataset):
    def __init__(self, rows, root=None, zip_path=None):
        self.rows=rows;self.root=root;self.zip_path=zip_path;self._archive=None
    def close(self):
        if self._archive is not None:self._archive.close();self._archive=None
    def __del__(self):
        if getattr(self,'_archive',None) is not None:self._archive.close()
    def __getstate__(self):
        # ZIP handles are process-local; each DataLoader worker opens its own.
        state=self.__dict__.copy();state['_archive']=None;return state
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):
        row=self.rows[index];name=row['image_path']
        if not isinstance(name,str) or Path(name).is_absolute() or '..' in Path(name).parts:raise ValueError('Unsafe image path')
        if self.zip_path:
            # DataLoader num_workers=0: một handle/central directory, không parse 39000 entry mỗi ảnh.
            if self._archive is None:self._archive=zipfile.ZipFile(self.zip_path)
            raw=self._archive.read(name)
        else:raw=(self.root/name).read_bytes()
        if row.get('png_sha256') and digest(raw)!=row['png_sha256']:raise ValueError('Training PNG changed')
        with Image.open(io.BytesIO(raw)) as im:
            if im.mode!='L' or im.size!=(36,36):raise ValueError('Image contract')
            array=np.array(im,dtype=np.float32)/255
        return torch.from_numpy(array[None]),row['class_id']


def e0_validation_data(rows, source):
    """Use the pinned E0 ZIP when present, otherwise a verified extracted tree."""
    path=Path(source)
    if path.is_symlink():raise ValueError('Linked E0 validation source refused')
    if path.is_dir():return PngData(rows,root=path)
    if path.is_file():return PngData(rows,zip_path=path)
    raise FileNotFoundError('E0 validation source is neither a file nor a directory')


def _read_locked_e0_validation(source, expected_lock_sha, expected_count=3250):
    """Đọc lock và val Manifest E0; không quét payload E0 hay test split."""
    path=Path(source)
    if path.is_symlink() or not path.exists():raise ValueError('E0 input path missing or linked')
    if path.is_dir():
        lock_path=path/'dataset_lock.json';manifest_path=path/'val.jsonl'
        if lock_path.is_symlink() or manifest_path.is_symlink():raise ValueError('Linked E0 metadata refused')
        lock_raw=lock_path.read_bytes();manifest_raw=manifest_path.read_bytes()
        input_mode='extracted_directory'
    elif path.is_file():
        with zipfile.ZipFile(path) as archive:
            names=archive.namelist()
            if names.count('dataset_lock.json')!=1 or names.count('val.jsonl')!=1:
                raise ValueError('E0 source must contain one lock and one validation Manifest')
            lock_raw=archive.read('dataset_lock.json');manifest_raw=archive.read('val.jsonl')
        input_mode='archive_members_only'
    else:raise ValueError('E0 input must be a directory or archive')
    if digest(lock_raw)!=expected_lock_sha:raise ValueError('E0 accepted lock SHA mismatch')
    lock=json.loads(lock_raw)
    expected_manifest=lock.get('manifest_hashes',{}).get('val')
    if not isinstance(expected_manifest,str) or digest(manifest_raw)!=expected_manifest:
        raise ValueError('E0 validation Manifest SHA mismatch')
    locked_files=lock.get('file_sha256')
    if not isinstance(locked_files,dict):raise ValueError('E0 dataset lock has no file_sha256 map')
    rows=[]
    sample_ids=set()
    for line_number,line in enumerate(manifest_raw.splitlines(),1):
        row=json.loads(line)
        if not isinstance(row,dict):raise ValueError(f'Invalid E0 validation row {line_number}')
        name=row.get('image_path');labels=row.get('labels');class_id=row.get('class_id')
        if row.get('split')!='val' or type(class_id) is not int or not 0<=class_id<65:
            raise ValueError(f'Invalid E0 validation row {line_number}')
        if type(labels) is not list or encode_labels(labels)!=class_id:
            raise ValueError(f'E0 validation labels/class mismatch at row {line_number}')
        relative=PurePosixPath(name) if isinstance(name,str) else PurePosixPath('/')
        if (relative.is_absolute() or '..' in relative.parts or not relative.parts or
                relative.parts[0]!='images' or '\\' in name or relative.as_posix()!=name):
            raise ValueError(f'Unsafe E0 validation image path at row {line_number}')
        sample_id=row.get('sample_id')
        if not isinstance(sample_id,str) or not sample_id or sample_id in sample_ids:
            raise ValueError(f'Invalid or duplicate E0 validation sample_id at row {line_number}')
        sample_ids.add(sample_id)
        image_hash=locked_files.get(name)
        if not isinstance(image_hash,str) or len(image_hash)!=64 or any(c not in '0123456789abcdef' for c in image_hash):
            raise ValueError(f'Invalid E0 locked image hash at row {line_number}')
        # E0's val.jsonl schema does not carry png_sha256. Enrich only the
        # in-memory training row from the pinned dataset lock so PngData can
        # still verify the exact image bytes when each validation sample loads.
        manifest_hash=row.get('png_sha256')
        if manifest_hash is not None and manifest_hash!=image_hash:
            raise ValueError(f'E0 validation image hash conflicts with dataset lock at row {line_number}')
        row['png_sha256']=image_hash
        rows.append(row)
    if len(rows)!=expected_count:raise ValueError('E0 validation Manifest row count mismatch')
    return rows,{'e0_input_mode':input_mode,'e0_lock_sha256':'PASS on Kaggle','e0_val_manifest_sha256':'PASS on Kaggle',
                 'e0_full_payload_reaudit':'NOT RUN; prior Windows acceptance reused',
                 'e0_original_zip_sha256':'NOT VERIFIED on Kaggle'}


def _read_accepted_e1_manifest(path, expected_sha, expected_count=120000):
    """Hash and parse only the pinned Manifest required to construct the trainer."""
    rows=[];hasher=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for line_number,raw in enumerate(stream,1):
            hasher.update(raw);row=json.loads(raw.decode('utf-8'))
            class_id=row.get('class_id');image_name=row.get('image_path');image_hash=row.get('png_sha256')
            labels=row.get('labels')
            if row.get('split')!='train' or type(class_id) is not int or not 0<=class_id<65:
                raise ValueError(f'Invalid accepted E1 training Manifest row {line_number}')
            if type(labels) is not list or encode_labels(labels)!=class_id:
                raise ValueError(f'Accepted E1 labels/class mismatch at row {line_number}')
            relative=PurePosixPath(image_name) if isinstance(image_name,str) else PurePosixPath('/')
            if relative.is_absolute() or '..' in relative.parts or not relative.parts or relative.parts[0]!='images' or not image_name.endswith('.png'):
                raise ValueError(f'Unsafe accepted E1 training image path at row {line_number}')
            if not isinstance(image_hash,str) or len(image_hash)!=64 or any(c not in '0123456789abcdef' for c in image_hash):
                raise ValueError(f'Invalid accepted E1 PNG hash at row {line_number}')
            rows.append(row)
    if hasher.hexdigest()!=expected_sha:raise ValueError('Accepted E1 Manifest SHA mismatch')
    if len(rows)!=expected_count:raise ValueError('Accepted E1 Manifest row count mismatch')
    return rows


def load_windows_accepted_training_inputs(data_dir, e0_source, approval_file, receipt_file, *, expected_e1_count=120000, expected_e0_val_count=3250):
    """Consume owner-approved Windows evidence without re-auditing every PNG/journal/quota on Kaggle."""
    from .kaggle_training import validate_windows_acceptance_receipt
    root=Path(data_dir)
    if root.is_symlink() or not root.is_dir():raise ValueError('E1 dataset root missing or linked')
    receipt_path=Path(receipt_file)
    receipt=validate_windows_acceptance_receipt(json.loads(receipt_path.read_text(encoding='utf-8')))
    expected=receipt['e1']['files_sha256']
    required=('config.json','run_identity.json','manifest.jsonl','report.json','state.json','hashes.json','sampling.jsonl','journal.sqlite3')
    for name in required:
        path=root/name
        if path.is_symlink() or not path.is_file():raise ValueError(f'Missing/linked accepted E1 metadata: {name}')
        if name not in ('manifest.jsonl','journal.sqlite3','sampling.jsonl') and file_hash(path)!=expected[name]:raise ValueError(f'Accepted E1 metadata SHA mismatch: {name}')
        # Journal/sampling only need to be mounted and readable here. Their full
        # Windows-verified hashes are recorded in the receipt; Kaggle does not re-audit them.
        if name in ('journal.sqlite3','sampling.jsonl'):
            with path.open('rb') as stream:stream.read(1)
    if not (root/'images').is_dir() or (root/'images').is_symlink():raise ValueError('Accepted E1 images directory missing or linked')
    config=json.loads((root/'config.json').read_text(encoding='utf-8'))
    identity=json.loads((root/'run_identity.json').read_text(encoding='utf-8'))
    report=json.loads((root/'report.json').read_text(encoding='utf-8'))
    state=json.loads((root/'state.json').read_text(encoding='utf-8'))
    stored_hashes=json.loads((root/'hashes.json').read_text(encoding='utf-8'))
    if stored_hashes!=receipt['e1']['recorded_payload_sha256']:
        raise ValueError('E1 hashes.json differs from Windows acceptance receipt')
    if report.get('status')!='PASS' or report.get('requested')!=expected_e1_count or report.get('produced')!=expected_e1_count or report.get('replay_verified')!=expected_e1_count or report.get('failures')!=[] or report.get('manifest_sha256')!=expected['manifest.jsonl']:
        raise ValueError('Pinned Windows E1 report does not record COMPLETE generation/replay')
    if state!={'committed':expected_e1_count,'report_sha256':expected['report.json'],'requested':expected_e1_count,'status':'COMPLETE'}:
        raise ValueError('Pinned Windows E1 state differs from acceptance receipt')
    if identity.get('requested')!=expected_e1_count or identity.get('identity',{}).get('config_sha256')!=expected['config.json'] or identity.get('identity',{}).get('E0',{}).get('dataset_lock_sha256')!=receipt['e0']['dataset_lock_sha256']:
        raise ValueError('Pinned Windows E1 identity is inconsistent')
    audit=report.get('source_audit',{})
    if audit.get('cross_split_groups')!=[] or audit.get('writer_disjoint_verified') is not False or audit.get('test_pixels_read') is not False:
        raise ValueError('Pinned Windows report source/test audit differs from accepted limitation')
    approval_path=Path(approval_file)
    if approval_path.is_symlink() or not approval_path.is_file() or file_hash(approval_path)!=receipt['approval']['sha256']:
        raise ValueError('Owner approval SHA mismatch')
    approval=json.loads(approval_path.read_text(encoding='utf-8'))
    if (approval.get('schema')!='e1-owner-training-approval-v1' or approval.get('manifest_sha256')!=expected['manifest.jsonl']
        or approval.get('config_sha256')!=expected['config.json'] or approval.get('run_identity_sha256')!=expected['run_identity.json']
        or approval.get('human_data_qa_pass') is not True or approval.get('mnist_writer_limitation_accepted') is not True
        or approval.get('human_qa_scope')!=receipt['approval']['human_qa_scope']
        or approval.get('writer_limitation',{}).get('writer_disjoint_verified') is not False):
        raise ValueError('Owner approval differs from accepted Windows evidence')
    rows=_read_accepted_e1_manifest(root/'manifest.jsonl',expected['manifest.jsonl'],expected_e1_count)
    first_image=PurePosixPath(rows[0]['image_path'])
    image_path=root.joinpath(*first_image.parts)
    if image_path.is_symlink() or not image_path.is_file():raise ValueError('First accepted training PNG is not mounted/readable')
    with image_path.open('rb') as stream:
        if not stream.read(8).startswith(b'\x89PNG\r\n\x1a\n'):raise ValueError('First accepted training image is not readable PNG data')
    val_rows,e0_provenance=_read_locked_e0_validation(e0_source,receipt['e0']['dataset_lock_sha256'],expected_e0_val_count)
    provenance={
        'mode':'WINDOWS_ACCEPTANCE_REUSED',
        'windows_acceptance_receipt_sha256':file_hash(receipt_path),
        'e1_manifest_sha256':'PASS on Kaggle; read once for training labels/paths',
        'e1_pngs_preflight_scanned':0,
        'e1_png_sha256_scope':'checked per sample when the trainer reads it; no up-front 120k PNG sweep',
        'e1_journal':'Windows integrity evidence reused; not opened or re-audited on Kaggle',
        'quota_and_full_human_qa':'Windows acceptance reused; not recomputed on Kaggle',
        **e0_provenance,
    }
    return config,report,rows,val_rows,provenance


def default_loader_workers():
    """Use a bounded number of Kaggle CPU workers, leaving one core for the runner."""
    return max(0,min(4,(os.cpu_count() or 1)-1))


def seed_epoch_sampler(generator,seed,epoch):
    """Reproduce the prior DataLoader seed stream while separating worker RNG."""
    generator.manual_seed(seed+epoch)
    # The former single generator first supplied DataLoader's base seed, then
    # RandomSampler consumed the remaining stream. Preserve that exact ordering.
    torch.empty((),dtype=torch.int64).random_(generator=generator)
    return generator


def loader(data,cfg,epoch=0,shuffle=False,*,num_workers=None,generator=None,persistent_workers=None):
    workers=default_loader_workers() if num_workers is None else num_workers
    if type(workers) is not int or workers<0 or workers>16:raise ValueError('Invalid DataLoader worker count')
    sample_generator=generator if generator is not None else seed_epoch_sampler(torch.Generator(),cfg['model_seed'],epoch)
    sampler=RandomSampler(data,generator=sample_generator) if shuffle else SequentialSampler(data)
    # Keep worker base-seed draws independent from the epoch sampler RNG.
    worker_generator=torch.Generator().manual_seed(cfg['model_seed']+epoch)
    if persistent_workers is None:persistent_workers=workers>0
    if type(persistent_workers) is not bool or (persistent_workers and workers==0):
        raise ValueError('persistent_workers requires a positive worker count')
    options={'batch_size':cfg['batch_size'],'sampler':sampler,'generator':worker_generator,
             'num_workers':workers,'pin_memory':torch.cuda.is_available(),
             'persistent_workers':persistent_workers}
    if workers:
        options['prefetch_factor']=2
        options['in_order']=True
    return DataLoader(data,**options)


def within_budget(batches, deadline):
    for batch in batches:
        if time.perf_counter()>=deadline:raise TimeoutError('E1 GPU budget reached; resume last completed epoch')
        yield batch


def report_progress(batches,phase,epoch,total_batches,*,print_fn=print,clock=time.perf_counter):
    """Log completed batches; elapsed time includes DataLoader wait and device work."""
    started=clock();completed=0
    try:
        for index,batch in enumerate(batches,1):
            yield batch
            completed=index
            if completed==1 or completed%100==0 or completed==total_batches:
                print_fn(f'E1_PROGRESS phase={phase} epoch={epoch} batches={completed}/{total_batches} elapsed_seconds={clock()-started:.1f}',flush=True)
    finally:
        print_fn(f'E1_PROGRESS_FINAL phase={phase} epoch={epoch} batches={completed}/{total_batches} elapsed_seconds={clock()-started:.1f}',flush=True)


def record_budget_stop(output,epoch):
    """Record an incomplete epoch, but fail if this run has no resumable checkpoint."""
    output=Path(output)
    write(output/'budget_stop.json',{'status':'STOPPED','incomplete_epoch':epoch,
         'resume':'last.pt only; incomplete epoch weights/optimizer state are not saved'})
    if not (output/'last.pt').is_file():
        raise RuntimeError('E1 budget expired before the first completed epoch; no last.pt checkpoint exists')


def benchmark_estimates(train_batch_seconds,val_batch_seconds,train_count,val_count,batch_size):
    if batch_size<=0 or not train_batch_seconds or not val_batch_seconds:
        raise ValueError('End-to-end benchmark timings are required')
    train_batches=math.ceil(train_count/batch_size);val_batches=math.ceil(val_count/batch_size)
    train_seconds=float(np.median(train_batch_seconds))*train_batches
    val_seconds=float(np.median(val_batch_seconds))*val_batches
    return {'estimated_train_only_seconds':train_seconds,'estimated_validation_seconds':val_seconds,
            'estimated_train_epoch_seconds':train_seconds+val_seconds,
            'training_batches_per_epoch':train_batches,'validation_batches_per_epoch':val_batches}


def metric_report(truth,pred,rows):
    if len(truth)!=len(pred) or len(rows)!=len(truth):raise ValueError('Metrics coverage mismatch')
    def score(indices):
        if not indices:return {'N':0,'all_label_accuracy':None,'digit_count_accuracy':None}
        t=[truth[i] for i in indices];p=[pred[i] for i in indices]
        return {'N':len(t),'all_label_accuracy':all_label_accuracy(t,p),'digit_count_accuracy':digit_count_accuracy(t,p)}
    groups={key:[] for key in ['single','different','repeated']+[f'class/{i}' for i in range(65)]}
    for i,row in enumerate(rows):
        labels=decode_class_id(truth[i]);group='single' if len(labels)==1 else ('repeated' if labels[0]==labels[1] else 'different')
        for key in [group,'class/'+str(truth[i])]+(['overlap/'+row['overlap_bin']] if row.get('overlap_bin') else []):groups.setdefault(key,[]).append(i)
    confusion=np.zeros((65,65),int);count=np.zeros((2,2),int)
    for t,p in zip(truth,pred):confusion[t,p]+=1;count[len(decode_class_id(t))-1,len(decode_class_id(p))-1]+=1
    return {'overall':score(list(range(len(rows)))),'groups':{k:score(v) for k,v in groups.items()},
            'confusion_65':confusion.tolist(),'confusion_digit_count':count.tolist()}


def evaluate(model,data,cfg,device,deadline=float('inf'),batches=None):
    model.eval();truth=[];pred=[];durations=[]
    def sync():
        if str(device).startswith('cuda'):torch.cuda.synchronize()
    with torch.inference_mode():
        for images,labels in (loader(data,cfg) if batches is None else batches):
            if time.perf_counter()>=deadline:raise TimeoutError('E1 budget reached during validation')
            images=images.to(device);sync();start=time.perf_counter()
            scores=capsule_lengths(model(images));sync()
            if scores.shape!=(len(labels),65) or not torch.isfinite(scores).all():raise FloatingPointError('Nonfinite/invalid evaluation')
            durations.append(time.perf_counter()-start);truth.extend(labels.tolist());pred.extend(scores.argmax(1).cpu().tolist())
    report=metric_report(truth,pred,data.rows);report['median_batch_seconds']=float(np.median(durations))
    return report,truth,pred


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--data',required=True,type=Path)
    parser.add_argument('--e0-zip',required=True,type=Path,help='Pinned original E0 ZIP or fully verified extracted directory');parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--resume',type=Path);parser.add_argument('--train',action='store_true')
    parser.add_argument('--approval',type=Path);parser.add_argument('--windows-acceptance-evidence',type=Path,
        help='Reuse the source-bundled, owner-authorized Windows acceptance receipt instead of re-running the full 120k audit')
    args=parser.parse_args()
    environment=cuda_preflight()  # Trước cả model/optimizer; không âm thầm training CPU.
    if args.windows_acceptance_evidence:
        if not args.approval:raise ValueError('Owner data QA approval required before training')
        cfg,report,rows,val_rows,data_provenance=load_windows_accepted_training_inputs(
            args.data,args.e0_zip,args.approval,args.windows_acceptance_evidence)
        environment['data_provenance']=data_provenance
        dataset_hash=report['manifest_sha256']
    else:
        # Preserve the original strict audit path for all existing callers.
        cfg=json.loads((args.data/'config.json').read_text());report=json.loads((args.data/'report.json').read_text())
        if report['status']!='PASS' or report['failures']:raise ValueError('Dataset gates failed')
        manifest=(args.data/'manifest.jsonl').read_bytes()
        if digest(manifest)!=report['manifest_sha256']:raise ValueError('Manifest changed')
        rows=[json.loads(x) for x in manifest.splitlines()]
        registry,e0rows,lock=e0_bundle(args.e0_zip)
        allowed=set(registry['train'])-set(report['source_audit']['excluded_train_ids'])
        if any(r['split']!='train' or not set(r['source_ids'])<=allowed for r in rows):raise ValueError('Source leakage')
        val_rows=e0rows['val'];dataset_hash=digest(manifest)
        data_provenance={'mode':'FULL_AUDIT','e1_full_dataset_audit':'PASS','e0_original_zip_or_full_payload_audit':'PASS'}
        if args.train:
            approval=json.loads(args.approval.read_text()) if args.approval else None
            if approval is None or approval.get('manifest_sha256')!=dataset_hash or approval.get('human_data_qa_pass') is not True or approval.get('mnist_writer_limitation_accepted') is not True:
                raise ValueError('Missing dataset-bound QA / writer limitation acceptance')
    if args.resume:
        if args.resume.resolve()!=(args.output/'last.pt').resolve() or not args.output.is_dir():raise ValueError('Resume only own last.pt')
    else:args.output.mkdir(parents=True,exist_ok=False)
    train=PngData(rows,root=args.data);val=e0_validation_data(val_rows,args.e0_zip)
    seed_all(cfg['model_seed']);device='cuda:0';model=CapsNet().to(device);loss=MarginLoss()
    optimizer_cls={'Adam':torch.optim.Adam,'AdamW':torch.optim.AdamW}.get(cfg['optimizer'])
    if optimizer_cls is None:raise ValueError('Unsupported optimizer')
    optimizer=optimizer_cls(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    if cfg['scheduler'] not in ['none','plateau']:raise ValueError('Unknown scheduler')
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',factor=.5,patience=2) if cfg['scheduler']=='plateau' else None
    config_hash=digest(canonical_json(cfg))
    run_id=args.output.name
    metadata=dict(config=cfg,preprocessing=dict(P04_PREPROCESSING),input_size=[1,36,36],
                  dataset_version=cfg['experiment'],manifest_hash=dataset_hash,class_mapping_version=MAPPING)
    code_hash=digest(b''.join(p.read_bytes() for p in sorted(Path(__file__).parent.glob('*.py'))))
    expected={**metadata,'run_id':run_id,'seed':cfg['model_seed'],'code_commit':BASE_COMMIT}
    start_epoch=1;best=-1.;bad=0;history=[];best_epoch=None
    if args.resume:
        cp=load_checkpoint(args.resume,model=model,optimizer=optimizer,device='cpu',expected_metadata=expected)
        if cp['e1_state']['config_hash']!=config_hash:raise ValueError('Resume config mismatch')
        if cp['e1_state']['source_tree_sha256']!=code_hash:raise ValueError('Resume E1 source changed')
        best_path=args.output/'best.pt'
        if not best_path.is_file():raise ValueError('Resume requires matching best.pt; do not replace prior best with last')
        best_cp=torch.load(best_path,map_location='cpu',weights_only=True)
        if any(best_cp[k]!=v for k,v in expected.items()):raise ValueError('Best checkpoint metadata mismatch')
        if best_cp['epoch']!=cp['best_epoch']:raise ValueError('Best checkpoint epoch mismatch')
        bad=restore_state(cp['e1_state'],scheduler);history=cp['history'];best=cp['best_val_all_label_accuracy'];best_epoch=cp['best_epoch'];start_epoch=cp['epoch']+1
    else:
        train_times=[];train_wait=[];train_compute=[];val_times=[];val_wait=[]
        benchmark_started=time.perf_counter();torch.cuda.reset_peak_memory_stats()
        benchmark_train=loader(train,cfg,shuffle=True,num_workers=default_loader_workers(),persistent_workers=False)
        train_iter=iter(benchmark_train)
        for step in range(min(12,len(benchmark_train))):
            batch_started=time.perf_counter()
            try:images,labels=next(train_iter)
            except StopIteration:break
            loaded=time.perf_counter();torch.cuda.synchronize();optimizer.zero_grad(set_to_none=True)
            value=loss(capsule_lengths(model(images.to(device))),labels.to(device))
            if not torch.isfinite(value):raise FloatingPointError('Nonfinite benchmark loss')
            value.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):raise FloatingPointError('Nonfinite benchmark gradient')
            optimizer.step();torch.cuda.synchronize();finished=time.perf_counter()
            if step>=2:
                train_times.append(finished-batch_started);train_wait.append(loaded-batch_started);train_compute.append(finished-loaded)
        if not train_times:raise ValueError('At least 3 train batches for end-to-end benchmark')
        model.eval();val_benchmark=loader(val,cfg,shuffle=False,num_workers=default_loader_workers(),persistent_workers=False)
        val_iter=iter(val_benchmark)
        with torch.inference_mode():
            for step in range(min(12,len(val_benchmark))):
                batch_started=time.perf_counter()
                try:images,labels=next(val_iter)
                except StopIteration:break
                loaded=time.perf_counter();scores=capsule_lengths(model(images.to(device)));torch.cuda.synchronize()
                if scores.shape!=(len(labels),65) or not torch.isfinite(scores).all():raise FloatingPointError('Invalid validation benchmark scores')
                finished=time.perf_counter()
                if step>=2:val_times.append(finished-batch_started);val_wait.append(loaded-batch_started)
        model.train();torch.cuda.synchronize()
        estimates=benchmark_estimates(train_times,val_times,len(train),len(val),cfg['batch_size'])
        environment.update(median_train_batch_seconds=float(np.median(train_times)),
                           median_train_batch_end_to_end_seconds=float(np.median(train_times)),
                           median_train_input_wait_seconds=float(np.median(train_wait)),
                           median_train_step_compute_seconds=float(np.median(train_compute)),
                           median_validation_batch_end_to_end_seconds=float(np.median(val_times)),
                           median_validation_input_wait_seconds=float(np.median(val_wait)),
                           benchmark_end_to_end_seconds=time.perf_counter()-benchmark_started,
                           benchmark_batches_measured={'train':len(train_times),'validation':len(val_times)},
                           **estimates,
                           peak_cuda_allocated=torch.cuda.max_memory_allocated(),peak_cuda_reserved=torch.cuda.max_memory_reserved(),torch=torch.__version__,
                           cuda_version=torch.version.cuda,precision='float32',data_loader_workers=default_loader_workers(),
                           prefetch_factor=2 if default_loader_workers() else None,pin_memory=True,
                           code_tree_sha256=code_hash,config_sha256=config_hash,manifest_sha256=dataset_hash)
        write(args.output/'benchmark.json',environment)
        if not args.train:print('BENCHMARK COMPLETE; no experiment training');return
        if environment['estimated_train_epoch_seconds']*1.25>cfg['budget_seconds']:
            raise RuntimeError('Budget insufficient for one train+validation epoch; no automatic subset/config change')
        # Benchmark có optimizer steps: khởi tạo lại từ seed để không đưa warmup vào thí nghiệm.
        del model,optimizer;torch.cuda.empty_cache();seed_all(cfg['model_seed']);model=CapsNet().to(device)
        optimizer=optimizer_cls(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
        scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',factor=.5,patience=2) if cfg['scheduler']=='plateau' else None
    train_generator=torch.Generator()
    train_batches=loader(train,cfg,epoch=start_epoch,shuffle=True,generator=train_generator)
    validation_batches=loader(val,cfg,shuffle=False)
    started=time.perf_counter();budget=float(cfg['budget_seconds']);deadline=started+budget
    if bad>=cfg['early_stopping_patience']:print('Run already early-stopped; config change requires new run');return
    for epoch in range(start_epoch,cfg['epochs']+1):
        if time.perf_counter()-started>=budget:break
        seed_epoch_sampler(train_generator,cfg['model_seed'],epoch)
        epoch_started=time.perf_counter()
        print(f'E1_EPOCH_START epoch={epoch}/{cfg["epochs"]} train_batches={len(train_batches)} validation_batches={len(validation_batches)}',flush=True)
        try:
            training=train_one_epoch(model,report_progress(within_budget(train_batches,deadline),'train',epoch,len(train_batches)),optimizer,loss,device,capsule_lengths)
            validation_progress=report_progress(within_budget(validation_batches,deadline),'validation',epoch,len(validation_batches))
            evaluation,truth,pred=evaluate(model,val,cfg,device,deadline,batches=validation_progress)
        except TimeoutError:
            record_budget_stop(args.output,epoch)
            break
        accuracy=evaluation['overall']['all_label_accuracy']
        improved=accuracy>best+cfg['min_delta']
        if improved:best=accuracy;best_epoch=epoch;bad=0
        else:bad+=1
        if scheduler:scheduler.step(accuracy)
        history.append({'epoch':epoch,'train':training,'validation':evaluation['overall'],
                        'train_val_gap':training['all_label_accuracy']-accuracy,'is_best':improved})
        checkpoint=create_checkpoint(model=model,optimizer=optimizer,epoch=epoch,seed=cfg['model_seed'],
                    best_val_all_label_accuracy=best,run_id=run_id,code_commit=BASE_COMMIT,**metadata)
        checkpoint.update(best_epoch=best_epoch,history=history,
                          e1_state={**capture_state(scheduler,bad),'config_hash':config_hash,'source_tree_sha256':code_hash})
        save_epoch_checkpoints(checkpoint,args.output,is_best=improved)
        write(args.output/'history.json',history)
        if improved:write(args.output/'best_validation.json',evaluation)
        print(f'E1_EPOCH_COMPLETE epoch={epoch}/{cfg["epochs"]} elapsed_seconds={time.perf_counter()-epoch_started:.1f} train_samples={training["sample_count"]} validation_samples={evaluation["overall"]["N"]}',flush=True)
        if bad>=cfg['early_stopping_patience']:break
    write(args.output/'artifact_hashes.json',{p.name:file_hash(p) for p in args.output.glob('*') if p.is_file()})


if __name__=='__main__':main()
