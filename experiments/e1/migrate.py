"""Migration prefix có staging/lineage; không sửa parent và không tự resume."""
import argparse
from contextlib import closing,contextmanager
import ctypes
import datetime
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile
import time

from . import pipeline as p
from .full_generation import atomic,source_identity
from .inputs import E0Reader,tree_files
from .migration_review import assess
from .run import e0_bundle


@contextmanager
def source_lock(source):
    """Chỉ mở lock đã có ở chế độ rb, không tạo hoặc ghi vào run cũ."""
    safe_path(source/'.run.lock')
    with (source/'.run.lock').open('rb') as stream:
        if not stream.read(1):raise ValueError('Missing initialized source lock')
        stream.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(stream,fcntl.LOCK_SH|fcntl.LOCK_NB)
        try:yield
        finally:
            stream.seek(0)
            if os.name=='nt':msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(stream,fcntl.LOCK_UN)


def safe_path(path):
    path=Path(path).absolute()
    for ancestor in [path,*path.parents]:
        if ancestor.is_symlink() or getattr(ancestor,'is_junction',lambda:False)():raise ValueError('Linked migration path refused')
    return path.resolve()


def copy_exact(source,target):
    """File đích phải mới; flush/fsync trước khi xác minh checksum."""
    target.parent.mkdir(parents=True,exist_ok=True)
    with source.open('rb') as src,target.open('xb') as dst:
        shutil.copyfileobj(src,dst,1024*1024);dst.flush();os.fsync(dst.fileno())


def publish_no_replace(staging,target):
    """Atomic rename cùng volume; không thay thế target kể cả thư mục rỗng."""
    if os.name=='nt':os.rename(staging,target);return
    if sys.platform.startswith('linux'):
        libc=ctypes.CDLL(None,use_errno=True);rename=getattr(libc,'renameat2',None)
        if rename is None:raise OSError('Atomic no-replace publish unavailable; no unsafe fallback')
        rename.argtypes=[ctypes.c_int,ctypes.c_char_p,ctypes.c_int,ctypes.c_char_p,ctypes.c_uint]
        rename.restype=ctypes.c_int
        if rename(-100,os.fsencode(staging),-100,os.fsencode(target),1)!=0:
            code=ctypes.get_errno();raise OSError(code,os.strerror(code),str(target))
        return
    raise OSError('Atomic no-replace publish not supported on this platform')


def cleanup_owned_staging(staging,parent,owned_name):
    """Chỉ xóa đúng staging vừa tạo và đã kiểm tra, không xóa target/source."""
    if not staging.exists():return
    if staging.name!=owned_name or safe_path(staging).parent!=safe_path(parent):raise ValueError('Unsafe staging cleanup path')
    tree_files(staging)  # Không theo junction/symlink khi cleanup.
    shutil.rmtree(staging)


def verify_payload(source,expected):
    files={n:f for n,f in tree_files(source).items() if n!='.run.lock'}
    if set(files)!=set(expected):raise ValueError('Prefix file set changed')
    for name,file in files.items():
        if p.file_hash(file)!=expected[name]:raise ValueError('Prefix checksum changed: '+name)


def migrate(source,destination,evidence,hash_index,index_pin,sources,cfg,target_identity):
    """Apply trên run mới; mọi error trước publish rollback đúng staging được sở hữu."""
    source=safe_path(source);destination=safe_path(destination);evidence=safe_path(evidence);hash_index=safe_path(hash_index)
    paths=[source,destination,evidence]
    if any(a==b or a.is_relative_to(b) or b.is_relative_to(a) for i,a in enumerate(paths) for b in paths[i+1:]):
        raise ValueError('Source/destination/evidence must be disjoint')
    if not source.is_dir() or not destination.parent.is_dir() or not evidence.parent.is_dir():raise ValueError('Missing migration parent directory')
    if destination.exists() or evidence.exists():raise FileExistsError('Never overwrite a migration target/evidence directory')
    if hash_index.is_relative_to(source) or hash_index.is_relative_to(destination) or hash_index.is_relative_to(evidence):raise ValueError('Checksum index must be external and immutable')
    cfg=json.loads(p.canonical_json(cfg));target_identity=json.loads(p.canonical_json(target_identity))
    evidence.mkdir();staging=None;published=False;started=time.perf_counter();receipt={'status':'PREPARING','source':str(source),'destination':str(destination),'resume_performed':False,
        'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
    def record(status,**extra):
        receipt.update(status=status,**extra);atomic(evidence/'migration-receipt.json',p.canonical_json(receipt))
    try:
        record('PREPARING')
        with source_lock(source):
            assessment=assess(source,hash_index,index_pin,sources,cfg,target_identity)
            expected=json.loads(hash_index.read_text());old=json.loads((source/'run_identity.json').read_text());state=json.loads((source/'state.json').read_text());prefix=assessment['prefix_replayed']
            if state['status'] not in {'INCOMPLETE','INTERRUPTED'} or state['committed']!=prefix or state['requested']!=old['requested'] or not 0<prefix<old['requested']:
                raise ValueError('Only a verified nonempty incomplete prefix can migrate')
            copied={name:sha for name,sha in expected.items() if name.startswith('images/') or name in {'config.json','journal.sqlite3'}}
            if set(expected)!=set(copied)|{'run_identity.json','state.json'}:raise ValueError('Unexpected old-run payload')
            if shutil.disk_usage(destination.parent).free<sum((source/n).stat().st_size for n in copied)+64*1024**2:raise OSError('Insufficient migration disk headroom')
            staging=Path(tempfile.mkdtemp(prefix='.'+destination.name+'.migration-',dir=destination.parent));owned_name=staging.name
            record('COPYING',staging=str(staging),old_identity_sha256=assessment['old_run_identity_sha256'],old_checksum_index_sha256=index_pin,prefix=prefix,requested=old['requested'])
            for name,wanted in sorted(copied.items()):
                copy_exact(source/name,staging/name)
                if p.file_hash(staging/name)!=wanted:raise ValueError('Copied checksum mismatch: '+name)
            # Identity mới được tạo cho run mới; không copy rồi sửa identity parent.
            new_identity={'schema':old['schema'],'identity':target_identity,'divisor':old['divisor'],'requested':old['requested']}
            atomic(staging/'run_identity.json',p.canonical_json(new_identity))
            atomic(staging/'state.json',p.canonical_json({'status':'INCOMPLETE','committed':prefix,'requested':old['requested']}))
            atomic(staging/'.run.lock',b'0')
            stage_index=copied|{'run_identity.json':p.file_hash(staging/'run_identity.json'),'state.json':p.file_hash(staging/'state.json')}
            verify_payload(staging,stage_index)
            if json.loads((staging/'run_identity.json').read_text())!=new_identity:raise ValueError('New-run identity differs')
            with closing(sqlite3.connect((staging/'journal.sqlite3').as_uri()+'?mode=ro',uri=True)) as db:
                if db.execute('PRAGMA integrity_check').fetchone()[0]!='ok':raise ValueError('Copied journal corrupt')
                if db.execute('SELECT count(*),count(DISTINCT sample_id),min(position),max(position) FROM samples').fetchone()!=(prefix,prefix,0,prefix-1):
                    raise ValueError('Copied journal prefix differs')
            # Old prefix đã replay toàn bộ; các bytes copy đúng SHA nên mang cùng kết quả.
            # Re-run assessment trước publish để bắt input/source/parent bị đổi khi copy.
            confirm=assess(source,hash_index,index_pin,sources,cfg,target_identity)
            if confirm!=assessment:raise ValueError('Migration assessment changed during copy')
            verify_payload(staging,stage_index)
            atomic(evidence/'copied-checksums.json',p.canonical_json(copied))
            atomic(evidence/'published-prefix-checksums.json',p.canonical_json(stage_index))
            atomic(evidence/'assessment.json',p.canonical_json(assessment))
            atomic(evidence/'parent-checksums.json',hash_index.read_bytes())
            if p.file_hash(evidence/'parent-checksums.json')!=index_pin:raise ValueError('Archived parent index pin differs')
            atomic(evidence/'parent-run-identity.json',(source/'run_identity.json').read_bytes())
            atomic(evidence/'parent-state.json',(source/'state.json').read_bytes())
            if (p.file_hash(evidence/'parent-run-identity.json')!=assessment['old_run_identity_sha256']
                or p.file_hash(evidence/'parent-state.json')!=expected['state.json']):raise ValueError('Archived parent identity/state differs')
            record('VERIFIED_PENDING_PUBLISH',new_identity_sha256=stage_index['run_identity.json'],target_identity_sha256=assessment['target_identity_sha256'],
                   copied_checksums_sha256=p.file_hash(evidence/'copied-checksums.json'),published_prefix_checksums_sha256=p.file_hash(evidence/'published-prefix-checksums.json'),
                   policy=assessment['proposed_policy'],old_source_sha256=old['identity']['source_sha256'],new_source_sha256=target_identity['source_sha256'])
            publish_no_replace(staging,destination);published=True
            verify_payload(destination,stage_index);verify_payload(source,expected)
            record('PUBLISHED',migration_applied=True,seconds=time.perf_counter()-started,
                   finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                   dataset_state='INCOMPLETE; prefix only; no generation/resume or training')
            atomic(evidence/'migration-evidence-hashes.json',p.canonical_json({file.name:p.file_hash(file) for file in evidence.iterdir() if file.is_file() and file.name!='migration-evidence-hashes.json'}))
            return receipt
    except BaseException as error:
        rollback='not needed'
        if staging is not None and not published:
            try:cleanup_owned_staging(staging,destination.parent,owned_name);rollback='owned staging removed'
            except Exception as cleanup_error:rollback='quarantined: '+type(cleanup_error).__name__+': '+str(cleanup_error)
        record('PUBLISHED_NEEDS_REVIEW' if published else 'ABORTED',error_type=type(error).__name__,error=str(error),rollback=rollback,seconds=time.perf_counter()-started)
        raise


def main():
    parser=argparse.ArgumentParser(description='Verify and migrate an immutable E1 prefix to a new run; never resumes generation.')
    for name in ['source','destination','evidence','checksum-index','mnist-root','e0-input']:parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--expected-index-sha256',required=True);parser.add_argument('--apply',action='store_true')
    args=parser.parse_args();cfg=json.loads(Path(__file__).with_name('config.json').read_text())
    with E0Reader(args.e0_input) as store:
        registry,_,_=e0_bundle(store);sources={s.id:s for s in p.load_mnist_train(args.mnist_root,registry)}
        identity=source_identity(cfg,args.mnist_root,store.provenance)
    if not args.apply:
        print(json.dumps(assess(args.source,args.checksum_index,args.expected_index_sha256,sources,cfg,identity)));return
    print(json.dumps(migrate(args.source,args.destination,args.evidence,args.checksum_index,args.expected_index_sha256,sources,cfg,identity)))


if __name__=='__main__':main()
