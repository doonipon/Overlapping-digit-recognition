"""Đọc input gốc/đã giải nén; mọi bản tương thích chỉ ghi vào working."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import time
from concurrent.futures import ThreadPoolExecutor
import zipfile

E0_ORIGINAL_SHA='21f24d11f8603d8e15c0af4b39342e57476cc4a3d0f52cdc7633575bd4d06868'
E0_LOCK_SHA='7e3fbe2557b1e571d9fbe1d150261d9c8c307d3cd32c7f86bae684793f748120'
MNIST_RAW={
 'train-images-idx3-ubyte':'ba891046e6505d7aadcbbe25680a0738ad16aec93bde7f9b65e87a2fc25776db',
 'train-labels-idx1-ubyte':'65a50cbbf4e906d70832878ad85ccda5333a97f0f4c3dd2ef09a8a9eef7101c5'}
MNIST_MD5={'train-images-idx3-ubyte':'f68b3c2dcbeaaa9fbdd348bbdeb94873','train-labels-idx1-ubyte':'d53e105ee54ea40749a09fcbcd1e9432'}


def sha(raw):return hashlib.sha256(raw).hexdigest()


def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def tree_files(root):
    root=Path(root)
    if root.is_symlink() or getattr(root,'is_junction',lambda:False)():raise ValueError('Linked input root refused')
    root=root.resolve();result={}
    pending=[root]
    while pending:
        with os.scandir(pending.pop()) as entries:
            for entry in entries:
                if entry.is_symlink():raise ValueError('Linked input refused')
                p=Path(entry.path)
                if entry.is_dir(follow_symlinks=False):
                    if os.name=='nt' and os.path.isjunction(p):raise ValueError('Linked input refused')
                    pending.append(p)
                elif entry.is_file(follow_symlinks=False):result[p.relative_to(root).as_posix()]=p
                else:raise ValueError('Nonregular input refused')
    return result


class E0Reader:
    """Một lần verify đầy đủ mỗi instance; mỗi read sau đó vẫn kiểm hash bytes."""
    def __init__(self,source,*,workers=4,progress=None,audit_train_val=False):
        if type(workers) is not int or not 1<=workers<=8:raise ValueError('Bounded verifier workers 1..8')
        self.source=Path(source);self.archive=None;self.files=None;self.verified=False;self.closed=False
        self.progress=progress or (lambda **event:None);started=time.perf_counter()
        try:
            if self.source.is_symlink() or getattr(self.source,'is_junction',lambda:False)():raise ValueError('Linked E0 input refused')
            if self.source.is_dir():
                self.files=tree_files(self.source);names=list(self.files);original=False;archive_sha=None
            else:
                archive_sha=file_sha(self.source);original=archive_sha==E0_ORIGINAL_SHA
                if not original:raise ValueError('Original E0 ZIP SHA mismatch')
                self.archive=zipfile.ZipFile(self.source);names=self.archive.namelist()
            listing_seconds=time.perf_counter()-started
            if len(names)!=len(set(names)):raise ValueError('Duplicate E0 entry')
            lock_raw=self._read('dataset_lock.json')
            if sha(lock_raw)!=E0_LOCK_SHA:raise ValueError('Locked E0 dataset_lock hash mismatch')
            self.lock=json.loads(lock_raw);self.expected=self.lock['file_sha256']|{'dataset_lock.json':E0_LOCK_SHA}
            if set(names)!=set(self.expected):raise ValueError('Missing/extra E0 payload file')
            for name in names:
                if Path(name).is_absolute() or '..' in Path(name).parts or '\\' in name:raise ValueError('Unsafe E0 entry')
            audit_lookup={};self.geometry_rows=None
            if audit_train_val:
                self.geometry_rows={}
                for split in ['train','val']:
                    raw=self._read(split+'.jsonl')
                    if sha(raw)!=self.expected[split+'.jsonl']:raise ValueError('E0 Manifest hash')
                    for line in raw.splitlines():
                        row=json.loads(line);labels=row['labels'];group='single' if len(labels)==1 else ('repeated' if labels[0]==labels[1] else 'different')
                        audit_lookup[row['image_path']]=split+'/'+group
            self.progress(phase='E0_payload',done=0,total=len(names));last=time.perf_counter();hash_started=last
            def verify(name):
                raw=self._read(name)
                if sha(raw)!=self.expected[name]:raise ValueError('E0 payload hash mismatch: '+name)
                if name in audit_lookup:
                    import io
                    import numpy as np
                    from PIL import Image
                    from .run import geometry
                    with Image.open(io.BytesIO(raw)) as im:
                        if im.mode!='L' or im.size!=(36,36):raise ValueError('E0 image contract')
                        values=np.asarray(im,np.float32)/255
                    return audit_lookup[name],geometry(values)
                return None
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for start in range(0,len(names),256):
                    for result in pool.map(verify,names[start:start+256]):
                        if result is not None:self.geometry_rows.setdefault(result[0],[]).append(result[1])
                    now=time.perf_counter()
                    if now-last>=2 or start+256>=len(names):
                        self.progress(phase='E0_payload',done=min(start+256,len(names)),total=len(names));last=now
            self.verified=True
            self.provenance={'payload_sha256':'PASS','files':len(names),'dataset_lock_sha256':E0_LOCK_SHA,
                 'format':'direct_directory' if self.files is not None else 'archive',
                 'original_zip_sha256':'PASS' if original else 'NOT VERIFIED: original ZIP unavailable or different container',
                 'archive_sha256':archive_sha,'repacked':False,'verifier_workers':workers,
                 'listing_seconds':listing_seconds,'hash_seconds':time.perf_counter()-hash_started,
                 'total_seconds':time.perf_counter()-started,'verification_scope':'all files, no cross-process verification cache',
                 'train_val_pngs_decoded':len(audit_lookup),'verified_geometry_in_same_read':audit_train_val,
                 'test_access':'opaque integrity hashes only; no test JSON parse or test PNG decode'}
        except BaseException:self.close();raise

    def _read(self,name):
        if self.files is None:return self.archive.read(name)  # Original archive SHA already verified.
        limit=1024**2 if name.endswith('.png') else (16*1024**2 if name=='dataset_lock.json' else 128*1024**2)
        with self.files[name].open('rb') as stream:raw=stream.read(limit+1)
        if len(raw)>limit:raise ValueError('Oversized E0 payload refused before allocation: '+name)
        return raw
    def read(self,name):
        if self.closed or not self.verified or name not in self.expected:raise ValueError('Closed/unverified/unknown E0 member')
        if self.files is not None:
            p=self.files[name]
            if p.is_symlink():raise ValueError('Linked E0 member refused')
        raw=self._read(name)
        if sha(raw)!=self.expected[name]:raise ValueError('E0 changed after verification: '+name)
        return raw
    def namelist(self):return list(self.expected)
    def close(self):
        if self.archive is not None:self.archive.close();self.archive=None
        self.closed=True
    def __enter__(self):return self
    def __exit__(self,*args):self.close()


def prepare_e0(source,working=None):
    source=Path(source)
    if source.is_file() and file_sha(source)!=E0_ORIGINAL_SHA:raise ValueError('Original E0 ZIP SHA mismatch')
    with E0Reader(source) as reader:return source,reader.provenance


def mnist_bytes(path,name,*,check_original_gzip=False):
    import io
    limit=50*1024**2 if 'images' in name else 1024**2
    with Path(path).open('rb') as stream:content=stream.read(limit+1)
    if len(content)>limit:raise ValueError('Oversized MNIST container')
    compressed=content[:2]==b'\x1f\x8b'
    if compressed:
        if check_original_gzip and hashlib.md5(content).hexdigest()!=MNIST_MD5[name]:raise ValueError('Original MNIST gzip MD5 mismatch')
        with gzip.GzipFile(fileobj=io.BytesIO(content)) as stream:raw=stream.read(limit+1)
        if len(raw)>limit:raise ValueError('Oversized MNIST decompressed payload')
    else:raw=content
    if sha(raw)!=MNIST_RAW[name]:raise ValueError('Original MNIST IDX payload SHA mismatch: '+name)
    return raw,compressed


def read_mnist_payload(root):
    root=Path(root)
    descriptor=None
    if root.is_file():
        descriptor=json.loads(root.read_text())
        if set(descriptor)!= {'schema','files'} or descriptor['schema']!='e1-direct-mnist-v1' or set(descriptor['files'])!=set(MNIST_RAW):raise ValueError('Invalid MNIST input descriptor')
    result=[]
    for name,wanted in MNIST_RAW.items():
        if descriptor is not None:path=Path(descriptor['files'][name])
        else:
            rawpath=root/name;gzpath=root/(name+'.gz')
            if rawpath.is_file() and gzpath.is_file():raise ValueError('Ambiguous MNIST raw/gzip inputs')
            path=gzpath if gzpath.is_file() else rawpath
        if path.is_symlink():raise ValueError('Linked MNIST input refused')
        raw,_=mnist_bytes(path,name)
        result.append(raw)
    return result


def prepare_mnist(images,labels,working):
    working=Path(working);sources=[Path(images),Path(labels)]
    if any(working.resolve().is_relative_to(p.resolve().parent) for p in sources):raise ValueError('Working must be outside MNIST input')
    reports=[]
    for source,(name,wanted) in zip(sources,MNIST_RAW.items()):
        if source.is_symlink():raise ValueError('Linked MNIST input refused')
        raw,compressed=mnist_bytes(source,name,check_original_gzip=True)
        reports.append({'input':str(source),'format':'original_gzip' if compressed else 'raw_IDX',
            'idx_payload_sha256':wanted,'original_gzip_md5':'PASS' if compressed else 'NOT VERIFIED: gzip unavailable'})
    working.mkdir(parents=True,exist_ok=False)
    target=working/'mnist-input.json'
    target.write_text(json.dumps({'schema':'e1-direct-mnist-v1','files':{n:str(p.resolve()) for n,p in zip(MNIST_RAW,sources)}},indent=2),encoding='utf-8')
    return target,{'files':reports,'output':'direct input paths; descriptor only, no gzip/copy','payload_sha256':'PASS','repacked':False}


REGISTRY_CANONICAL_SHA='079b84f5a4fe604e243b20418cc693b31096262333bb45cc4f20665f6beacf76'


def locked_registry(path):
    value=json.loads(Path(path).read_text())
    raw=json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    if sha(raw)!=REGISTRY_CANONICAL_SHA:raise ValueError('Locked E0 registry content mismatch')
    from overlap_digits.data.splits import validate_source_split_registry
    validate_source_split_registry(value)
    return value


def mnist_source_hashes(root):
    root=Path(root)
    if root.is_file():paths=[Path(p) for p in json.loads(root.read_text())['files'].values()]
    else:paths=[root/(n+'.gz') if (root/(n+'.gz')).is_file() else root/n for n in MNIST_RAW]
    return {p.name:file_sha(p) for p in paths}
