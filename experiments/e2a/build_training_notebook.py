"""Build the single pinned Kaggle notebook for E2-A/B/C/D/E."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import nbformat


ROOT = Path(__file__).resolve().parents[2]
BASE = "74b8c224cbfb15197ee2cd04374e31bd4368a51a"
CONFIGS = {
    "E2-A": "experiments/e2a/config.json",
    "E2-B": "experiments/e2a/variants/e2-b.json",
    "E2-C": "experiments/e2a/variants/e2-c.json",
    "E2-D": "experiments/e2a/variants/e2-d.json",
    "E2-E": "experiments/e2a/variants/e2-e.json",
}


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def notebook(source_zip: Path, packed_sha: str = "0" * 64) -> nbformat.NotebookNode:
    with __import__("zipfile").ZipFile(source_zip) as archive:
        manifest_sha256 = sha(archive.read("source_manifest.json"))
    config_hashes = {key: sha((ROOT / value).read_bytes()) for key, value in CONFIGS.items()}
    n = nbformat.v4.new_notebook(metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    })
    n.cells = [
        nbformat.v4.new_markdown_cell("""# E2-A/B/C/D/E — ablation CapsNet trên Kaggle T4

Notebook dùng chung cho năm thí nghiệm E2. Giữ nguyên CapsNet, Margin Loss, mapping 65 lớp, input 1×36×36, dữ liệu E1 đã khóa và validation E0. Không mở synthetic-test hoặc real-test.

Bản này được cấu hình để tiếp tục run E2-E đã duyệt từ snapshot remote epoch 22 trở lên. Run All kiểm tra source, packed data và sink Private, chạy GPU benchmark T4, rồi chỉ resume nếu qua cổng 600 giây và ngân sách. Không attach sink làm Kaggle Input."""),
        nbformat.v4.new_code_cell(f'''from pathlib import Path, PurePosixPath
import csv, hashlib, importlib.metadata, io, json, os, shutil, subprocess, sys, tempfile, time, uuid, zipfile, stat
import torch
PREFLIGHT=BENCHMARK=CHECKPOINT_PREFLIGHT=OUT=None
REPORT_READY=False

# Chỉ sửa lựa chọn ở cell này; phần triển khai phía dưới không cần chỉnh.
EXPERIMENT='E2-E'
MODE='resume'  # new hoặc resume
RUN_ID='e2e-120k-run01'
RUN_PREFLIGHT=True
RUN_CHECKPOINT_PREFLIGHT=True
RUN_GPU_BENCHMARK=True
PROFILE_EVIDENCE_DATASET=''  # optional: dedicated private phngngbchminh/e2-profile-*
RUN_TRAINING=True
GPU_QUOTA_CONFIRMED=True

if EXPERIMENT not in {{'E2-A','E2-B','E2-C','E2-D','E2-E'}}: raise ValueError('EXPERIMENT không thuộc E2-A/B/C/D/E')
if MODE not in {{'new','resume'}}: raise ValueError('MODE phải là new hoặc resume')
if not RUN_ID or any(ch not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-' for ch in RUN_ID): raise ValueError('RUN_ID không hợp lệ')

I=Path('/kaggle/input'); W=Path('/kaggle/working')
PACKED_ROOT=I/'datasets/phngngbchminh/e2-packed-e1-e0-v1'
PACKED_SHA='{packed_sha}'
APPROVAL=I/'datasets/phngngbchminh/e1-owner-approval/approval.json'
RELEASE_ID='E2-Kaggle-v9.2'
SOURCE_ROOTS=[I/'datasets/phngngbchminh'/slug for slug in ('e2a-capsnet-source','e2-capsnet-source')]
mounted_sources=[path for path in SOURCE_ROOTS if path.exists() or path.is_symlink()]
if len(mounted_sources)!=1: raise RuntimeError('Gắn đúng một source input: e2a-capsnet-source hoặc e2-capsnet-source')
SRC_INPUT=mounted_sources[0]
SOURCE_ZIP_NAME='e2_source_v1.zip'
SOURCE_ZIP_SHA256='{sha(source_zip.read_bytes())}'
SOURCE_MANIFEST_SHA256='{manifest_sha256}'
SOURCE_SCHEMA='e2-kaggle-source-v1'
BASE='{BASE}'
MANIFEST_SHA='a6c8ce5485ef4dcad1d1e8b78371425a539056c9ee490d0f4b540a809446aabb'
E0_LOCK_SHA='7e3fbe2557b1e571d9fbe1d150261d9c8c307d3cd32c7f86bae684793f748120'
CONFIG_PATHS={json.dumps(CONFIGS, separators=(',', ':'))}
CONFIG_SHA256={json.dumps(config_hashes, separators=(',', ':'))}
SINKS={{'E2-A':'phngngbchminh/e2a-capsnet-checkpoints','E2-B':'phngngbchminh/e2b-capsnet-checkpoints','E2-C':'phngngbchminh/e2c-capsnet-checkpoints','E2-D':'phngngbchminh/e2d-capsnet-checkpoints','E2-E':'phngngbchminh/e2e-capsnet-checkpoints'}}
SINK=SINKS[EXPERIMENT]
TRAIN_ROOT=W/'e2-runs'

def sha_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def safe_rel(name):
    if not isinstance(name,str) or not name or chr(92) in name: raise RuntimeError('Đường dẫn source không an toàn')
    rel=PurePosixPath(name)
    if rel.is_absolute() or not rel.parts or '..' in rel.parts or rel.as_posix()!=name: raise RuntimeError('Đường dẫn source không an toàn')
    return rel

def verify_source_manifest(raw):
    if hashlib.sha256(raw).hexdigest()!=SOURCE_MANIFEST_SHA256: raise RuntimeError('SHA source manifest không khớp')
    value=json.loads(raw)
    if value.get('schema')!=SOURCE_SCHEMA or value.get('base_commit')!=BASE: raise RuntimeError('Source bundle identity không khớp')
    files=value.get('files')
    if not isinstance(files,dict) or not files: raise RuntimeError('Source manifest thiếu file map')
    for name,digest in files.items():
        safe_rel(name)
        if not isinstance(digest,str) or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest): raise RuntimeError('Digest source sai định dạng')
    return value

def verify_source_tree(root):
    root=Path(root)
    if root.is_symlink() or not root.is_dir(): raise RuntimeError('Source root thiếu hoặc là symlink')
    mp=root/'source_manifest.json'
    if mp.is_symlink() or not mp.is_file(): raise RuntimeError('Source manifest thiếu')
    raw=mp.read_bytes(); value=verify_source_manifest(raw); actual=set()
    for base,dirs,files in os.walk(root,followlinks=False):
        base=Path(base)
        for name in list(dirs):
            if (base/name).is_symlink(): raise RuntimeError('Symlink trong source bundle')
        for name in files:
            p=base/name
            if p.is_symlink() or not p.is_file(): raise RuntimeError('Source entry không phải file thường')
            actual.add(p.relative_to(root).as_posix())
    expected=set(value['files'])|{{'source_manifest.json'}}
    if actual!=expected: raise RuntimeError('Danh sách file source thiếu/thừa')
    for name,digest in value['files'].items():
        p=root.joinpath(*safe_rel(name).parts)
        if sha_file(p)!=digest: raise RuntimeError(f'SHA payload source sai: {{name}}')
    return value,raw

def extract_source_zip(path,destination):
    path=Path(path); destination=Path(destination)
    if sha_file(path)!=SOURCE_ZIP_SHA256: raise RuntimeError('SHA ZIP source gốc sai')
    with zipfile.ZipFile(path) as archive:
        infos=archive.infolist(); names=[item.filename for item in infos]
        if len(names)!=len(set(names)) or any(item.is_dir() for item in infos): raise RuntimeError('ZIP source có entry trùng hoặc thư mục bất thường')
        if 'source_manifest.json' not in names: raise RuntimeError('ZIP source thiếu manifest')
        raw=archive.read('source_manifest.json'); value=verify_source_manifest(raw)
        if set(names)!={{'source_manifest.json',*value['files']}}: raise RuntimeError('ZIP source file set lệch manifest')
        for item in infos:
            name=item.filename; rel=safe_rel(name); mode=(item.external_attr>>16)&0o170000
            if mode==stat.S_IFLNK or item.flag_bits&1: raise RuntimeError('ZIP source có symlink/encryption')
            if name!='source_manifest.json' and hashlib.sha256(archive.read(name)).hexdigest()!=value['files'][name]: raise RuntimeError(f'SHA ZIP source sai: {{name}}')
        if archive.testzip() is not None: raise RuntimeError('CRC ZIP source sai')
        if destination.exists():
            existing,_=verify_source_tree(destination)
            if existing!=value: raise RuntimeError('Source extraction cũ không cùng identity')
            return destination,value,'original_zip_sha256_verified_reused'
        destination.mkdir(parents=True)
        try:
            for name in value['files']:
                target=destination.joinpath(*safe_rel(name).parts); target.parent.mkdir(parents=True,exist_ok=True)
                with archive.open(name) as src, target.open('xb') as out: shutil.copyfileobj(src,out,1024*1024)
            (destination/'source_manifest.json').write_bytes(raw)
            verify_source_tree(destination)
        except Exception:
            shutil.rmtree(destination,ignore_errors=True); raise
    return destination,value,'original_zip_sha256_verified'

for path,label in ((APPROVAL,'owner approval'),(SRC_INPUT,'E2 source input')):
    if path.is_symlink() or not path.exists(): raise RuntimeError(f'Thiếu {{label}}')
DATA_CANDIDATES=[PACKED_ROOT,PACKED_ROOT/PACKED_ROOT.name]
DATA_MATCHES=[p for p in DATA_CANDIDATES if not p.is_symlink() and p.is_dir() and (p/'packed_manifest.json').is_file()]
if len(DATA_MATCHES)!=1: raise RuntimeError(f'Packed dataset root thiếu hoặc mơ hồ: {{len(DATA_MATCHES)}} match')
DATA=DATA_MATCHES[0]
E0=DATA  # keeps the launcher CLI stable; both splits are in the packed input
if sha_file(DATA/'packed_manifest.json')!=PACKED_SHA: raise RuntimeError('SHA packed manifest không khớp')
print(RELEASE_ID,EXPERIMENT,'mode',MODE,'run',RUN_ID,'sink',SINK)
print('Input paths present; chưa đọc synthetic-test hoặc real-test.')'''),
        nbformat.v4.new_code_cell(f'''def _verify_unpacked_root(root):
    value,raw=verify_source_tree(root)
    return value,raw

archive=SRC_INPUT/SOURCE_ZIP_NAME
CODE_ROOT=W/('e2-source-'+SOURCE_MANIFEST_SHA256[:16])
if archive.is_file() and not archive.is_symlink():
    CODE,m,SOURCE_VERIFICATION_MODE=extract_source_zip(archive,CODE_ROOT)
else:
    candidates=[SRC_INPUT,SRC_INPUT/'e2_source_v1',SRC_INPUT/'e2_source_v1'/'e2_source_v1']
    matches=[p for p in candidates if not p.is_symlink() and p.is_dir() and (p/'source_manifest.json').is_file()]
    if len(matches)!=1: raise RuntimeError('Cần ZIP source gốc hoặc đúng một source root đã giải nén')
    CODE=matches[0];m,raw=verify_source_tree(CODE);SOURCE_VERIFICATION_MODE='unpacked manifest+per-file SHA; original ZIP SHA unavailable'

source_identity=(str(CODE.resolve()),SOURCE_MANIFEST_SHA256)
if globals().get('_LOADED_E2_SOURCE',source_identity)!=source_identity:
    raise RuntimeError('Source đã đổi trong kernel hiện tại. Khởi động lại kernel trước khi chạy.')
_LOADED_E2_SOURCE=source_identity
sys.dont_write_bytecode=True
sys.pycache_prefix=str(W/('e2-bytecode-'+uuid.uuid4().hex))
source_paths=[str(CODE/'src'),str(CODE)]
sys.path[:]=source_paths+[path for path in sys.path if path not in source_paths]
from experiments.e2a.train import load_e2_config,file_sha256,implementation_sha256,effective_e2_config_sha256,fresh_kaggle_api_download
from experiments.e2a.performance import performance_gate
from experiments.e2a.checkpoint_orchestration import (verify_checkpoint_sink_init_metadata,verify_kaggle_api_contract,verify_snapshot_validation,
    kaggle_sink_state_info,preflight_checkpoint_sink,require_matching_preflight,safe_exception_summary,classify_kaggle_error,training_output_path)
from experiments.e1.kaggle_training import (download_latest_snapshot,restore_snapshot,create_snapshot_when_ready,
    inspect_checkpoint_sink_for_new_run,verify_private_dataset_metadata,
    publish_snapshot_round_trip,sha256_file)
for module_name in ('experiments.e2a.train','experiments.e2a.sampling',
                    'experiments.e2a.checkpoint_orchestration','experiments.e1.kaggle_training',
                    'overlap_digits'):
    module_path=Path(sys.modules[module_name].__file__).resolve()
    if not module_path.is_relative_to(CODE.resolve()):
        raise RuntimeError('Kernel đang dùng module từ source khác. Khởi động lại kernel.')

E2CFG=CODE/CONFIG_PATHS[EXPERIMENT]
if sha_file(E2CFG)!=CONFIG_SHA256[EXPERIMENT]: raise RuntimeError('E2 config SHA không khớp pin')
E2CFG_VALUE,E2CFG_SHA=load_e2_config(E2CFG,CONFIG_SHA256[EXPERIMENT]); E2CFG_VALUE['_verified_sha256']=E2CFG_SHA
if m.get('schema')!=SOURCE_SCHEMA or m.get('base_commit')!=BASE: raise RuntimeError('E2 source bundle sai phiên bản')
env=os.environ.copy();env['PYTHONPATH']=str(CODE/'src')+os.pathsep+str(CODE);env['CUBLAS_WORKSPACE_CONFIG']=':4096:8';env['PYTHONDONTWRITEBYTECODE']='1'
print('Source verified:',SOURCE_VERIFICATION_MODE,'files:',len(m['files']))
print('E2 config SHA:',E2CFG_SHA,'source code SHA:',implementation_sha256())'''),
        nbformat.v4.new_code_cell('''# CPU preflight: tests + accepted-input/Manifest/approval/E0 validation, không cần GPU.
PREFLIGHT=None; BENCHMARK=None; CHECKPOINT_PREFLIGHT=None
if RUN_PREFLIGHT:
    for test_name in ('test_e2a_sampling.py','test_e2a_checkpoint_orchestration.py'):
        test=subprocess.run([sys.executable,'-m','unittest','discover','-s',str(CODE/'tests'),'-p',test_name,'-v'],cwd=CODE,env=env,text=True,capture_output=True)
        print(test.stdout); print(test.stderr)
        if test.returncode: raise RuntimeError(f'E2 test {test_name} failed with exit={test.returncode}')
    PREFLIGHT_FILE=W/('e2-cpu-preflight-'+uuid.uuid4().hex+'.json')
    cmd=[sys.executable,'-m','experiments.e2a.packed','--preflight-only','--e2-config',str(E2CFG),
         '--expected-e2-config-sha256',E2CFG_SHA,'--packed-sha',PACKED_SHA,
         '--output',str(PREFLIGHT_FILE),'--data',str(DATA),'--approval',str(APPROVAL),
         '--receipt',str(CODE/'experiments/e1/windows_acceptance_evidence.json')]
    result=subprocess.run(cmd,cwd=CODE,env=env,text=True,capture_output=True)
    print(result.stdout); print(result.stderr)
    if result.returncode or not PREFLIGHT_FILE.is_file(): raise RuntimeError(f'CPU data preflight failed exit={result.returncode}')
    cpu_report=json.loads(PREFLIGHT_FILE.read_text(encoding='utf-8'))
    if cpu_report.get('training_started') is not False or cpu_report.get('real_test_accessed') is not False: raise RuntimeError('Data preflight reported unsafe access')
    if cpu_report.get('e1_manifest_sha256')!=MANIFEST_SHA: raise RuntimeError('E1 Manifest pin mismatch')
    if cpu_report.get('data_provenance',{}).get('packed_manifest_sha256')!=PACKED_SHA: raise RuntimeError('Packed preflight mismatch')
    if cpu_report.get('gpu')!='NOT_CHECKED_IN_CPU_PREFLIGHT': raise RuntimeError('CPU preflight unexpectedly depends on GPU')
    E2_SOURCE_SHA=cpu_report['e2_source_sha256']
    E1_CORE_SHA=hashlib.sha256(b''.join(p.read_bytes() for p in sorted((CODE/'experiments/e1').glob('*.py')))).hexdigest()
    PREFLIGHT=cpu_report
    print('CPU preflight PASS; GPU not checked; training not started.')
else:
    print('RUN_PREFLIGHT=False: training gate remains closed.')'''),
        nbformat.v4.new_code_cell('''# Checkpoint sink preflight riêng. Có thể chạy trước khi chọn GPU; không dùng CUDA.
CHECKPOINT_PREFLIGHT=None
if RUN_CHECKPOINT_PREFLIGHT:
    if PREFLIGHT is None: raise RuntimeError('Chạy CPU data preflight trước checkpoint preflight')
    from kaggle.api.kaggle_api_extended import KaggleApi
    import kagglehub
    try:
        api=KaggleApi(); api.authenticate()
        API_CONTRACT=verify_kaggle_api_contract(api)
        try: KAGGLE_API_VERSION=importlib.metadata.version('kaggle')
        except importlib.metadata.PackageNotFoundError: KAGGLE_API_VERSION='unknown'
        INIT_METADATA=CODE/'experiments/e2a/checkpoint_sink_init'/EXPERIMENT/'dataset-metadata.json'
        verify_checkpoint_sink_init_metadata(INIT_METADATA,SINK)
        def state_info(handle):
            scratch=W/('e2-meta-'+uuid.uuid4().hex)
            return kaggle_sink_state_info(api,handle,scratch)
        def upload(handle,folder):
            kagglehub.dataset_upload(handle,str(folder),version_notes=f'{EXPERIMENT} checkpoint snapshot')
        def download(handle,folder):
            return fresh_kaggle_api_download(api,handle,folder)
        source_sha=E1_CORE_SHA
        base_cfg=json.loads((CODE/'experiments/e1/config.json').read_text(encoding='utf-8'))
        from experiments.e1.pipeline import canonical_json,digest
        if digest(canonical_json(base_cfg))!=E2CFG_VALUE['base_e1_config_sha256']: raise RuntimeError('Base E1 config hash mismatch')
        EFFECTIVE_CONFIG_SHA=effective_e2_config_sha256(base_cfg,E2CFG_VALUE,E2_SOURCE_SHA,E2CFG_SHA)
        if EFFECTIVE_CONFIG_SHA!=PREFLIGHT['effective_checkpoint_config_sha256']: raise RuntimeError('Effective config identity differs from data preflight')
        if MODE=='new': training_output_path(TRAIN_ROOT,MODE,RUN_ID)  # detect collision before any probe upload
        checkpoint_preflight=preflight_checkpoint_sink(handle=SINK,mode=MODE,run_id=RUN_ID,
            manifest_sha256=MANIFEST_SHA,config_sha256=EFFECTIVE_CONFIG_SHA,source_sha256=source_sha,
            upload=upload,download=download,state_info=state_info,scratch_root=W/('e2-sink-preflight-'+uuid.uuid4().hex),
            attempts=12,sleep_fn=time.sleep)
        if MODE=='resume' and EXPERIMENT=='E2-E' and RUN_ID=='e2e-120k-run01' and checkpoint_preflight['resume_epoch']<22:
            raise RuntimeError('Snapshot remote cũ hơn epoch 22. Dừng và kiểm tra đúng phiên bản sink.')
        checkpoint_preflight.update({'kaggle_api_version':KAGGLE_API_VERSION,'api_contract':API_CONTRACT,
                                     'e2_source_sha256':E2_SOURCE_SHA,'e2_config_sha256':E2CFG_SHA})
        PREFLIGHT_LOG=W/(f'{EXPERIMENT.lower()}-sink-preflight-{uuid.uuid4().hex}.json')
        with PREFLIGHT_LOG.open('x',encoding='utf-8') as log: json.dump(checkpoint_preflight,log,indent=2,sort_keys=True)
        CHECKPOINT_PREFLIGHT=checkpoint_preflight
        print(json.dumps({k:v for k,v in CHECKPOINT_PREFLIGHT.items() if k!='api_contract'},indent=2))
        print('Checkpoint sink preflight PASS; training not started.')
    except Exception as exc:
        summary=safe_exception_summary(exc)
        print(json.dumps({'stage':'checkpoint_sink_preflight','category':classify_kaggle_error(exc),**summary},ensure_ascii=False))
        raise RuntimeError('Checkpoint preflight failed; see sanitized stage/error above. No training started.') from None
else:
    print('RUN_CHECKPOINT_PREFLIGHT=False: checkpoint persistence is NOT VERIFIED; training remains gated.')'''),
        nbformat.v4.new_code_cell('''# T4 benchmark tách khỏi CPU/sink preflight; không cập nhật checkpoint.
BENCHMARK=None
def run_with_live_log(command, log_path):
    log_path.parent.mkdir(parents=True,exist_ok=True)
    with log_path.open('x',encoding='utf-8') as log:
        with subprocess.Popen(command,cwd=CODE,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,encoding='utf-8',errors='replace') as child:
            for line in child.stdout:
                print(line,end='',flush=True)
                log.write(line)
                log.flush()
                os.fsync(log.fileno())
            return child.wait()

if RUN_GPU_BENCHMARK:
    if not GPU_QUOTA_CONFIRMED: raise RuntimeError('Xác nhận GPU quota trước khi chạy benchmark; chưa dùng quota GPU')
    if not torch.cuda.is_available() or 'T4' not in torch.cuda.get_device_name(0).upper(): raise RuntimeError('Cần Kaggle GPU T4; không fallback CPU')
    bench_out=W/'e2-benchmarks'/EXPERIMENT/('bench-'+uuid.uuid4().hex)
    if bench_out.exists(): raise FileExistsError('Benchmark output collision')
    if PREFLIGHT is None: raise RuntimeError('Chạy CPU preflight trước T4 benchmark')
    sink_timings=CHECKPOINT_PREFLIGHT or {}
    remote_reserve=max(120.0,1.5*float(sink_timings.get('sink_probe_seconds',sink_timings.get('resume_readback_seconds',0.0))))
    cmd=[sys.executable,'-u','-m','experiments.e2a.performance','--e2-config',str(E2CFG),'--expected-e2-config-sha256',E2CFG_SHA,
         '--benchmark-only','--data',str(DATA),'--e0-zip',str(E0),'--approval',str(APPROVAL),
         '--windows-acceptance-evidence',str(CODE/'experiments/e1/windows_acceptance_evidence.json'),'--output',str(bench_out),
         '--remote-checkpoint-seconds',str(remote_reserve),'--packed-sha',PACKED_SHA]
    if PROFILE_EVIDENCE_DATASET:
        cmd+=['--evidence-dataset',PROFILE_EVIDENCE_DATASET]
    benchmark_log=bench_out.with_suffix('.log')
    exit_code=run_with_live_log(cmd,benchmark_log)
    bp=bench_out/'benchmark.json'
    if exit_code or not bp.is_file(): raise RuntimeError(f'T4 benchmark failed exit={exit_code}; log: {benchmark_log}')
    benchmark_report=json.loads(bp.read_text(encoding='utf-8'))
    if benchmark_report.get('manifest_sha256')!=MANIFEST_SHA: raise RuntimeError('Benchmark Manifest differs from preflight')
    try:
        chosen=performance_gate(benchmark_report,PREFLIGHT['effective_checkpoint_config_sha256'],torch.cuda.get_device_name(0),PACKED_SHA)
    finally:
        print(json.dumps(benchmark_report,ensure_ascii=False,indent=2),flush=True)
    benchmark_report['chosen']=chosen
    BENCHMARK=benchmark_report
    print('T4 forecast gate PASS:',chosen,BENCHMARK['cases'][chosen]['first_epoch_seconds'])
else:
    print('RUN_GPU_BENCHMARK=False: GPU benchmark NOT RUN.')'''),
        nbformat.v4.new_code_cell('''# Chạy/resume chỉ khi tất cả gate rõ ràng đều PASS.
OUT=None
REPORT_READY=False
if RUN_TRAINING:
    if PREFLIGHT is None or CHECKPOINT_PREFLIGHT is None or BENCHMARK is None: raise RuntimeError('Thiếu CPU preflight, checkpoint sink preflight hoặc T4 benchmark')
    source_sha=E1_CORE_SHA
    require_matching_preflight(CHECKPOINT_PREFLIGHT,mode=MODE,handle=SINK,run_id=RUN_ID,
        manifest_sha256=MANIFEST_SHA,config_sha256=PREFLIGHT['effective_checkpoint_config_sha256'],source_sha256=source_sha)
    if not GPU_QUOTA_CONFIRMED: raise RuntimeError('Chưa xác nhận GPU quota Kaggle')
    if not torch.cuda.is_available() or 'T4' not in torch.cuda.get_device_name(0).upper(): raise RuntimeError('GPU T4 không sẵn sàng')
    cfg=json.loads((CODE/'experiments/e1/config.json').read_text(encoding='utf-8'))
    input_mode=performance_gate(BENCHMARK,PREFLIGHT['effective_checkpoint_config_sha256'],torch.cuda.get_device_name(0),PACKED_SHA)
    selected=BENCHMARK['cases'][input_mode]
    epoch_estimate=selected['epoch_seconds']
    checkpoint_overhead=max(selected['checkpoint_seconds'],float(CHECKPOINT_PREFLIGHT.get('sink_probe_seconds',
                            CHECKPOINT_PREFLIGHT.get('resume_readback_seconds',0.0))))
    if epoch_estimate*1.25+checkpoint_overhead+selected['cache_seconds']>cfg['budget_seconds']:
        raise RuntimeError('Benchmark + reserve cho checkpoint vượt ngân sách phiên 7200s; không tự giảm config')
    effective_sha=PREFLIGHT['effective_checkpoint_config_sha256']
    expected={'run_id':RUN_ID,'manifest_sha256':MANIFEST_SHA,'config_sha256':effective_sha,'source_tree_sha256':source_sha}
    # Revalidate private visibility immediately before any training/publish.
    info=state_info(SINK)
    verify_private_dataset_metadata(info['metadata'])
    if MODE=='new':
        OUT=training_output_path(TRAIN_ROOT,'new',RUN_ID)
        inspect_checkpoint_sink_for_new_run(handle=SINK,run_id=RUN_ID,download=download,state_info=state_info,
            scratch_root=W/('e2-launch-inspect-'+uuid.uuid4().hex),attempts=12,sleep_fn=time.sleep)
        OUT.parent.mkdir(parents=True,exist_ok=True)
        resume_args=[]; last_remote=0; durable_files={}
    else:
        resume_root=W/('e2-resume-read-'+uuid.uuid4().hex)
        snap=resume_root/'snapshot'
        receipt=download_latest_snapshot(handle=SINK,download=download,state_info=state_info,destination=snap,
            scratch_root=resume_root/'readback',attempts=12,sleep_fn=time.sleep)
        if any(receipt.get(k)!=v for k,v in expected.items()): raise RuntimeError('Remote checkpoint receipt/run/config/source mismatch')
        if (receipt['epoch']!=CHECKPOINT_PREFLIGHT['resume_epoch']
                or sha256_file(snap/'checkpoint_receipt.json')!=CHECKPOINT_PREFLIGHT['resume_receipt_sha256']):
            raise RuntimeError('Remote checkpoint changed since preflight; run checkpoint preflight again')
        verify_snapshot_validation(snap,receipt)
        OUT=training_output_path(TRAIN_ROOT,'resume',RUN_ID)
        OUT.parent.mkdir(parents=True,exist_ok=False)
        restore_snapshot(snap,OUT)
        if any(sha256_file(OUT/name)!=digest for name,digest in receipt['files'].items()):
            raise RuntimeError('Restored checkpoint differs from the verified snapshot')
        last_remote=receipt['epoch']; durable_files=receipt['files']
        resume_args=['--resume',str(OUT/'last.pt')]
    invocation=uuid.uuid4().hex
    durable_ack=W/('e2-durable-'+invocation+'.json')
    args=[sys.executable,'-u','-m','experiments.e2a.runtime','--ack',str(durable_ack),
        '--initial-epoch',str(last_remote),'--epoch-seconds',str(epoch_estimate),'--input-mode',input_mode,'--packed-sha',PACKED_SHA,
        '--checkpoint-seconds',str(checkpoint_overhead),'--deadline',str(time.time()+cfg['budget_seconds']),
        '--e2-config',str(E2CFG),
        '--expected-e2-config-sha256',E2CFG_SHA,'--data',str(DATA),'--e0-zip',str(E0),
        '--approval',str(APPROVAL),'--windows-acceptance-evidence',str(CODE/'experiments/e1/windows_acceptance_evidence.json'),
        '--output',str(OUT),'--train',*resume_args]
    LOG_ROOT=W/'e2-logs'/EXPERIMENT; LOG_ROOT.mkdir(parents=True,exist_ok=True)
    training_log=LOG_ROOT/(RUN_ID+'-'+invocation+'.training.log')
    sync_log=LOG_ROOT/(RUN_ID+'-'+invocation+'.checkpoint-sync.jsonl')
    sync_log.open('x',encoding='utf-8').close()
    def sync_event(event):
        with sync_log.open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(event,ensure_ascii=False,sort_keys=True)+'\\n'); stream.flush(); os.fsync(stream.fileno())
    last_offset=0; sync_error=None; last_local_signature=None
    def sync_checkpoint():
        global last_remote, last_local_signature, durable_files
        if not (OUT/'last.pt').is_file(): return
        stat_result=(OUT/'last.pt').stat()
        signature=(stat_result.st_size,stat_result.st_mtime_ns)
        if signature==last_local_signature: return
        with tempfile.TemporaryDirectory(prefix='e2-sync-',dir=W) as tmp:
            for attempt in range(5):
                snapshot=Path(tmp)/f'snapshot-{attempt}'
                receipt=create_snapshot_when_ready(OUT,snapshot,attempts=15,retry_delay_seconds=2,sleep_fn=time.sleep)
                try: verify_snapshot_validation(snapshot,receipt)
                except ValueError:
                    if attempt==4: raise
                    time.sleep(2)
                else: break
            if any(receipt.get(k)!=v for k,v in expected.items()): raise RuntimeError('Local snapshot identity differs from current run')
            if receipt['epoch']<=last_remote:
                if receipt['epoch']!=last_remote or receipt['files']!=durable_files:
                    raise RuntimeError('Local checkpoint differs from the verified remote epoch')
                last_local_signature=signature
                return
            publish_started=time.monotonic()
            published=publish_snapshot_round_trip(handle=SINK,snapshot_dir=snapshot,expected_receipt=receipt,
                upload=upload,download=download,state_info=state_info,scratch_root=Path(tmp)/'fresh-readback',
                attempts=20,sleep_fn=time.sleep)
            if any(published.get(k)!=v for k,v in expected.items()) or published['epoch']!=receipt['epoch']:
                raise RuntimeError('Fresh remote read-back differs from snapshot identity')
            last_remote=receipt['epoch']
            durable_files=receipt['files']
            last_local_signature=signature
            sync_seconds=time.monotonic()-publish_started
            ack_tmp=durable_ack.with_suffix('.tmp')
            ack_tmp.write_text(json.dumps({'epoch':last_remote,'sync_seconds':sync_seconds}),encoding='utf-8')
            os.replace(ack_tmp,durable_ack)
            sync_event({'status':'PASS','epoch':last_remote,'receipt_sha256':sha256_file(snapshot/'checkpoint_receipt.json'),
                        'files_sha256':receipt['files'],'readback_attempts':published['readback_attempts'],
                        'sync_seconds':sync_seconds,'time_unix':time.time()})
            print('Checkpoint fresh read-back PASS; epoch',last_remote,flush=True)
    def record_sync_failure(exc):
        error={'category':classify_kaggle_error(exc),**safe_exception_summary(exc)}
        sync_event({'status':'FAIL','stage':'checkpoint_sync','error':error,'time_unix':time.time(),'last_durable_epoch':last_remote})
        return error
    def stop_trainer(process):
        if process.poll() is not None: return
        process.terminate()
        try: process.wait(timeout=30)
        except subprocess.TimeoutExpired: process.kill(); process.wait()
    started=time.monotonic()
    with training_log.open('x',encoding='utf-8',buffering=1) as log_stream:
        process=subprocess.Popen(args,cwd=CODE,env=env,stdout=log_stream,stderr=subprocess.STDOUT,text=True)
        try:
            while process.poll() is None:
                try: sync_checkpoint()
                except Exception as exc:
                    sync_error=record_sync_failure(exc)
                    break
                log_stream.flush()
                with training_log.open('r',encoding='utf-8',errors='replace') as reader:
                    reader.seek(last_offset); new_text=reader.read(); last_offset=reader.tell()
                if new_text: print(new_text,end='',flush=True)
                time.sleep(10)
            if sync_error is None:
                exit_code=process.wait()
                if exit_code==0:
                    try: sync_checkpoint()
                    except Exception as exc: sync_error=record_sync_failure(exc)
        finally:
            stop_trainer(process)
    duration=time.monotonic()-started
    if sync_error: raise RuntimeError(f'Checkpoint sync failed; log: {sync_log}; durable epoch: {last_remote}')
    if exit_code!=0: raise RuntimeError(f'Trainer exit={exit_code}; local checkpoint/log retained at {OUT} and {training_log}')
    if not (OUT/'last.pt').is_file(): raise RuntimeError('Runner exit 0 without last.pt: false success blocked')
    final=torch.load(OUT/'last.pt',map_location='cpu',weights_only=True)
    if int(final['epoch'])!=last_remote or not durable_files or any(
        sha_file(OUT/name)!=digest for name,digest in durable_files.items()
    ): raise RuntimeError('Final checkpoint files differ from verified fresh remote read-back')
    REPORT_READY=True
    run_status='BUDGET_STOPPED_RESUME_REQUIRED' if (OUT/'budget_stop.json').is_file() else 'CHECKPOINTED'
    print(json.dumps({'status':run_status,'experiment':EXPERIMENT,'run_id':RUN_ID,'epoch':final['epoch'],
        'best_epoch':final['best_epoch'],'durable_remote_epoch':last_remote,'wall_seconds':duration,
        'output':str(OUT),'training_log':str(training_log),'checkpoint_sync_log':str(sync_log)},ensure_ascii=False,indent=2))
else:
    print('RUN_TRAINING=False: không training, không upload checkpoint.')'''),
        nbformat.v4.new_code_cell('''# Tạo tóm tắt từ artifact local của phiên; không mở test split.
if RUN_TRAINING and REPORT_READY:
    last=torch.load(OUT/'last.pt',map_location='cpu',weights_only=True)
    history=last.get('history',[])
    history_csv=OUT/'history.csv'
    columns=['epoch','learning_rate','train_seconds','validation_seconds','train_val_gap','best_epoch_so_far','early_stopping_bad_epochs','train_all_label_accuracy','validation_all_label_accuracy','validation_digit_count_accuracy','sampling_mode']
    with io.StringIO(newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns,extrasaction='ignore');writer.writeheader()
        for row in history:
            writer.writerow({'epoch':row.get('epoch'),'learning_rate':row.get('learning_rate'),'train_seconds':row.get('train_seconds'),
                'validation_seconds':row.get('validation_seconds'),'train_val_gap':row.get('train_val_gap'),
                'best_epoch_so_far':row.get('best_epoch_so_far'),'early_stopping_bad_epochs':row.get('early_stopping_bad_epochs'),
                'train_all_label_accuracy':row.get('train',{}).get('all_label_accuracy'),
                'validation_all_label_accuracy':row.get('validation',{}).get('all_label_accuracy'),
                'validation_digit_count_accuracy':row.get('validation',{}).get('digit_count_accuracy'),
                'sampling_mode':row.get('sampling_mode')})
        csv_text=stream.getvalue()
    summary={'status':'REPORT_READY_NO_TEST_ACCESS','experiment':EXPERIMENT,'run_id':last['run_id'],'epoch':last['epoch'],
        'best_epoch':last['best_epoch'],'manifest_sha256':last['manifest_hash'],'config_sha256':last['e1_state']['config_hash'],
        'source_tree_sha256':last['e1_state']['source_tree_sha256'],'history_rows':len(history),
        'best_validation':json.loads((OUT/'best_validation.json').read_text(encoding='utf-8')),
        'checkpoint_sha256':{name:sha_file(OUT/name) for name in ('best.pt','last.pt')},
        'synthetic_test_accessed':False,'real_test_accessed':False}
    report=OUT/'e2-run-summary.json'
    for path,payload in ((history_csv,csv_text),(report,json.dumps(summary,ensure_ascii=False,indent=2,sort_keys=True))):
        with tempfile.NamedTemporaryFile(dir=OUT,mode='w',encoding='utf-8',newline='',delete=False) as stream:
            temp_path=Path(stream.name)
            stream.write(payload)
        try: os.replace(temp_path,path)
        finally: temp_path.unlink(missing_ok=True)
    print('Summary:',report); print('History CSV:',history_csv)
elif not RUN_TRAINING:
    print('Chưa có artifact training để tổng hợp; E0 validation và real-dev chỉ đánh giá sau khi có checkpoint.')'''),
        nbformat.v4.new_markdown_cell("""## Nguồn dữ liệu, sink riêng và resume

Cập nhật Dataset source Private `phngngbchminh/e2a-capsnet-source` bằng `e2_source_v1.zip`, hoặc dùng đúng một source input `e2-capsnet-source`. Gắn thêm `phngngbchminh/e2-packed-e1-e0-v1` (các file đã giải nén, bao gồm packed_manifest.json) và `phngngbchminh/e1-owner-approval`. Packed chứa đúng train E1 và validation E0. Không gắn dataset PNG cũ. SHA của packed manifest được khóa trực tiếp trong notebook.

Trước training, tạo **một sink Private riêng cho experiment đã chọn** trong Kaggle UI bằng `checkpoint_sink_init/<E2-X>/dataset-metadata.json` và `README.md`. Các handle lần lượt là `phngngbchminh/e2a-capsnet-checkpoints`, `.../e2b-capsnet-checkpoints`, `.../e2c-capsnet-checkpoints`, `.../e2d-capsnet-checkpoints`, `.../e2e-capsnet-checkpoints`. Chọn visibility Private trong UI; metadata file không đặt quyền riêng tư. Không gắn checkpoint sink làm Input. Bật `RUN_CHECKPOINT_PREFLIGHT=True`; ở chế độ new nó kiểm tra sink, tải latest vào thư mục riêng, probe bằng nonce và xác minh read-back; ở resume chỉ tải/verify, không upload. E2-A/B/C/D/E không dùng chung sink.

Run All thứ hai ở chế độ new không ghi đè: output collision chặn trước probe. Resume phải giữ `EXPERIMENT`, `RUN_ID`, Manifest, config và source; mỗi lần resume dùng thư mục cha riêng nhưng thư mục checkpoint có basename RUN_ID để runner kiểm tra metadata. Snapshot chỉ từ epoch nhất quán, mỗi poll fresh-download bằng Kaggle API với `force=True`, tải ZIP chưa giải nén tự động rồi kiểm tra CRC, duplicate/path traversal/symlink/size và giải nén an toàn. Upload chỉ được xem PASS sau khi metadata vẫn Private và fresh read-back receipt, từng SHA, epoch, run ID, Manifest, config và source đều khớp. Sync chạy nối tiếp với trainer; lỗi sync dừng runner, giữ local checkpoint/log, không retry upload mù.

E2-A dùng weighted sampling group 40/20/40; E2-B chỉ đổi LR/scheduler; E2-C chỉ đổi epoch/patience; E2-D giữ tỉ lệ group E1 và phân tầng overlap 20/20/25/35; E2-E kết hợp group 40/20/40 và overlap 20/20/25/35. Với overlap sampling, iterative proportional fitting cân đồng thời group, class và overlap marginals; không đủ support thì fail-closed. Augmentation E2-D/E hiện **tắt**, chưa có biến thể augmentation được kiểm chứng. Quota E2-D/E là kỳ vọng lấy mẫu, không phải số lượng cố định.

`RUN_PREFLIGHT=True` xác minh checksum mảng và provenance trên CPU. `RUN_GPU_BENCHMARK=True` cần T4 và dùng duy nhất packed RAM, không cập nhật checkpoint/trọng số training. Training cần cả benchmark ≤600 giây, checkpoint preflight hiện hành, xác nhận quota và `RUN_TRAINING=True`; mỗi session giữ ngân sách 7.200 giây, checkpoint chỉ ở epoch boundary. Nếu báo `BUDGET_STOPPED_RESUME_REQUIRED`, giữ nguyên RUN_ID và chạy lại MODE=`resume` sau CPU + sink preflight và benchmark hợp lệ.

Notebook/source được kiểm thử bằng mock/fixture trên máy local; môi trường Kaggle, quyền thực tế, GPU T4, upload/private visibility và chi phí quota vẫn cần xác minh bằng lần chạy Kaggle thật. Chưa có accuracy E2. Không dùng real-test để chọn experiment.""")
    ]
    nbformat.validate(n)
    return n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-zip", type=Path, required=True)
    parser.add_argument("--packed-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/e2a/E2_Train_120k_Kaggle.ipynb")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    nbformat.write(notebook(args.source_zip, sha(args.packed_manifest.read_bytes())), args.output)
    print(json.dumps({"notebook": str(args.output), "sha256": sha(args.output.read_bytes()), "source_zip_sha256": sha(args.source_zip.read_bytes())}, indent=2))


if __name__ == "__main__":
    main()
