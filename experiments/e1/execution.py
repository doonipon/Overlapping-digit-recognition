"""Ledger fail-closed cho subprocess và evidence; không coi phiên ngắt là PASS."""
import json
import hashlib
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def atomic_json(path,value):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8');os.replace(temporary,path)


def runtime_cache(name):
    parts=Path(name).parts
    return any(p in ('__pycache__','.pytest_cache','.ipynb_checkpoints') for p in parts) or Path(name).suffix in ('.pyc','.pyo')


def available_ram():
    values=[];mem=Path('/proc/meminfo')
    if mem.is_file():
        for line in mem.read_text().splitlines():
            if line.startswith('MemAvailable:'):values.append(int(line.split()[1])*1024)
    for limit,current in [('/sys/fs/cgroup/memory.max','/sys/fs/cgroup/memory.current'),
                          ('/sys/fs/cgroup/memory/memory.limit_in_bytes','/sys/fs/cgroup/memory/memory.usage_in_bytes')]:
        a,b=Path(limit),Path(current)
        if a.is_file() and b.is_file() and a.read_text().strip().isdigit():values.append(max(0,int(a.read_text())-int(b.read_text())))
    return min(values) if values else None


def check_resources(directory):
    disk=shutil.disk_usage(directory).free;ram=available_ram()
    if disk<1024**3:raise OSError('Insufficient disk: need at least 1 GiB free; no fallback')
    if ram is not None and ram<512*1024**2:raise MemoryError('Insufficient available RAM: need 512 MiB headroom')
    return {'disk_free_bytes':disk,'available_ram_bytes':ram,'RAM_status':'MEASURED' if ram is not None else 'NOT AVAILABLE on this platform'}


def validate_gpu_report(report):
    if report.get('status')!='PASS':raise ValueError('GPU report is not PASS')
    steps=report.get('steps',[])
    if len(steps)!=12 or sum(s.get('warmup') is False for s in steps)!=10:raise ValueError('Incomplete benchmark steps')
    for index,s in enumerate(steps):
        if s.get('step')!=index or s.get('warmup')!=(index<2) or s.get('batch_size')!=8:raise ValueError('Unexpected benchmark ordering/batch')
        if s.get('finite_gradients') is not True or s.get('optimizer_changed_parameter') is not True:raise ValueError('Invalid GPU checks')
        for k in ['loss','data_load_seconds','h2d_seconds','forward_loss_seconds','backward_seconds','optimizer_seconds','end_to_end_seconds']:
            v=s.get(k)
            if type(v) not in (int,float) or not math.isfinite(v) or v<0:raise ValueError('Invalid GPU timing/loss')
    environment=report.get('environment',{})
    if environment.get('used_devices')!=[0] or any(type(v) is not int for v in environment['used_devices']) or type(environment.get('gpu_count')) is not int or environment['gpu_count']!=1 or 'T4' not in environment.get('device',''):raise ValueError('Wrong GPU evidence')
    if environment.get('precision')!='FP32':raise ValueError('Wrong benchmark precision')
    for key in ['peak_cuda_allocated_bytes','peak_cuda_reserved_bytes','cuda_total_bytes','cuda_free_bytes']:
        value=environment.get(key)
        if type(value) is not int or value<0:raise ValueError('Missing/invalid VRAM evidence')
    if not 0<environment['peak_cuda_allocated_bytes']<=environment['peak_cuda_reserved_bytes']<=environment['cuda_total_bytes']:raise ValueError('Inconsistent VRAM evidence')
    if environment['cuda_free_bytes']>environment['cuda_total_bytes']:raise ValueError('Inconsistent free VRAM')
    memory=environment.get('memory',{}).get('after_measurement',{})
    rss,peak=memory.get('rss_mib'),memory.get('peak_rss_mib')
    if any(type(v) not in (int,float) or not math.isfinite(v) or v<=0 for v in (rss,peak)) or peak<rss:raise ValueError('Missing/invalid Linux RAM evidence')


def verify_completed_session(session):
    session=Path(session);state=json.loads((session/'session_state.json').read_text())
    if state.get('status')!='COMPLETE' or file_hash(session/'receipt.json')!=state.get('receipt_sha256'):raise ValueError('Incomplete/mutated receipt')
    receipt=json.loads((session/'receipt.json').read_text());index=session/'session_hashes.json'
    if receipt.get('status')!='COMPLETE' or file_hash(index)!=receipt.get('session_hash_index_sha256'):raise ValueError('Incomplete/mutated hash index')
    for name,wanted in json.loads(index.read_text()).items():
        path=(session/name).resolve()
        if not path.is_relative_to(session.resolve()):raise ValueError('Evidence path escapes session')
        if runtime_cache(name):continue  # Legacy index unchanged; caches are never executed from evidence.
        if file_hash(path)!=wanted:raise ValueError('Evidence changed: '+name)
    return receipt


class StageRunner:
    def __init__(self,session,code,env):
        self.session=Path(session);self.code=Path(code);self.env=env;self.path=self.session/'session_state.json'
        self.state=json.loads(self.path.read_text()) if self.path.exists() else {'status':'PREPARING','stages':[]}
        if self.state.get('status') not in ('PREPARING','PREPARING_INPUTS') or self.state.get('stages'):raise ValueError('Use fresh SESSION; interrupted evidence is not resumed')
        self.state.update(status='RUNNING',stages=[]);atomic_json(self.path,self.state)

    def run(self,name,args,timeout=1800):
        if self.state['status']!='RUNNING' or any(s['stage']==name for s in self.state['stages']):raise ValueError('Stage reuse or failed session')
        record={'stage':name,'status':'RUNNING','exit_code':None};self.state['stages'].append(record);atomic_json(self.path,self.state)
        process=None;started=time.perf_counter();peak=0
        try:
            record['resources_before']=check_resources(self.session)
            with (self.session/(name+'.log')).open('w',encoding='utf-8') as log:
                process=subprocess.Popen(args,cwd=self.code,env=self.env,stdout=log,stderr=subprocess.STDOUT)
                while process.poll() is None:
                    if time.perf_counter()-started>timeout:raise TimeoutError('Stage wall budget exceeded')
                    try:
                        for line in (Path('/proc')/str(process.pid)/'status').read_text().splitlines():
                            if line.startswith('VmHWM:'):peak=max(peak,int(line.split()[1]))
                    except (FileNotFoundError,ProcessLookupError):pass
                    time.sleep(.05)
                record['exit_code']=process.wait()
            if record['exit_code']!=0:raise RuntimeError('Stage subprocess failed; inspect original log')
            record['status']='PASS'
        except BaseException as error:
            if process is not None and process.poll() is None:
                process.terminate()
                try:process.wait(timeout=5)
                except subprocess.TimeoutExpired:process.kill();process.wait()
            if process is not None:record['exit_code']=process.returncode
            record.update(status='INTERRUPTED' if isinstance(error,KeyboardInterrupt) else 'FAILED',exception_type=type(error).__name__,exception=str(error))
            if record['exit_code'] in (-9,137):record['termination_note']='Resource/external kill possible; exact cause NOT VERIFIED'
            self.state['status']=record['status'];raise
        finally:
            record.update(wall_seconds=time.perf_counter()-started,sampled_peak_rss_mib=peak/1024 if peak else None,sampling_seconds=.05)
            atomic_json(self.path,self.state);atomic_json(self.session/'stage_results.json',self.state['stages'])
            print(record,flush=True)

    def note_environment(self,report):
        if report.get('status') not in ('PASS','PASS_WITH_ENVIRONMENT_WARNINGS'):raise ValueError('Environment gate blocked')
        pip=report.get('pip_check',{});code=report.get('pip_exit_code')
        if type(code) is not int or code not in (0,1) or pip.get('exit_code')!=code:raise ValueError('Missing/inconsistent original pip exit')
        if pip.get('status')!=('PASS' if code==0 else 'WARNING_UNRELATED'):raise ValueError('Pip conflict is not eligible')
        if report['status']!=('PASS' if code==0 else 'PASS_WITH_ENVIRONMENT_WARNINGS') or report.get('functional_smoke',{}).get('status')!='PASS':raise ValueError('Missing/inconsistent smoke outcome')
        self.state['environment']=report;atomic_json(self.path,self.state)

    def finalize(self,receipt,required):
        done={s['stage'] for s in self.state['stages'] if s['status']=='PASS'}
        if self.state['status']!='RUNNING' or not set(required)<=done or 'environment' not in self.state:raise ValueError('Incomplete evidence/session')
        if (self.session/'receipt.json').exists():raise ValueError('Receipt already exists')
        hashes={p.relative_to(self.session).as_posix():file_hash(p) for p in self.session.rglob('*')
                if p.is_file() and not runtime_cache(p.relative_to(self.session).as_posix()) and p.relative_to(self.session).as_posix() not in ('session_state.json','session_hashes.json','receipt.json')}
        atomic_json(self.session/'session_hashes.json',hashes)
        for name,wanted in hashes.items():
            if file_hash(self.session/name)!=wanted:raise ValueError('Evidence changed')
        receipt.update(status='COMPLETE',evidence_schema='e1-portable-evidence-v2',runtime_cache_policy='excluded, optional, never executed from CPU evidence',session_hash_index_sha256=file_hash(self.session/'session_hashes.json'),
                       environment_status=self.state['environment']['status'],pip_check=self.state['environment']['pip_check'])
        atomic_json(self.session/'receipt.json',receipt)
        self.state.update(status='COMPLETE',receipt_sha256=file_hash(self.session/'receipt.json'));atomic_json(self.path,self.state)
        return receipt
