"""Sinh notebook chỉ có pilot/benchmark; không có đường gọi train lớn."""
import json


def make_notebook(pin,manifest_pin=''):
    def cell(source):return {'cell_type':'code','metadata':{},'source':source.splitlines(True),'execution_count':None,'outputs':[]}
    cells=[{'cell_type':'markdown','metadata':{},'source':[
        '# E1 — pilot + một T4, không train lớn\n',
        'GPU benchmark hiện NOT RUN. Attach private inputs; MODE=pilot mặc định.\n',
        'Không dùng synthetic-test/real-test. Benchmark có 2 warmup + 10 optimizer steps, không train epoch hoặc tạo checkpoint.\n']}]
    cells.append(cell(f'''from pathlib import Path
import os,sys,json,hashlib,zipfile,subprocess,time,uuid,datetime,shutil
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['CUDA_VISIBLE_DEVICES']='0'  # Chỉ một thiết bị, kể cả runtime cấp hai GPU.
MODE='pilot'  # Chỉ pilot hoặc benchmark. Không có train/resume/full dataset.
DATA_BENCHMARK=False  # True: thêm 240/480/960, mỗi subset hai lượt; không tạo 120k.
if MODE=='pilot':os.environ['CUDA_VISIBLE_DEVICES']=''  # CPU preparation cannot initialize CUDA.
CODE_ZIP=None  # Archive hoặc folder có source_manifest.json.
MNIST_ROOT=None  # Chỉ dùng nếu hai file ở cùng folder.
MNIST_IMAGES=None  # IDX raw hoặc gzip; có thể ở hai thư mục riêng.
MNIST_LABELS=None
CPU_EVIDENCE=None  # Completed SESSION folder under /kaggle/input or /kaggle/working; never execute saved code.
E0_ZIP=None  # Archive gốc hoặc folder có dataset_lock.json.
EXPECTED_CODE_SHA='{pin}'
EXPECTED_SOURCE_MANIFEST_SHA='{manifest_pin}'
SESSION=Path('/kaggle/working')/('e1-t4-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8])
if MODE not in {{'pilot','benchmark'}}:raise ValueError('Only pilot/benchmark permitted')
if MODE=='benchmark' and CPU_EVIDENCE is None:raise ValueError('Complete CPU pilot first; attach CPU_EVIDENCE')
if MODE=='benchmark' and DATA_BENCHMARK:raise ValueError('Generation benchmark belongs to CPU phase only')
if not Path('/kaggle/input').is_dir():raise RuntimeError('Run this notebook in Kaggle, not local CPU training')
SESSION.mkdir(exist_ok=False)
(SESSION/'session_state.json').write_text(json.dumps({{'status':'PREPARING_INPUTS','stages':[],'mode':MODE}}))
'''))
    cells.append(cell('''def resolve_input(value,names,marker=None):
    if value is not None:
        path=Path(value)
        if not path.exists() or not path.resolve().is_relative_to(Path('/kaggle/input').resolve()):raise ValueError('Input must stay under /kaggle/input')
        return path
    matches=sorted({p for name in names for p in Path('/kaggle/input').rglob(name) if p.is_file()})
    if marker is not None:matches=sorted(set(matches)|{p.parent for p in Path('/kaggle/input').rglob(marker) if p.is_file()})
    if globals().get('MODE')=='benchmark' and globals().get('CPU_EVIDENCE') is not None:
        saved=Path(CPU_EVIDENCE).resolve()
        matches=[p for p in matches if not p.resolve().is_relative_to(saved)]  # Saved code is evidence, not a second active source input.
    if len(matches)!=1:raise ValueError('Expected exactly one '+str(names)+'; set explicit path from Input panel; matches='+str(matches))
    path=matches[0]
    if not path.resolve().is_relative_to(Path('/kaggle/input').resolve()):raise ValueError('Discovered input escapes mount')
    return path
CODE_ZIP=resolve_input(CODE_ZIP,['e1-source.zip','e1-source.zip.bin'],'source_manifest.json')
if MODE=='pilot':E0_ZIP=resolve_input(E0_ZIP,['dataset-39000-v1.zip','dataset-39000-v1.zip.bin'],'dataset_lock.json')
else:
    CPU_EVIDENCE=Path(CPU_EVIDENCE)
    if not CPU_EVIDENCE.is_dir() or not any(CPU_EVIDENCE.resolve().is_relative_to(Path(base).resolve()) for base in ['/kaggle/input','/kaggle/working']):raise ValueError('CPU evidence must be a completed SESSION folder under input/working')
if MNIST_ROOT is not None:
    if MNIST_IMAGES is not None or MNIST_LABELS is not None:raise ValueError('Choose MNIST_ROOT or separate files')
    root=Path(MNIST_ROOT)
    if not root.resolve().is_relative_to(Path('/kaggle/input').resolve()):raise ValueError('MNIST_ROOT escapes input mount')
    def choose_mnist(name):
        found=[p for p in [root/name,root/(name+'.gz'),root/name.replace('-idx','.idx'),root/(name.replace('-idx','.idx')+'.gz')] if p.is_file()]
        if len(found)!=1:raise ValueError('Ambiguous/missing MNIST input')
        return found[0]
    MNIST_IMAGES=choose_mnist('train-images-idx3-ubyte');MNIST_LABELS=choose_mnist('train-labels-idx1-ubyte')
else:
    MNIST_IMAGES=resolve_input(MNIST_IMAGES,['train-images-idx3-ubyte','train-images-idx3-ubyte.gz','train-images.idx3-ubyte','train-images.idx3-ubyte.gz'])
    MNIST_LABELS=resolve_input(MNIST_LABELS,['train-labels-idx1-ubyte','train-labels-idx1-ubyte.gz','train-labels.idx1-ubyte','train-labels.idx1-ubyte.gz'])
if shutil.disk_usage(SESSION).free<1024**3:raise OSError('Need 1 GiB before source extraction/input repack')
CODE=SESSION/'code';CODE.mkdir()
def install_source(names,read):
    if len(names)!=len(set(names)):raise ValueError('Duplicate source entry')
    raw_manifest=read('source_manifest.json')
    if hashlib.sha256(raw_manifest).hexdigest()!=EXPECTED_SOURCE_MANIFEST_SHA:raise ValueError('Source Manifest does not match this notebook; update source input and notebook together')
    manifest=json.loads(raw_manifest)
    if set(names)!=set(manifest['files'])|{'source_manifest.json'}:raise ValueError('Unexpected source entries')
    for name in names:
        path=(CODE/name).resolve()
        if not path.is_relative_to(CODE.resolve()) or path==CODE.resolve():raise ValueError('Unsafe source path')
        raw=read(name)
        if name!='source_manifest.json' and hashlib.sha256(raw).hexdigest()!=manifest['files'][name]:raise ValueError('Source file hash')
        path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(raw)
if CODE_ZIP.is_file():
    if hashlib.sha256(CODE_ZIP.read_bytes()).hexdigest()!=EXPECTED_CODE_SHA:raise ValueError('Source ZIP SHA mismatch')
    with zipfile.ZipFile(CODE_ZIP) as archive:install_source(archive.namelist(),archive.read)
    source_receipt={'format':'original_archive','original_zip_sha256':'PASS','payload_sha256':'PASS'}
else:
    if CODE_ZIP.is_symlink() or getattr(CODE_ZIP,'is_junction',lambda:False)():raise ValueError('Linked source root refused')
    if any(p.is_symlink() or getattr(p,'is_junction',lambda:False)() for p in CODE_ZIP.rglob('*')):raise ValueError('Source symlink/junction refused')
    files={p.relative_to(CODE_ZIP).as_posix():p for p in CODE_ZIP.rglob('*') if p.is_file()}
    install_source(list(files),lambda name:files[name].read_bytes())
    source_receipt={'format':'extracted_directory','original_zip_sha256':'NOT VERIFIED: original ZIP unavailable','payload_sha256':'PASS'}
sys.path[:0]=[str(CODE),str(CODE/'src')]
env=os.environ.copy();env['PYTHONPATH']=str(CODE/'src')+os.pathsep+str(CODE)
env['OMP_NUM_THREADS']='1';env['MKL_NUM_THREADS']='1'
from experiments.e1.execution import StageRunner,validate_gpu_report
import experiments.e1.execution as execution_module
if not Path(execution_module.__file__).resolve().is_relative_to(CODE.resolve()):raise RuntimeError('Old module cache; restart runtime and Run All')
runner=StageRunner(SESSION,CODE,env)
def run_stage(name,args,timeout=600):
    runner.run(name,[sys.executable,'-B',*args],timeout=timeout)
run_stage('environment_gate',['-m','experiments.e1.environment','--output',str(SESSION/'environment'),'--mode',MODE])
environment_report=json.loads((SESSION/'environment/report.json').read_text())
runner.note_environment(environment_report)
print('GLOBAL pip check:',environment_report['pip_check'],'actual exit:',environment_report['pip_exit_code'])
run_stage('unit',['-m','unittest','discover','-s','tests','-p','test_e1*.py','-v'])
if MODE=='benchmark':run_stage('gpu_preflight',['-c','import torch; from experiments.e1.train import cuda_preflight; print(cuda_preflight()); assert torch.cuda.device_count()==1'])
'''))
    cells.append(cell('''if MODE=='pilot':
    run_stage('cpu_pipeline',['-m','experiments.e1.cpu_pipeline','--e0-input',str(E0_ZIP),
              '--mnist-images',str(MNIST_IMAGES),'--mnist-labels',str(MNIST_LABELS),'--output',str(SESSION/'cpu')],timeout=5400)
    cpu=json.loads((SESSION/'cpu/receipt.json').read_text())
    if cpu['status']!='PASS' or cpu['E0']['payload_sha256']!='PASS' or cpu['repacked_files']!=0:raise ValueError('CPU preparation incomplete')
    DATA=SESSION/'cpu/pilot';MNIST_ROOT=Path(cpu['mnist_path'])
    input_receipt={'source':source_receipt,'source_manifest_sha256':EXPECTED_SOURCE_MANIFEST_SHA,'e0':cpu['E0'],'mnist':cpu['MNIST']}
    report=json.loads((DATA/'report.json').read_text())
    from IPython.display import Image,display
    display(Image(filename=str(DATA/'montage.png')))
    print('CPU preparation complete; Human QA remains PENDING. Save private SESSION before GPU phase.')
    if DATA_BENCHMARK:
        run_stage('generation_benchmark',['-m','experiments.e1.benchmark','--mnist-root',str(MNIST_ROOT),
                  '--e0-zip',str(E0_ZIP),'--output',str(SESSION/'generation-benchmark')],timeout=1800)
else:
    run_stage('cpu_evidence',['-c','import sys; from experiments.e1.t4_benchmark import verify_cpu_evidence; print(verify_cpu_evidence(sys.argv[1]))',str(CPU_EVIDENCE)],timeout=300)
    raw_script="""from pathlib import Path
import sys,json
from experiments.e1.inputs import prepare_mnist
root,receipt=prepare_mnist(Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]))
(Path(sys.argv[3])/'receipt.json').write_text(json.dumps({'mnist_path':str(root),'MNIST':receipt},indent=2))
"""
    run_stage('raw_prepare',['-c',raw_script,str(MNIST_IMAGES),str(MNIST_LABELS),str(SESSION/'raw')],timeout=300)
    raw=json.loads((SESSION/'raw/receipt.json').read_text());MNIST_ROOT=Path(raw['mnist_path'])
    DATA=CPU_EVIDENCE/'cpu/pilot';report=json.loads((DATA/'report.json').read_text())
    input_receipt={'source':source_receipt,'CPU_evidence':str(CPU_EVIDENCE),'MNIST':raw['MNIST'],
                   'E0_images_used_on_GPU':False,'E0_full_payload_scope':'verified in CPU evidence, not reused as an unchecked input cache'}
(SESSION/'input_receipt.json').write_text(json.dumps(input_receipt,indent=2))
'''))
    cells.append(cell('''if MODE=='benchmark':
    run_stage('t4_benchmark',['-m','experiments.e1.t4_benchmark','--data',str(DATA),'--mnist-root',str(MNIST_ROOT),
              '--cpu-evidence',str(CPU_EVIDENCE),'--output',str(SESSION/'t4-results')],timeout=900)
    gpu=json.loads((SESSION/'t4-results/gpu_benchmark.json').read_text())
    validate_gpu_report(gpu)
    print(json.dumps(gpu,indent=2))
else:print('GPU BENCHMARK NOT RUN: MODE=pilot')
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
receipt={'run_id':SESSION.name,'mode':MODE,'expected_source_zip_sha256':EXPECTED_CODE_SHA,
         'input_verification':input_receipt,'manifest_sha256':report['manifest_sha256'],'human_qa':'PENDING',
         'full_dataset_generated':False,'epoch_training':'NOT RUN','gpu_benchmark':'PASS' if MODE=='benchmark' else 'NOT RUN'}
required=['environment_gate','unit']
if MODE=='pilot':required+=['cpu_pipeline']
else:required+=['gpu_preflight','cpu_evidence','raw_prepare','t4_benchmark']
if DATA_BENCHMARK:required+=['generation_benchmark']
receipt=runner.finalize(receipt,required)
print(json.dumps(receipt,indent=2));print('Download this private output directory:',SESSION)
print('Keep stdout, stage logs, gpu_benchmark.json, receipt and hashes; no E1 accuracy claimed.')
'''))
    for i,c in enumerate(cells):c['id']=f'e1-t4-{i:02d}'
    return {'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}},'cells':cells}
