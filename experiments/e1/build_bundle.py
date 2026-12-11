"""Đóng gói code whitelist cho Kaggle; không bao gồm dữ liệu, checkpoint hay Secrets."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from .pipeline import BASE_COMMIT,file_hash


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True,type=Path);parser.add_argument('--source-only',action='store_true',help='Build the pinned source ZIP without regenerating other notebooks')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    root=Path(__file__).resolve().parents[2]
    files=list((root/'src/overlap_digits').rglob('*.py'))+list(Path(__file__).parent.glob('*.py'))
    files += [Path(__file__).with_name(n) for n in ['config.json','sources.json','README.md','QA_POLICY.md','QA_FINDINGS.md','KAGGLE_T4.md','windows_acceptance_evidence.json','E1_KAGGLE_TRAINING_WINDOWS_EVIDENCE.md']]
    files += [root/'tests'/n for n in ['test_e1_pipeline.py','test_e1_qa.py','test_e1_t4.py','test_e1_inputs.py','test_e1_environment.py','test_e1_execution.py','test_e1_direct.py','test_e1_replay.py','test_e1_kaggle_dataset_verify.py','test_e1_kaggle_training_notebook.py','test_e1_kaggle_windows_acceptance.py','test_e1_kaggle_windows_notebook.py']]
    if len(files)!=len(set(files)):raise ValueError('Duplicate bundle source')
    if any(p.is_symlink() or not p.resolve().is_relative_to(root) for p in files):raise ValueError('Linked/outside source refused')
    manifest={'base_commit':BASE_COMMIT,'files':{p.relative_to(root).as_posix():file_hash(p) for p in sorted(files)}}
    target=args.output/'e1-source.zip'
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for p in sorted(files):
            info=zipfile.ZipInfo(p.relative_to(root).as_posix(),date_time=(2026,12,2,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
            archive.writestr(info,p.read_bytes())
        info=zipfile.ZipInfo('source_manifest.json',date_time=(2026,12,2,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
        manifest_raw=json.dumps(manifest,sort_keys=True).encode()
        archive.writestr(info,manifest_raw)
    pin=file_hash(target)
    if args.source_only:
        (args.output/'source_manifest.json').write_bytes(manifest_raw)
        (args.output/'source_zip_sha256.txt').write_text(pin+'  e1-source.zip\n',encoding='ascii')
        print(json.dumps({'source_zip':str(target),'sha256':pin,'source_manifest_sha256':hashlib.sha256(manifest_raw).hexdigest()}))
        return
    def code(text):return {'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':text.splitlines(True)}
    cells=[{'cell_type':'markdown','metadata':{},'source':[
        '# E1 — MNIST / augmentation / overlap\n',
        'Default: pilot only. GPU training NOT RUN by Codex. Keep E0 and all test sets locked.\n',
        'Attach private code ZIP, original MNIST train gzip files and pinned E0 dataset ZIP. Select one T4 before benchmark.\n',
        'Large training requires owner QA approval bound to generated Manifest SHA. Do not tune on real-dev/test.\n']}]
    cells.append(code(f'''from pathlib import Path
import os, hashlib, json, zipfile, uuid, datetime, subprocess, sys, shutil
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
CODE_ZIP=Path('/kaggle/input/e1-code/e1-source.zip')
EXPECTED_CODE_SHA='{pin}'
MNIST=Path('/kaggle/input/mnist-raw')  # only train gzip files required
E0_ZIP=Path('/kaggle/input/e0-data/dataset-39000-v1.zip')
MODE='pilot'  # pilot, benchmark, train, resume
FULL_DATASET=False
APPROVAL=None  # external owner approval JSON bound to full Manifest hash
RESUME_INPUT=None  # prior run directory containing best.pt, last.pt and artifact_hashes.json
REAL_DEV=None  # optional locked QA/PH real-v2 root; never real-test
SESSION=Path('/kaggle/working')/('e1-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8])
SESSION.mkdir(exist_ok=False)
'''))
    cells.append(code('''if MODE not in {'pilot','benchmark','train','resume'}: raise ValueError('Unknown mode')
if hashlib.sha256(CODE_ZIP.read_bytes()).hexdigest()!=EXPECTED_CODE_SHA: raise ValueError('Wrong source ZIP')
CODE=SESSION/'code'; CODE.mkdir()
with zipfile.ZipFile(CODE_ZIP) as archive:
    names=archive.namelist()
    if len(names)!=len(set(names)): raise ValueError('Duplicate source entry')
    for name in names:
        target=(CODE/name).resolve()
        if not target.is_relative_to(CODE.resolve()) or target==CODE.resolve(): raise ValueError('Unsafe ZIP')
        target.parent.mkdir(parents=True,exist_ok=True); target.write_bytes(archive.read(name))
manifest=json.loads((CODE/'source_manifest.json').read_text())
for name,wanted in manifest['files'].items():
    if hashlib.sha256((CODE/name).read_bytes()).hexdigest()!=wanted: raise ValueError('Source changed')
env=os.environ.copy(); env['PYTHONPATH']=str(CODE/'src')+os.pathsep+str(CODE)
def run_stage(name,args):
    with (SESSION/(name+'.log')).open('w') as log:
        result=subprocess.run([sys.executable,'-B',*args],cwd=CODE,env=env,stdout=log,stderr=subprocess.STDOUT)
    print(name,'exit',result.returncode)
    if result.returncode: raise RuntimeError('Stage failed; inspect original log: '+name)
run_stage('unit',['-m','unittest','discover','-s','tests','-p','test_e1*.py','-v'])
if MODE!='pilot':
    run_stage('gpu_preflight',['-c','from experiments.e1.train import cuda_preflight; print(cuda_preflight())'])
'''))
    cells.append(code('''if FULL_DATASET and MODE=='pilot': raise ValueError('Review small pilot first; do not allocate 120000 casually')
if FULL_DATASET and shutil.disk_usage(SESSION).free < 3*1024**3: raise RuntimeError('Insufficient disk; no silent subset')
DATA=SESSION/'data'
run_stage('data',['-m','experiments.e1.run','--mnist-root',str(MNIST),'--e0-zip',str(E0_ZIP),
                  '--output',str(DATA),'--divisor','1' if FULL_DATASET else '500'])
report=json.loads((DATA/'report.json').read_text()); print({k:report[k] for k in ['status','requested','produced','rejection_rate','generation_seconds']})
from IPython.display import display,Image
display(Image(filename=str(DATA/'montage.png')))
print('Human QA remains pending until owner checks images and approves this Manifest SHA:',report['manifest_sha256'])
'''))
    cells.append(code('''RUN_ID=SESSION.name
OUTPUT=SESSION/RUN_ID
if MODE in {'train','resume'}:
    if not FULL_DATASET or APPROVAL is None: raise ValueError('Full dataset + owner approval required; no CPU/full fallback')
if MODE=='resume':
    if RESUME_INPUT is None: raise ValueError('Provide prior run, do not invent checkpoint')
    previous=Path(RESUME_INPUT); RUN_ID=previous.name; OUTPUT=SESSION/RUN_ID
    old_hashes=json.loads((previous/'artifact_hashes.json').read_text())
    for name in ['best.pt','last.pt']:
        if hashlib.sha256((previous/name).read_bytes()).hexdigest()!=old_hashes[name]: raise ValueError('Resume hash')
    shutil.copytree(previous,OUTPUT)  # copy only; original artifact remains read-only
if MODE!='pilot':
    args=['-m','experiments.e1.train','--data',str(DATA),'--e0-zip',str(E0_ZIP),'--output',str(OUTPUT)]
    if MODE in {'train','resume'}:args+=['--train','--approval',str(APPROVAL)]
    if MODE=='resume':args+=['--resume',str(OUTPUT/'last.pt')]
    run_stage(MODE,args)
    print('Benchmark/checkpoints/history are in',OUTPUT)
    if (OUTPUT/'history.json').exists():
        import matplotlib.pyplot as plt
        history=json.loads((OUTPUT/'history.json').read_text())
        plt.plot([r['epoch'] for r in history],[r['train']['all_label_accuracy'] for r in history],label='train')
        plt.plot([r['epoch'] for r in history],[r['validation']['all_label_accuracy'] for r in history],label='synthetic validation')
        plt.legend();plt.xlabel('epoch');plt.ylabel('all-label accuracy');plt.show()
print('Save/download SESSION artifacts privately before ending runtime. No synthetic test or real-test evaluation.')
'''))
    cells.append(code('''if MODE in {'train','resume'} and (OUTPUT/'best.pt').is_file():
    run_stage('selected_validation',['-m','experiments.e1.evaluate_synthetic','--checkpoint',str(OUTPUT/'best.pt'),
              '--e0-zip',str(E0_ZIP),'--output',str(SESSION/'selected-validation')])
    if REAL_DEV is not None:
        run_stage('real_dev_diagnostic',['-m','experiments.e1.evaluate_real','--checkpoint',str(OUTPUT/'best.pt'),
                  '--real-dev',str(REAL_DEV),'--output',str(SESSION/'real-dev-diagnostic')])
    print('Selected by synthetic validation only. Real-dev is diagnostic, not an epoch/config selection signal.')
'''))
    for index,cell in enumerate(cells):cell['id']=f'e1-cell-{index:02d}'
    notebook={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},'cells':cells}
    path=Path(__file__).with_name('E1_Kaggle.ipynb');path.write_text(json.dumps(notebook,indent=2),encoding='utf-8')
    from .t4_notebook import make_notebook
    manifest_pin=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    Path(__file__).with_name('E1_T4_Benchmark.ipynb').write_text(json.dumps(make_notebook(pin,manifest_pin),indent=2),encoding='utf-8')
    (args.output/'source_zip_sha256.txt').write_text(pin+'  e1-source.zip\n',encoding='ascii')
    print(json.dumps({'source_zip':str(target),'sha256':pin,'notebook':str(path)}))


if __name__=='__main__':main()
