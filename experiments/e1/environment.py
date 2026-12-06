"""Pip toàn môi trường không đồng nghĩa dependency E1; không tự sửa package."""
import argparse
from importlib import metadata
import json
from pathlib import Path
import re
import subprocess
import sys

CORE=('torch','numpy','pillow','nbformat','jsonschema','packaging')
UNRELATED={'bigframes','google-colab','dopamine-rl','moviepy','ydf','gradio'}


def normalized(name):return re.sub(r'[-_.]+','-',name).lower()


def dependency_closure(require_notebook=True):
    from packaging.requirements import Requirement
    pending=list(CORE)+(['ipython'] if require_notebook else []);seen=set();versions={}
    while pending:
        name=normalized(pending.pop())
        if name in seen:continue
        seen.add(name);dist=metadata.distribution(name);versions[name]=dist.version
        for text in dist.requires or []:
            req=Requirement(text)
            if req.marker and not req.marker.evaluate({'extra':''}):continue
            version=metadata.version(req.name)
            if req.specifier and not req.specifier.contains(version,prereleases=True):
                raise RuntimeError(f'E1 dependency mismatch: {name} requires {req}, installed {version}')
            pending.append(req.name)
    return seen,versions


def classify_pip(code,stdout,stderr,essential):
    """Chỉ warning khi mọi requester đều thuộc allowlist và ngoài closure E1."""
    if code==0:
        if stderr.strip() or stdout.strip()!='No broken requirements found.':
            return {'status':'BLOCKED','reason':'Unexpected pip output; not silently accepted','exit_code':code}
        return {'status':'PASS','exit_code':0,'conflicts':[]}
    conflicts=[]
    if code!=1 or stderr.strip():return {'status':'BLOCKED','exit_code':code,'reason':'Pip execution/stderr failure'}
    lines=[line.strip() for line in stdout.splitlines() if line.strip()]
    if not lines:return {'status':'BLOCKED','exit_code':code,'reason':'No parseable pip conflicts'}
    essential={normalized(n) for n in essential}
    for line in lines:
        match=re.fullmatch(r'([A-Za-z0-9_.-]+) (\S+) (?:has requirement .+, but you have .+\.|requires .+, which is not installed\.)',line)
        if match is None:return {'status':'BLOCKED','exit_code':code,'reason':'Unrecognized pip conflict','line':line}
        owner=normalized(match[1]);conflicts.append({'requester':owner,'line':line})
        if owner not in UNRELATED or owner in essential:
            return {'status':'BLOCKED','exit_code':code,'reason':'E1/unknown requester conflict','conflicts':conflicts}
    return {'status':'WARNING_UNRELATED','exit_code':code,'conflicts':conflicts,
            'reason':'Only known non-E1 requesters; proceed only after closure and functional smoke PASS'}


def functional_smoke(*,require_notebook=True,mode='pilot'):
    import io
    import numpy as np
    from PIL import Image,ImageFont
    import torch
    import nbformat
    import jsonschema
    from overlap_digits.models import CapsNet,capsule_lengths
    from overlap_digits.losses import MarginLoss
    import overlap_digits.models as models
    if not Path(models.__file__).resolve().is_relative_to((Path.cwd()/'src').resolve()):raise RuntimeError('Wrong model module path')
    torch.set_num_threads(1);torch.manual_seed(42)
    array=np.zeros((36,36),np.float32);tensor=torch.from_numpy(array);tensor[0,0]=1
    if array[0,0]!=1:raise RuntimeError('NumPy/PyTorch bridge failed')
    buf=io.BytesIO();Image.fromarray(np.rint(array*255).astype(np.uint8)).save(buf,format='PNG')
    with Image.open(io.BytesIO(buf.getvalue())) as im:
        if im.size!=(36,36) or im.mode!='L':raise RuntimeError('Pillow PNG contract')
    ImageFont.load_default(size=14)
    import torch.nn.functional as F
    theta=torch.eye(2,3)[None];grid=F.affine_grid(theta,(1,1,36,36),align_corners=False)
    F.grid_sample(tensor[None,None],grid,align_corners=False)
    nbformat.validate(nbformat.v4.new_notebook());jsonschema.validate({'x':1},{'type':'object','required':['x']})
    if require_notebook:
        from IPython.display import Image as DisplayImage
        DisplayImage(data=buf.getvalue())
    model=CapsNet();optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    images=torch.rand(1,1,36,36);capsules=model(images)
    if capsules.shape!=(1,65,16):raise RuntimeError('DigitCaps contract mismatch')
    scores=capsule_lengths(capsules);loss=MarginLoss()(scores,torch.tensor([0]))
    if scores.shape!=(1,65) or not torch.isfinite(scores).all() or not torch.isfinite(loss):raise FloatingPointError('Smoke forward nonfinite')
    loss.backward()
    if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):raise FloatingPointError('Smoke gradient invalid')
    candidate=next(p for p in model.parameters() if torch.count_nonzero(p.grad)>0);before=candidate.detach().clone()
    optimizer.step()
    if any(not torch.isfinite(p).all() for p in model.parameters()):raise FloatingPointError('Smoke optimizer nonfinite weights')
    if torch.equal(before,candidate):raise FloatingPointError('Smoke optimizer unchanged')
    gpu='NOT RUN: pilot mode'
    if mode=='benchmark':
        from .train import cuda_preflight
        cuda_preflight()
        x=torch.ones(4,4,device='cuda:0',requires_grad=True);(x@x).sum().backward();torch.cuda.synchronize(0)
        if not torch.isfinite(x.grad).all():raise FloatingPointError('CUDA smoke gradient')
        gpu='PASS basic CUDA operations; not the full T4 benchmark'
    return {'status':'PASS','CPU':'one random tensor fixture forward/backward/Adam step; not dataset training',
            'notebook_display':'PASS' if require_notebook else 'NOT CHECKED','CUDA':gpu}


def gate(output,*,require_notebook=True,mode='pilot'):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    process=subprocess.run([sys.executable,'-m','pip','check'],capture_output=True,text=True)
    (output/'pip-check.stdout.txt').write_text(process.stdout,encoding='utf-8')
    (output/'pip-check.stderr.txt').write_text(process.stderr,encoding='utf-8')
    report={'status':'RUNNING','pip_exit_code':process.returncode,'pip_stdout':'pip-check.stdout.txt','pip_stderr':'pip-check.stderr.txt'}
    path=output/'report.json'
    path.write_text(json.dumps(report,indent=2),encoding='utf-8')
    try:
        closure,versions=dependency_closure(require_notebook)
        report.update(essential_versions=versions,pip_check=classify_pip(process.returncode,process.stdout,process.stderr,closure))
        if report['pip_check']['status']=='BLOCKED':raise RuntimeError('Global pip result is not eligible for unrelated warning')
        report['functional_smoke']=functional_smoke(require_notebook=require_notebook,mode=mode)
        if report['functional_smoke'].get('status')!='PASS':raise RuntimeError('Functional smoke did not PASS')
        report['status']='PASS_WITH_ENVIRONMENT_WARNINGS' if process.returncode else 'PASS'
    except BaseException as error:
        report.update(status='BLOCKED',exception_type=type(error).__name__,exception=str(error));raise
    finally:path.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2));return report


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--mode',choices=['pilot','benchmark'],default='pilot')
    parser.add_argument('--without-notebook',action='store_true',help='Local CLI diagnostic only; Kaggle notebook never uses this flag')
    args=parser.parse_args();gate(args.output,require_notebook=not args.without_notebook,mode=args.mode)


if __name__=='__main__':main()
