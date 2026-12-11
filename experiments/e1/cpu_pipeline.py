"""CPU preparation + pilot: một reader đã verify, không ZIP/GZIP repack."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import time
from types import SimpleNamespace

from .execution import atomic_json
from .inputs import E0Reader,prepare_mnist
from .run import execute
from .t4_benchmark import verify_pilot


class Progress:
    def __init__(self,path):
        self.path=Path(path);self.state={'status':'RUNNING','phases':[]};self.started=time.perf_counter();self.deadline=float('inf');self.last=0
        atomic_json(self.path,self.state)
    def event(self,**data):
        if time.perf_counter()>self.deadline:raise TimeoutError('CPU subphase budget exceeded')
        self.state['progress']=data
        now=time.perf_counter()
        if now-self.last>=1 or data.get('done')==data.get('total'):
            atomic_json(self.path,self.state);print(json.dumps(data),flush=True);self.last=now
    @contextmanager
    def phase(self,name,budget_seconds=600):
        record={'name':name,'status':'RUNNING','budget_seconds':budget_seconds};self.state['phases'].append(record);started=time.perf_counter();self.deadline=started+budget_seconds;atomic_json(self.path,self.state)
        print(json.dumps({'phase':name,'status':'RUNNING'}),flush=True)
        try:
            yield
            if time.perf_counter()>self.deadline:raise TimeoutError('CPU subphase budget exceeded')
        except BaseException as error:
            record.update(status='INTERRUPTED' if isinstance(error,KeyboardInterrupt) else 'FAILED',exception_type=type(error).__name__,exception=str(error))
            self.state['status']=record['status'];raise
        else:record['status']='PASS'
        finally:
            record['seconds']=time.perf_counter()-started;atomic_json(self.path,self.state)
            self.deadline=float('inf')
            print(json.dumps(record),flush=True)
    def finish(self):
        if self.state['status']!='RUNNING' or not self.state['phases'] or any(p['status']!='PASS' for p in self.state['phases']):raise ValueError('Incomplete CPU phases')
        self.state.update(status='COMPLETE',seconds=time.perf_counter()-self.started);atomic_json(self.path,self.state)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--e0-input',type=Path,required=True)
    parser.add_argument('--mnist-images',type=Path,required=True);parser.add_argument('--mnist-labels',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False);progress=Progress(args.output/'progress.json')
    store=None
    try:
        with progress.phase('E0_full_verification',3600):
            store=E0Reader(args.e0_input,progress=progress.event,audit_train_val=True)
        with progress.phase('MNIST_direct_preparation',180):
            mnist,mnist_report=prepare_mnist(args.mnist_images,args.mnist_labels,args.output/'mnist-descriptor')
        with progress.phase('pilot_generation_audit_replay',900):
            options=SimpleNamespace(e0_zip=args.e0_input,mnist_root=mnist,output=args.output/'pilot',
                config=Path(__file__).with_name('config.json'),real_dev=None,divisor=500,skip_e0_pixel_audit=False)
            report=execute(options,store=store)
        with progress.phase('independent_pilot_replay',300):
            _,_,verification=verify_pilot(args.output/'pilot',mnist,None,registry_file=args.output/'pilot/source_registry.json')
        progress.finish()
        atomic_json(args.output/'receipt.json',{'status':'PASS','E0':store.provenance,'MNIST':mnist_report,
            'e0_path':str(args.e0_input),'mnist_path':str(mnist),'pilot_path':str(args.output/'pilot'),
            'verification':verification,'timings':progress.state,'manifest_sha256':report['manifest_sha256'],
            'repacked_files':0,'GPU':'NOT RUN','training':'NOT RUN','human_qa':'PENDING'})
    finally:
        if store is not None:store.close()


if __name__=='__main__':main()
