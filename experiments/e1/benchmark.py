"""Benchmark sinh dữ liệu riêng, không train và không tự sinh toàn bộ 120k."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import time
import platform

import numpy as np

from .pipeline import generate,load_mnist_train,reconstruct,canonical_json,digest,file_hash,_raw_components
from .run import e0_bundle,write


def summarize_sampling(stats):
    groups=defaultdict(list)
    for s in stats:
        for key in ['overall','class/'+str(s['class_id']),'overlap/'+str(s['target_bin'] or 'single')]:groups[key].append(s)
    return {key:{'requested':len(v),'accepted':sum(s['accepted'] for s in v),
                 'attempts':sum(s['attempts'] for s in v),'seconds':sum(s['seconds'] for s in v),
                 'rejection_rate':sum(sum(s['rejected'].values()) for s in v)/sum(s['attempts'] for s in v),
                 'attempts_p10_p50_p90':np.quantile([s['attempts'] for s in v],[.1,.5,.9]).tolist()} for key,v in groups.items()}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--mnist-root',type=Path,required=True)
    parser.add_argument('--e0-zip',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    import torch
    torch.set_num_threads(1)
    cfg=json.loads(Path(__file__).with_name('config.json').read_text());t=time.perf_counter()
    registry,_,_=e0_bundle(args.e0_zip);sources={s.id:s for s in load_mnist_train(args.mnist_root,registry)}
    preflight=time.perf_counter()-t;reports=[]
    for divisor in (500,250,125):
        expected=None
        for repeat in range(2):
            _raw_components.cache_clear();started=time.perf_counter()
            rows,images,report=generate(sources,cfg,divisor=divisor);seconds=time.perf_counter()-started
            manifest=b''.join(canonical_json(r)+b'\n' for r in rows);sha=digest(manifest)
            if expected is not None and expected!=sha:raise ValueError('Repeated generation changed')
            expected=sha
            if report['status']!='PASS':raise ValueError('Incomplete benchmark; inspect sampling failures')
            replay_started=time.perf_counter()
            for row,image in zip(rows,images):
                if not np.array_equal(image,reconstruct(row,sources,cfg)):raise ValueError('Benchmark replay')
            reports.append({'divisor':divisor,'repeat':repeat,'samples':len(rows),'seconds':seconds,
                            'samples_per_second':len(rows)/seconds,'manifest_sha256':sha,
                            'replay_seconds':time.perf_counter()-replay_started,'replay_verified':len(rows),
                            'sampling':summarize_sampling(report['sampling_stats']),'rejected':report['rejected_attempts']})
            write(args.output/f'benchmark-{divisor}-{repeat}.json',reports[-1])
            print(divisor,repeat,len(rows),round(seconds,3),flush=True)
    largest=[r for r in reports if r['divisor']==125]
    estimates=[r['seconds']/r['samples']*120000 for r in largest]
    write(args.output/'report.json',{'preflight_seconds':preflight,'runs':reports,
          'forecast_120000_generation_seconds_range':estimates,
          'forecast_limitations':'Linear extrapolation only; excludes PNG writes, replay, QA, full-scale memory/I/O and training; not a Kaggle GPU measurement',
          'platform':platform.platform(),
          'source_hashes':{p.name:file_hash(p) for p in Path(__file__).parent.glob('*.py')},
          'config_sha256':digest(canonical_json(cfg)),'torch':torch.__version__,'threads':1,'training':'NOT RUN'})


if __name__=='__main__':main()
