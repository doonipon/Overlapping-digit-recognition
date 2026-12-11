"""Chẩn đoán E0/E1 trên đúng 100 real-dev sau khi checkpoint đã cố định."""
import argparse
import json
from pathlib import Path
import time

import torch

from overlap_digits.e0_adapter import ExperimentalE0Session
from overlap_digits.models import CapsNet, capsule_lengths
from overlap_digits.training.checkpoint import load_model_for_inference
from overlap_digits.inference import P04_PREPROCESSING
from overlap_digits.preprocessing import PreprocessingConfig, preprocess_image
from .pipeline import file_hash, MAPPING
from .train import metric_report
from .run import write

REAL_MANIFEST_SHA='b6f01f7bcdfcfd13f174a80953791c52b2deb3434a014a6e8fa821c4ad36c977'
REAL_CONFIG_SHA='08e87cb3f00d3b2694dc888c079bc372f60115986d156dbd4a370dd30a0f9430'
SPLIT_LOCK_SHA='553ba5ae9c968f05fed600befe505670fd3dc01674b0616c372efe57ae028a0a'


def locked_real_dev(root):
    root=Path(root).resolve()
    if file_hash(root/'final-val.jsonl')!=REAL_MANIFEST_SHA or file_hash(root/'locked-preprocessing-real-v2.json')!=REAL_CONFIG_SHA:
        raise ValueError('Real-dev Manifest/config changed')
    if file_hash(root/'.p06-split-real-v2.json')!=SPLIT_LOCK_SHA:raise ValueError('Real split lock changed')
    lock=json.loads((root/'.p06-split-real-v2.json').read_text())
    rows=[json.loads(line) for line in (root/'final-val.jsonl').read_text().splitlines()]
    if len(rows)!=100:raise ValueError('Real-dev count')
    for row in rows:
        path=(root/row['image_path']).resolve()
        if not path.is_relative_to(root) or path.parent.name not in {'qa','ph'} or row['split']!='val':raise ValueError('Real-test blocked')
        if file_hash(path)!=lock['verification'][row['sample_id']]['sha256']:raise ValueError('Real-dev image hash')
    return rows,PreprocessingConfig(**json.loads((root/'locked-preprocessing-real-v2.json').read_bytes()))


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True,type=Path)
    p.add_argument('--real-dev',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--e0',action='store_true');args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    rows,cfg=locked_real_dev(args.real_dev);torch.set_num_threads(2)
    if args.e0:
        model=ExperimentalE0Session.from_e0_checkpoint(args.checkpoint,preprocessing_config=cfg.to_dict()).model
    else:
        model=CapsNet();load_model_for_inference(args.checkpoint,model=model,device='cpu',
                     class_mapping_version=MAPPING,input_size=[1,36,36],preprocessing=dict(P04_PREPROCESSING))
        if args.checkpoint.name!='best.pt':raise ValueError('Evaluate already selected best.pt, never choose epoch on real-dev')
    model.eval();truth=[];pred=[];times=[];predictions=[]
    with torch.inference_mode():
        for row in rows:
            image=preprocess_image(args.real_dev/row['image_path'],cfg)[None]
            started=time.perf_counter();scores=capsule_lengths(model(image));times.append(time.perf_counter()-started)
            if not torch.isfinite(scores).all():raise FloatingPointError('Nonfinite scores')
            guess=int(scores.argmax(1).item());truth.append(row['class_id']);pred.append(guess)
            predictions.append({'sample_id':row['sample_id'],'true_class_id':row['class_id'],'pred_class_id':guess})
    report=metric_report(truth,pred,rows)
    report.update(checkpoint_sha256=file_hash(args.checkpoint),manifest_sha256=REAL_MANIFEST_SHA,
                  config_sha256=REAL_CONFIG_SHA,median_cpu_seconds=sorted(times)[len(times)//2],
                  test_samples_used=0,checkpoint_selection='synthetic validation only; real-dev diagnostic',
                  environment={'torch':torch.__version__,'device':'cpu','threads':2})
    write(args.output/'report.json',report);write(args.output/'predictions.json',predictions)
    print(json.dumps(report['overall']))


if __name__=='__main__':main()
