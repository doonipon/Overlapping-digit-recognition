"""Đánh giá checkpoint cố định trên validation E0; không mở test.jsonl/test PNG."""
import argparse
import torch

from overlap_digits.e0_adapter import ExperimentalE0Session, GLOBAL_CONFIG
from overlap_digits.models import CapsNet
from overlap_digits.training.checkpoint import load_model_for_inference
from overlap_digits.inference import P04_PREPROCESSING
from .train import PngData,evaluate
from .pipeline import MAPPING,file_hash
from .run import e0_bundle,write


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True)
    p.add_argument('--e0-zip',required=True);p.add_argument('--output',required=True)
    p.add_argument('--e0',action='store_true');args=p.parse_args()
    from pathlib import Path
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    _,rows,lock=e0_bundle(args.e0_zip);torch.set_num_threads(2)
    if args.e0:model=ExperimentalE0Session.from_e0_checkpoint(args.checkpoint,preprocessing_config=dict(GLOBAL_CONFIG)).model
    else:
        if Path(args.checkpoint).name!='best.pt':raise ValueError('Use already selected best checkpoint')
        model=CapsNet();load_model_for_inference(args.checkpoint,model=model,device='cpu',
                     class_mapping_version=MAPPING,input_size=[1,36,36],preprocessing=dict(P04_PREPROCESSING))
    for row in rows['val']:row['png_sha256']=lock['file_sha256'][row['image_path']]
    data=PngData(rows['val'],root=Path(args.e0_zip)) if Path(args.e0_zip).is_dir() else PngData(rows['val'],zip_path=args.e0_zip)
    result,truth,pred=evaluate(model,data,{'model_seed':42,'batch_size':8},'cpu')
    result.update(checkpoint_sha256=file_hash(args.checkpoint),test_samples_used=0,
                  validation_manifest_sha256=lock['manifest_hashes']['val'])
    write(out/'report.json',result);write(out/'predictions.json',[{'sample_id':r['sample_id'],'true_class_id':t,'pred_class_id':g} for r,t,g in zip(rows['val'],truth,pred)])
    print(result['overall'])


if __name__=='__main__':main()
