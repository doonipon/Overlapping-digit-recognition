"""Bộ QA chỉ đọc pilot; quyết định của người xem tách khỏi chẩn đoán số học."""
import argparse
from collections import Counter,defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageOps

from .pipeline import (load_mnist_train,reconstruct,digit_patch,png_bytes,file_hash,
                       canonical_json,digest,_components)
from .run import e0_bundle,write

STATUSES=('readable','ambiguous','unreadable','uncertain')
FIELDS=['sample_id','image_sha256','status','reason','reviewer','reviewed_at']


def transform_trace(row,cfg):
    traces=[]
    for seed in row['augmentation_seeds']:
        if not row['augmented']:traces.append({'seed':seed,'augmented':False});continue
        rng=np.random.default_rng(seed)
        angle=float(rng.uniform(-cfg['rotation_degrees'],cfg['rotation_degrees']))
        scale=float(rng.uniform(*cfg['scale']));dx,dy=rng.uniform(-cfg['translation_pixels'],cfg['translation_pixels'],2)
        rng.normal(size=(1,2,4,4))  # Cùng thứ tự tiêu thụ RNG với digit_patch.
        traces.append({'seed':seed,'augmented':True,'angle_degrees_parameter':angle,'scale':scale,
                       'affine_translation_parameter':[float(dx),float(dy)],'elastic_pixels':cfg['elastic_pixels'],
                       'stroke_filter_size':int(rng.choice(cfg['stroke_filter_sizes']))})
    return traces


def summarize_reviews(rows,reviews):
    """Không bỏ dòng pending; coverage, checksum và attribution phải khớp."""
    lookup={r['sample_id']:r for r in rows}
    if len(lookup)!=len(rows):raise ValueError('Duplicate Manifest sample')
    if len(reviews)!=len(rows) or {r['sample_id'] for r in reviews}!=set(lookup):raise ValueError('QA coverage')
    seen=set();groups=defaultdict(Counter)
    for review in reviews:
        sid=review['sample_id']
        if sid in seen:raise ValueError('Duplicate review')
        seen.add(sid);row=lookup[sid];status=review['status']
        if review['image_sha256']!=row['png_sha256']:raise ValueError('QA image changed')
        if status and status not in STATUSES:raise ValueError('QA status')
        if status and (not review['reviewer'].strip() or not review['reviewed_at'].strip()):raise ValueError('QA attribution required')
        if status in ('ambiguous','unreadable','uncertain') and not review['reason'].strip():raise ValueError('Reason required')
        for key in ['overall','class/'+str(row['class_id']),'overlap/'+str(row['overlap_bin'] or 'single')]:groups[key][status or 'pending']+=1
    return {k:{s:v.get(s,0) for s in (*STATUSES,'pending')} for k,v in groups.items()}


def decomposition(row,sources,cfg):
    layers=[];patches=[];raw=[];clean=[];clean_gate_errors=[]
    for sid,seed,(x,y) in zip(row['source_ids'],row['augmentation_seeds'],row['offsets']):
        source=sources[sid].image;patch=digit_patch(source,seed,row['augmented'],cfg)
        layer=np.zeros((36,36),np.float32);layer[y:y+patch.shape[0],x:x+patch.shape[1]]=patch
        layers.append(layer);patches.append(patch);raw.append(source.astype(np.float32)/255)
        try:
            clean.append(digit_patch(source,seed,False,cfg));clean_gate_errors.append(None)
        except ValueError as error:
            # Counterfactual clean có thể không qua gate dù mẫu augmented hợp lệ.
            # Chỉ đánh dấu panel không khả dụng, không thay ảnh hoặc che lỗi replay.
            clean.append(np.zeros((28,28),np.float32));clean_gate_errors.append(str(error))
    stack=np.stack(layers);total=stack.sum(0);union=total>.1
    masks=stack>.1
    unique=[float(np.count_nonzero(m & (masks.sum(0)==1))/max(1,m.sum())) for m in masks]
    metrics={'unique_foreground_fraction':unique,'saturated_fraction_of_union':float(np.count_nonzero(total>1)/max(1,union.sum())),
             'raw_foreground':[int((r>.1).sum()) for r in raw],'transformed_foreground':[int((p>.1).sum()) for p in patches],
             'raw_components':[_components(r>.1) for r in raw],'transformed_components':[_components(p>.1) for p in patches],
             'clean_gate_errors':clean_gate_errors,'placement_clipped':False,
             'diagnosis':'AI/numeric triage only; no human readability verdict'}
    return raw,clean,patches,layers,np.clip(total,0,1),metrics


def export(data,output,sources):
    cfg=json.loads((data/'config.json').read_text());raw_manifest=(data/'manifest.jsonl').read_bytes()
    rows=[json.loads(x) for x in raw_manifest.splitlines()];output.mkdir(parents=True,exist_ok=False)
    (output/'details').mkdir();(output/'sheets').mkdir()
    font=ImageFont.truetype('DejaVuSans.ttf',14) if Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf').exists() else ImageFont.load_default(size=14)
    reviews=[];analysis=[];metadata=[];sheet=None
    for index,row in enumerate(rows):
        sid=row['sample_id'];actual=reconstruct(row,sources,cfg)
        if (data/row['image_path']).read_bytes()!=png_bytes(actual):raise ValueError('Original pilot PNG mismatch')
        raw,clean,patches,layers,blend,metrics=decomposition(row,sources,cfg)
        detail=Image.new('RGB',(1000,600),'white');draw=ImageDraw.Draw(detail)
        draw.text((8,8),sid+' labels='+str(row['labels'])+' overlap='+str(row['overlap_ratio']),fill='black',font=font)
        cells=[('raw '+str(i),im) for i,im in enumerate(raw)]+[('clean UNAVAILABLE' if metrics['clean_gate_errors'][i] else 'clean crop '+str(i),im) for i,im in enumerate(clean)]+[('transformed '+str(i),im) for i,im in enumerate(patches)]+[('placed '+str(i),im) for i,im in enumerate(layers)]+[('sum_clip, no photo',blend),('actual PNG',actual.astype(np.float32)/255)]
        for j,(label,array) in enumerate(cells):
            x,y=(j%5)*200,40+(j//5)*210;draw.text((x+4,y),label,fill='black',font=font)
            thumb=ImageOps.contain(Image.fromarray(np.rint(array*255).astype(np.uint8)),(180,180),Image.Resampling.NEAREST)
            tile=Image.new('L',(180,180),0);tile.paste(thumb,((180-thumb.width)//2,(180-thumb.height)//2))
            detail.paste(tile,(x,y+22))
        draw.text((8,470),'IDs: '+', '.join(row['source_ids']),fill='black',font=font)
        draw.text((8,495),'Seeds: '+str(row['augmentation_seeds']),fill='black',font=font)
        draw.text((8,520),'Offsets: '+str(row['offsets'])+' augmented='+str(row['augmented']),fill='black',font=font)
        draw.text((8,545),'Config: '+digest(canonical_json(cfg))[:24]+'; full record: metadata.jsonl',fill='black',font=font)
        detail.save(output/'details'/f'{sid}.png')
        if index%8==0:sheet=Image.new('RGB',(1200,1440),'white');sheet_draw=ImageDraw.Draw(sheet)
        x,y=(index%2)*600,((index%8)//2)*360
        sheet.paste(Image.fromarray(actual).resize((252,252),Image.Resampling.NEAREST),(x+8,y+70))
        for line,text in enumerate([sid,'labels='+str(row['labels'])+' class='+str(row['class_id']),
                                    'overlap='+str(row['overlap_bin'])+' '+str(row['overlap_ratio']),
                                    'augmented='+str(row['augmented']),*row['source_ids']]):
            sheet_draw.text((x+275,y+70+line*28),text,fill='black',font=font)
        if index%8==7 or index==len(rows)-1:sheet.save(output/'sheets'/f'sheet-{index//8+1:03}.png')
        reviews.append(dict(zip(FIELDS,[sid,row['png_sha256'],'','','',''])))
        analysis.append({'sample_id':sid,'class_id':row['class_id'],'overlap_bin':row['overlap_bin'],'augmented':row['augmented'],**metrics})
        metadata.append({**row,'config_sha256':digest(canonical_json(cfg)),'detail':f'details/{sid}.png',
                         'transform_trace':transform_trace(row,cfg),'triage':metrics})
    with (output/'human_qa.csv').open('w',newline='',encoding='utf-8-sig') as handle:
        writer=csv.DictWriter(handle,fieldnames=FIELDS);writer.writeheader();writer.writerows(reviews)
    (output/'metadata.jsonl').write_bytes(b''.join(canonical_json(r)+b'\n' for r in metadata))
    write(output/'analysis.json',analysis);write(output/'qa_summary.json',summarize_reviews(rows,reviews))
    write(output/'provenance.json',{'manifest_sha256':digest(raw_manifest),'config_sha256':digest(canonical_json(cfg)),
                                   'source':'read-only pilot','human_qa':'PENDING','samples':len(rows)})
    (output/'README.md').write_text('Human QA: inspect sheets and per-sample details; edit human_qa.csv only. Status: readable / ambiguous / unreadable / uncertain. Blank means pending. Supply reviewer, ISO timestamp and reasons for non-readable decisions. Never edit original labels or images. Summarize with qa --reviews. Numeric triage is not a human verdict. Details compare original, clean crop, augmentation, placement, sum_clip and final PNG.\n',encoding='utf-8')
    write(output/'hashes.json',{p.relative_to(output).as_posix():file_hash(p) for p in output.rglob('*') if p.is_file()})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--mnist-root',type=Path)
    parser.add_argument('--e0-zip',type=Path);parser.add_argument('--reviews',type=Path);args=parser.parse_args()
    if args.reviews:
        rows=[json.loads(x) for x in (args.data/'manifest.jsonl').read_text().splitlines()]
        with args.reviews.open(encoding='utf-8-sig',newline='') as handle:reviews=list(csv.DictReader(handle))
        with args.output.open('x',encoding='utf-8') as handle:json.dump(summarize_reviews(rows,reviews),handle,indent=2)
    else:
        if not args.mnist_root or not args.e0_zip:parser.error('Source paths required')
        import torch
        torch.set_num_threads(1)
        registry,_,_=e0_bundle(args.e0_zip)
        export(args.data,args.output,{s.id:s for s in load_mnist_train(args.mnist_root,registry)})
    print('QA export/summary PASS; human decisions are not automatically assigned')


if __name__=='__main__':main()
