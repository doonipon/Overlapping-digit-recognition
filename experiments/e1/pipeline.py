"""E1 tách biệt: nguồn, augmentation, rejection và replay; không sửa P02/P06."""
from dataclasses import dataclass
from collections import Counter
import gzip
import hashlib
import io
import json
from pathlib import Path
import struct
import re
import math
import time
from functools import lru_cache

import numpy as np
from PIL import Image, ImageFilter

from overlap_digits.labels import CLASS_TO_LABELS, encode_labels
from overlap_digits.data.image_ops import calculate_overlap, get_overlap_bin, place_digit, place_mask
from overlap_digits.data.splits import validate_source_split_registry

E0_DATASET_SHA = '21f24d11f8603d8e15c0af4b39342e57476cc4a3d0f52cdc7633575bd4d06868'
MAPPING = '62a73751767c026b6b163226072d9e9fa7381a13'
BASE_COMMIT = '74b8c224cbfb15197ee2cd04374e31bd4368a51a'


def digest(value):
    return hashlib.sha256(value).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def stable_seed(*parts):
    return int.from_bytes(hashlib.sha256(canonical_json(parts)).digest()[:8], 'big')


@dataclass(frozen=True)
class Source:
    id: str
    dataset: str
    label: int
    split: str
    image: np.ndarray
    writer: str | None = None


def validate_source(source):
    if source.dataset not in {'mnist', 'emnist-digits'} or source.split not in {'train', 'val'}:
        raise ValueError('Only approved train/val sources; no test pixels')
    if type(source.label) is not int or not 0 <= source.label <= 9:
        raise ValueError('Source label must be Python int 0..9')
    if source.image.shape != (28, 28) or source.image.dtype != np.uint8:
        raise ValueError('Source pixels must be uint8 28x28')
    if not np.any(source.image > 25): raise ValueError('Blank source')
    match=re.fullmatch(('mnist' if source.dataset=='mnist' else 'emnist-digits')+r'-train-([0-9]{6})',source.id)
    if match is None or int(match[1]) >= (60000 if source.dataset=='mnist' else 240000):raise ValueError('Canonical source ID/index')


def validate_config(cfg):
    if cfg['mapping_version']!=MAPPING:raise ValueError('Mapping changed')
    for key in ['model_seed','generation_seed','single_per_class','pair_per_class','max_attempts','batch_size','epochs','early_stopping_patience']:
        if type(cfg[key]) is not int or cfg[key] < (0 if key.endswith('seed') else 1):raise ValueError('Invalid integer config: '+key)
    if cfg['single_per_class']!=1000 or cfg['pair_per_class']!=2000:raise ValueError('120000 target contract; use divisor for balanced subset')
    for key in ['rotation_degrees','translation_pixels','elastic_pixels','noise_std','lr','weight_decay','budget_seconds','clean_fraction','max_overlap','min_delta']:
        if type(cfg[key]) not in (int,float) or not math.isfinite(cfg[key]):raise ValueError('Finite numeric config required: '+key)
    if cfg['overlap_bins']!=['none','low','medium','high']:raise ValueError('P02 bins/order required')
    if not 0<=cfg['clean_fraction']<=1 or not .35<cfg['max_overlap']<=1:raise ValueError('Invalid sampling fraction')
    if not 0<=cfg['rotation_degrees']<=12 or not .85<=cfg['scale'][0]<=cfg['scale'][1]<=1.15:raise ValueError('Augmentation bounds')
    if not 0<=cfg['elastic_pixels']<=1 or not 0<=cfg['noise_std']<=.03:raise ValueError('Excessive distortion/noise')
    if cfg['optimizer'] not in ['Adam','AdamW'] or cfg['scheduler'] not in ['none','plateau']:raise ValueError('Optimizer/scheduler')
    if not 0<cfg['lr'] or not 0<=cfg['weight_decay'] or cfg['min_delta']!=0:raise ValueError('Training constants')
    if not 0<=cfg['translation_pixels']<=3 or cfg['budget_seconds']<=0:raise ValueError('Translation/budget')
    if any(type(v) is not int or v not in (1,3,-3) for v in cfg['stroke_filter_sizes']):raise ValueError('Stroke filter sizes')


def orient_emnist(raw, *, approved):
    if not approved: raise ValueError('Orientation montage/sign-off required')
    if raw.shape != (28, 28) or raw.dtype != np.uint8: raise ValueError('Bad EMNIST pixels')
    # IDX EMNIST raw: transpose theo hướng dẫn TFDS chính thức; không transpose dữ liệu đã sửa hướng.
    return np.ascontiguousarray(raw.T)


def emnist_gate(provenance):
    required = ['internal_use_rights_reviewed', 'raw_idx_orientation_approved',
                'writer_origin_mapping_verified', 'heldout_fingerprints_complete']
    if any(provenance.get(k) is not True for k in required):
        raise ValueError('EMNIST blocked: rights/orientation/writer/heldout provenance incomplete')
    if not provenance.get('license_url') or not provenance.get('raw_files_sha256'):
        raise ValueError('EMNIST requires license and immutable raw file hashes')


def load_emnist_train(raw_root, provenance, writers, writer_splits, heldout_fingerprints):
    """Ingest IDX raw riêng sau cổng provenance; không tải/mở EMNIST official test."""
    emnist_gate(provenance)
    root=Path(raw_root);files=['emnist-digits-train-images-idx3-ubyte','emnist-digits-train-labels-idx1-ubyte']
    if not heldout_fingerprints:raise ValueError('Complete locked heldout fingerprint index required')
    for name in files:
        if file_hash(root/name)!=provenance['raw_files_sha256'].get(name):raise ValueError('EMNIST raw hash')
    images=(root/files[0]).read_bytes();labels=(root/files[1]).read_bytes()
    if struct.unpack('>IIII',images[:16])!=(2051,240000,28,28) or struct.unpack('>II',labels[:8])!=(2049,240000):raise ValueError('EMNIST Digits header')
    if len(images)!=16+240000*784 or len(labels)!=240008:raise ValueError('EMNIST size')
    x=np.frombuffer(images,np.uint8,offset=16).reshape(240000,28,28);y=np.frombuffer(labels,np.uint8,offset=8)
    result=[];excluded=[]
    for i in range(len(y)):
        sid=f'emnist-digits-train-{i:06d}';writer=writers.get(sid)
        if not isinstance(writer,str) or not writer or writer_splits.get(writer) not in {'train','val','test'}:raise ValueError('Writer provenance incomplete')
        if writer_splits[writer]!='train':continue
        image=orient_emnist(x[i],approved=True)
        if digest(image.tobytes()) in heldout_fingerprints or glyph_fingerprint(image) in heldout_fingerprints:
            excluded.append(sid);continue
        source=Source(sid,'emnist-digits',int(y[i]),'train',image,writer);validate_source(source);result.append(source)
    return result,{'excluded_heldout_duplicates':excluded,'training_sources':len(result)}


def load_mnist_train(raw_root, registry):
    """Không mở t10k; registry E0 cung cấp membership, không dựng nhãn test giả."""
    validate_source_split_registry(registry)
    from .inputs import read_mnist_payload
    images,labels=read_mnist_payload(raw_root)
    if struct.unpack('>IIII', images[:16]) != (2051, 60000, 28, 28): raise ValueError('IDX image header')
    if struct.unpack('>II', labels[:8]) != (2049, 60000): raise ValueError('IDX labels header')
    if len(images) != 16+60000*784 or len(labels) != 60008: raise ValueError('IDX size')
    x = np.frombuffer(images, np.uint8, offset=16).reshape(60000,28,28)
    y = np.frombuffer(labels, np.uint8, offset=8)
    if y.max()>9: raise ValueError('MNIST labels')
    return [Source(sid, 'mnist', int(y[int(sid.rsplit('-',1)[1])]), split,
                   x[int(sid.rsplit('-',1)[1])]) for split in ['train','val'] for sid in registry[split]]


def glyph_fingerprint(image):
    y,x = np.where(image>25)
    crop = image[y.min():y.max()+1,x.min():x.max()+1]
    normalized = np.asarray(Image.fromarray(crop).resize((28,28),Image.Resampling.BILINEAR))
    return digest(normalized.tobytes())


def audit_sources(sources):
    seen = {}; writers = {}; ids = set(); excluded = set(); collisions = []
    for source in sources:
        validate_source(source)
        if source.id in ids: raise ValueError('Duplicate source ID')
        ids.add(source.id)
        for key in [('pixel', digest(source.image.tobytes())), ('glyph', glyph_fingerprint(source.image))]:
            old = seen.setdefault(key, [])
            if old and any(s.label != source.label for s in old): raise ValueError('Duplicate pixels with conflicting labels')
            old.append(source)
        if source.writer: writers.setdefault(source.writer, []).append(source)
    for key, group in list(seen.items()) + [(('writer', k),v) for k,v in writers.items()]:
        if len({s.split for s in group})>1:
            drop = [s.id for s in group if s.split=='train']; excluded.update(drop)
            collisions.append({'kind':key[0], 'train_excluded':drop, 'count':len(group)})
    return {'excluded_train_ids':sorted(excluded),'cross_split_groups':collisions,
            'source_counts':{s:sum(x.split==s for x in sources) for s in ['train','val']},
            'writer_disjoint_verified':all(x.writer is not None for x in sources),
            'test_pixels_read':False,'test_pixel_duplicate_check':'NOT VERIFIED: requires locked fingerprint index',
            'near_duplicate_identity':'NOT VERIFIED beyond exact pixels/canonical glyph hashes'}


def _components(mask):
    unseen = set(map(tuple,np.argwhere(mask))); sizes=[]
    while unseen:
        todo=[unseen.pop()];size=0
        while todo:
            y,x=todo.pop();size+=1
            for dy,dx in [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]:
                n=(y+dy,x+dx)
                if n in unseen:unseen.remove(n);todo.append(n)
        if size>=3:sizes.append(size)
    return len(sizes)


@lru_cache(maxsize=60000)
def _raw_components(raw_bytes):
    return _components(np.frombuffer(raw_bytes,np.uint8).reshape(28,28)>25)


def digit_patch(raw, seed, augmented, cfg):
    rng=np.random.default_rng(seed); original=raw.astype(np.float32)/255
    if augmented:
        from .numeric import warp
        padded=np.pad(original,18)
        angle=np.deg2rad(rng.uniform(-cfg['rotation_degrees'],cfg['rotation_degrees']))
        scale=rng.uniform(*cfg['scale']); dx,dy=rng.uniform(-cfg['translation_pixels'],cfg['translation_pixels'],2)
        theta=np.array([[np.cos(angle)/scale,-np.sin(angle)/scale,dx/32],
                        [np.sin(angle)/scale,np.cos(angle)/scale,dy/32]],dtype=np.float32)
        flow=rng.normal(size=(2,4,4)).astype(np.float32)
        values=warp(padded,theta,flow,cfg['elastic_pixels'])
        size=int(rng.choice(cfg['stroke_filter_sizes']))
        image=Image.fromarray(np.rint(np.clip(values,0,1)*255).astype(np.uint8))
        if size>1:image=image.filter(ImageFilter.MaxFilter(size))
        elif size<0:image=image.filter(ImageFilter.MinFilter(-size))
        values=np.asarray(image,dtype=np.float32)/255
    else:values=original
    mask=values>.1
    if not mask.any() or mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any():
        raise ValueError('Empty/clipped foreground')
    if not .45<=mask.sum()/max(1,(original>.1).sum())<=2.2:raise ValueError('Excessive stroke change')
    if _components(mask)>_raw_components(raw.tobytes())+1:raise ValueError('Broken stroke topology')
    y,x=np.where(mask); y0,y1=max(0,y.min()-1),min(values.shape[0],y.max()+2)
    x0,x1=max(0,x.min()-1),min(values.shape[1],x.max()+2)
    patch=values[y0:y1,x0:x1].copy()
    if max(patch.shape)>34:raise ValueError('Digit cannot fit with margin')
    return patch


def render(ids, aug_seeds, offsets, augmented, photo_seed, sources, cfg, patches=None):
    if len(ids) not in (1,2) or len(ids)!=len(aug_seeds) or len(ids)!=len(offsets):raise ValueError('Source/seed/offset coverage')
    if len(ids)!=len(set(ids)) or type(augmented) is not bool:raise ValueError('Distinct source IDs / augmentation flag')
    if any(type(seed) is not int or seed<0 for seed in list(aug_seeds)+[photo_seed]):raise ValueError('Invalid seeds')
    if any(len(point)!=2 or any(type(v) is not int for v in point) for point in offsets):raise ValueError('Integer offsets required')
    image=np.zeros((36,36),np.float32);masks=[]
    for index,(sid,seed,(x,y)) in enumerate(zip(ids,aug_seeds,offsets)):
        patch=digit_patch(sources[sid].image,seed,augmented,cfg) if patches is None else patches[index]
        if not (1<=x and 1<=y and x+patch.shape[1]<=35 and y+patch.shape[0]<=35):raise ValueError('Clipped placement')
        mask=np.zeros((36,36),bool);place_mask(mask,patch>.1,x,y);masks.append(mask)
        place_digit(image,patch,x,y)
    ratio,pixels=calculate_overlap(*masks) if len(masks)==2 else (None,None)
    if augmented:
        rng=np.random.default_rng(photo_seed)
        image=np.clip(image*rng.uniform(*cfg['contrast'])+rng.normal(0,cfg['noise_std'],image.shape),0,1)
    result=np.rint(image*255).astype(np.uint8)
    return result,ratio,pixels


def png_bytes(image):
    buf=io.BytesIO();Image.fromarray(image).save(buf,format='PNG');return buf.getvalue()


def reconstruct(row, sources, cfg,*,reference_png=None):
    labels=[sources[s].label for s in row['source_ids']]
    if row['split']!='train' or any(sources[s].split!='train' for s in row['source_ids']):raise ValueError('Replay source leakage')
    if sorted(labels)!=row['labels'] or encode_labels(labels)!=row['class_id'] or len(labels)!=row['digit_count']:raise ValueError('Replay label mismatch')
    image,ratio,pixels=render(row['source_ids'],row['augmentation_seeds'],row['offsets'],row['augmented'],row['photometric_seed'],sources,cfg)
    if ratio!=row['overlap_ratio'] or pixels!=row['overlap_pixels']:raise ValueError('Replay overlap mismatch')
    if reference_png is None:
        if digest(png_bytes(image))!=row['png_sha256']:raise ValueError('Replay PNG mismatch')
    else:
        # File SHA covers the exact original container. Pixel SHA/equality covers
        # independently regenerated data; no dependency on zlib/zlib-ng encoding.
        if digest(reference_png)!=row['png_sha256']:raise ValueError('Original PNG checksum mismatch')
        with Image.open(io.BytesIO(reference_png)) as reference:
            if reference.mode!='L' or reference.size!=(36,36):raise ValueError('Reference PNG contract')
            expected=np.array(reference,dtype=np.uint8)
        if not np.array_equal(image,expected) or digest(image.tobytes())!=digest(expected.tobytes()):raise ValueError('Replay pixel checksum mismatch')
    return image


def generate(sources, cfg, *, divisor=500, start=0, stop=None, on_sample=None, collect=True):
    validate_config(cfg)
    if type(divisor) is not int or divisor<1:raise ValueError('Bad subset divisor')
    if any(cfg[k]%divisor for k in ['single_per_class','pair_per_class']):raise ValueError('Unbalanced subset rounding forbidden')
    total=sum(cfg['single_per_class' if i<10 else 'pair_per_class']//divisor for i in range(65))
    stop=total if stop is None else stop
    if type(start) is not int or type(stop) is not int or not 0<=start<=stop<=total:raise ValueError('Invalid generation cursor')
    if type(collect) is not bool or (not collect and not callable(on_sample)):raise ValueError('Streaming requires a sample sink')
    if any(s.dataset=='emnist-digits' for s in sources.values()):
        if not cfg.get('emnist_enabled'):raise ValueError('EMNIST not approved in this config')
        emnist_gate(cfg.get('emnist_provenance',{}))
        if any(s.writer is None for s in sources.values()):raise ValueError('Cross-dataset writer identity incomplete')
    audit=audit_sources(list(sources.values()));excluded=set(audit['excluded_train_ids'])
    pools={d:sorted(s.id for s in sources.values() if s.split=='train' and s.label==d and s.id not in excluded) for d in range(10)}
    if any(len(v)<2 for v in pools.values()):raise ValueError('Insufficient sources per digit')
    rows=[];images=[];failures=[];attempts_total=0;rejected=Counter();sampling_stats=[];cursor=0;produced=0
    for class_id,labels_tuple in enumerate(CLASS_TO_LABELS):
        labels=list(labels_tuple);count=cfg['single_per_class' if len(labels)==1 else 'pair_per_class']//divisor
        for index in range(count):
            position=cursor;cursor+=1
            if position<start or position>=stop:continue
            sample_started=time.perf_counter();before_rejected=rejected.copy();placement_fallback=None;fallback_candidates=[]
            fallback_v2_examined=None
            seed=stable_seed(cfg['generation_seed'],class_id,index);augmented=seed%100>=int(cfg['clean_fraction']*100)
            target=None if len(labels)==1 or not cfg.get('overlap_stratified',True) else cfg['overlap_bins'][index%4]
            for attempt in range(cfg['max_attempts']):
                attempts_total+=1;rng=np.random.default_rng(stable_seed(seed,attempt))
                ids=[pools[d][int(rng.integers(len(pools[d])))] for d in labels]
                if len(ids)==2 and (ids[0]==ids[1] or digest(sources[ids[0]].image.tobytes())==digest(sources[ids[1]].image.tobytes())):
                    rejected['same_source_or_pixels']+=1;continue
                seeds=[int(rng.integers(0,2**63)) for _ in ids];photo=int(rng.integers(0,2**63));offsets=[];patches=[]
                try:
                    for sid,s in zip(ids,seeds):
                        patch=digit_patch(sources[sid].image,s,augmented,cfg);h,w=patch.shape
                        patches.append(patch)
                        offsets.append([int(rng.integers(1,36-w)),int(rng.integers(1,36-h))])
                    image,ratio,pixels=render(ids,seeds,offsets,augmented,photo,sources,cfg,patches=patches)
                except ValueError as error:
                    rejected[str(error)]+=1;continue
                # Lưu candidate đã qua gate nguồn/patch. Việc giữ candidate
                # không đổi RNG hay quyết định sampling thường; chỉ dùng khi
                # toàn bộ ngân sách attempts cạn.
                candidate={'attempt':attempt,'ids':ids.copy(),'seeds':seeds.copy(),'photo':photo,
                           'offsets':[o.copy() for o in offsets],'patches':[x.copy() for x in patches],
                           'original_ratio':ratio,'original_pixels':pixels,
                           'original_gate':None}
                if ratio is not None and ratio>cfg['max_overlap']:
                    candidate['original_gate']='ambiguous_overlap_above_cap';fallback_candidates.append(candidate)
                    rejected['ambiguous_overlap_above_cap']+=1;continue
                if target is not None and get_overlap_bin(ratio)!=target:
                    candidate['original_gate']='target_bin_not_met';fallback_candidates.append(candidate)
                    selected=None
                    if attempt==cfg['max_attempts']-1:
                        from .placement import find_offsets
                        selected,placement_fallback=find_offsets(patches,target,offsets,cfg['max_overlap'])
                        if selected is not None:
                            offsets=selected
                            image,ratio,pixels=render(ids,seeds,offsets,augmented,photo,sources,cfg,patches=patches)
                            if ratio>cfg['max_overlap'] or get_overlap_bin(ratio)!=target:raise ValueError('Fallback geometry verification failed')
                    if selected is None:
                        rejected['target_bin_not_met']+=1;continue
                row={'schema_version':'e1-experiment-v1','sample_id':f'e1-train-{class_id:02}-{index:06}',
                     'split':'train','domain':'synthetic','labels':labels,'class_id':encode_labels(labels),'digit_count':len(labels),
                     'source_ids':ids,'source_datasets':[sources[s].dataset for s in ids],
                     'seed':seed,'attempt':attempt,'augmentation_seeds':seeds,'photometric_seed':photo,
                     'augmented':augmented,'offsets':offsets,'blend_mode':'sum_clip' if len(ids)==2 else None,
                     'overlap_ratio':ratio,'overlap_pixels':pixels,'overlap_bin':get_overlap_bin(ratio) if ratio is not None else None,
                     'overlap_basis':'clean_augmented_masks_threshold_0.1',
                     'config_id':'config.json','image_path':f'images/e1-train-{class_id:02}-{index:06}.png',
                     'label_status':'pending','exclusion_reason':None,'png_sha256':digest(png_bytes(image))}
                produced+=1
                if collect:rows.append(row);images.append(image)
                break
            else:
                # Fallback v2: exhaustion-only, deterministic reverse scan.
                # V1's exact final-attempt behavior above remains first and unchanged.
                from .placement import find_offsets, FALLBACK_V2_POLICY
                examined=[];row=None;image=None
                for candidate in reversed(fallback_candidates):
                    selected,details=find_offsets(candidate['patches'],target,candidate['offsets'],cfg['max_overlap'])
                    examined.append({'candidate_attempt':candidate['attempt'],'original_gate':candidate['original_gate'],
                                     'found':selected is not None,'relative_positions_checked':details['relative_positions_checked']})
                    if selected is None:continue
                    final_image,final_ratio,final_pixels=render(candidate['ids'],candidate['seeds'],selected,
                        augmented,candidate['photo'],sources,cfg,patches=candidate['patches'])
                    if final_ratio>cfg['max_overlap'] or get_overlap_bin(final_ratio)!=target:
                        raise ValueError('Fallback v2 geometry verification failed')
                    # The saved rejection was recovered; effective rejection
                    # accounting excludes exactly this candidate. Raw counts
                    # remain available as pre_fallback_rejected.
                    raw_rejected=dict(rejected-before_rejected)
                    rejected[candidate['original_gate']]-=1
                    if rejected[candidate['original_gate']]==0:del rejected[candidate['original_gate']]
                    offsets=selected;ratio=final_ratio;pixels=final_pixels;image=final_image
                    placement_fallback={'policy':FALLBACK_V2_POLICY,'candidate_attempt':candidate['attempt'],
                        'exhaustion_attempt':cfg['max_attempts']-1,'recovered_gate':candidate['original_gate'],
                        'pre_fallback_rejected':raw_rejected,
                        'candidates_examined':examined,'solver':details}
                    row={'schema_version':'e1-experiment-v1','sample_id':f'e1-train-{class_id:02}-{index:06}',
                         'split':'train','domain':'synthetic','labels':labels,'class_id':encode_labels(labels),'digit_count':len(labels),
                         'source_ids':candidate['ids'],'source_datasets':[sources[s].dataset for s in candidate['ids']],
                         'seed':seed,'attempt':candidate['attempt'],'augmentation_seeds':candidate['seeds'],'photometric_seed':candidate['photo'],
                         'augmented':augmented,'offsets':offsets,'blend_mode':'sum_clip' if len(labels)==2 else None,
                         'overlap_ratio':ratio,'overlap_pixels':pixels,'overlap_bin':get_overlap_bin(ratio),
                         'overlap_basis':'clean_augmented_masks_threshold_0.1','config_id':'config.json',
                         'image_path':f'images/e1-train-{class_id:02}-{index:06}.png','label_status':'pending',
                         'exclusion_reason':None,'png_sha256':digest(png_bytes(image))}
                    produced+=1
                    if collect:rows.append(row);images.append(image)
                    break
                if row is None:
                    fallback_v2_examined=examined
                    failures.append({'class_id':class_id,'index':index,'target_bin':target,
                        'attempts':cfg['max_attempts'],'fallback_v2_candidates_examined':examined})
            statistic={'class_id':class_id,'index':index,'target_bin':target,
                                   'attempts':attempt+1,'accepted':attempt+1>sum((rejected-before_rejected).values()),
                                   'rejected':dict(rejected-before_rejected),'seconds':time.perf_counter()-sample_started}
            if placement_fallback is not None:statistic['placement_fallback']=placement_fallback
            if fallback_v2_examined is not None:statistic['fallback_v2_candidates_examined']=fallback_v2_examined
            if collect:sampling_stats.append(statistic)
            if on_sample is not None:on_sample(position,row if statistic['accepted'] else None,image if statistic['accepted'] else None,statistic)
    return rows,images,{'source_audit':audit,'failures':failures,'attempts_total':attempts_total,
                        'rejected_attempts':dict(rejected),'rejection_rate':sum(rejected.values())/attempts_total if attempts_total else 0,
                        'requested':stop-start,
                        'produced':produced,'sampling_stats':sampling_stats,'status':'PASS' if not failures else 'INCOMPLETE'}
