"""Fallback hữu hạn trên đúng hai mask; không đổi patch và không tiêu thụ RNG."""
import math
import numpy as np
from overlap_digits.data.image_ops import get_overlap_bin

POLICY='legacy-first-last-attempt-minimum-L1-v1'
FALLBACK_V2_POLICY='exhaustion-reverse-eligible-pair-v2'


def find_offsets(patches,target,original,max_overlap):
    """Tối thiểu tổng dịch chuyển, tie-break (x1,y1,x2,y2); margin1/canvas36."""
    if len(patches)!=2 or target not in ('none','low','medium','high'):
        raise ValueError('Two patches and a target bin required')
    if not math.isfinite(max_overlap) or not 0<max_overlap<=1:raise ValueError('Invalid overlap cap')
    masks=[];encoded=[]
    for patch in patches:
        a=np.asarray(patch)
        if a.ndim!=2 or not np.isfinite(a).all() or not 1<=min(a.shape)<=max(a.shape)<=34 or a.min()<0 or a.max()>1:
            raise ValueError('Invalid fallback patch')
        mask=a>.1
        if not mask.any():raise ValueError('Empty fallback mask')
        masks.append(mask)
        encoded.append(sum(1<<(int(y)*36+int(x)) for y,x in np.argwhere(mask)))
    if len(original)!=2 or any(len(o)!=2 or any(type(v) is not int for v in o) for o in original):
        raise ValueError('Integer original offsets required')
    for mask,(x,y) in zip(masks,original):
        if not (1<=x<=35-mask.shape[1] and 1<=y<=35-mask.shape[0]):raise ValueError('Original offsets outside canvas')
    h1,w1=masks[0].shape;h2,w2=masks[1].shape
    denominator=min(int(m.sum()) for m in masks);best=None;checked=0
    # Mọi cặp vị trí tuyệt đối thuộc đúng một displacement. Intersection bất biến
    # khi tịnh tiến chung; chọn trực tiếp vị trí gần original nhất cho mỗi displacement.
    for dy in range(h1-34,35-h2):
        ylo=max(1,1-dy);yhi=min(35-h1,35-h2-dy)
        y1=max(ylo,min(yhi,min(original[0][1],original[1][1]-dy)));y2=y1+dy
        for dx in range(w1-34,35-w2):
            xlo=max(1,1-dx);xhi=min(35-w1,35-w2-dx)
            x1=max(xlo,min(xhi,min(original[0][0],original[1][0]-dx)));x2=x1+dx
            pixels=((encoded[0]<<(y1*36+x1))&(encoded[1]<<(y2*36+x2))).bit_count();ratio=pixels/denominator;checked+=1
            if ratio>max_overlap or get_overlap_bin(ratio)!=target:continue
            cost=abs(x1-original[0][0])+abs(y1-original[0][1])+abs(x2-original[1][0])+abs(y2-original[1][1])
            candidate=(cost,x1,y1,x2,y2)
            if best is None or candidate<best[0]:best=(candidate,pixels,ratio)
    details={'policy':POLICY,'original_offsets':[list(o) for o in original],
             'relative_positions_checked':checked,'target_bin':target,'max_overlap':max_overlap,'found':best is not None}
    if best is None:return None,details
    key,pixels,ratio=best;offsets=[[key[1],key[2]],[key[3],key[4]]]
    details.update(selected_offsets=offsets,offset_L1_distance=key[0],overlap_pixels=pixels,overlap_ratio=ratio)
    return offsets,details


def validate_record(row,statistic,cfg):
    """Kiểm provenance fallback đã commit; không gán metadata cho row legacy."""
    if 'placement_fallback' not in statistic:return
    record=statistic['placement_fallback']
    if record.get('policy')==FALLBACK_V2_POLICY:
        solver=record.get('solver',{})
        raw=record.get('pre_fallback_rejected',{})
        effective=statistic.get('rejected',{})
        recovered=record.get('recovered_gate')
        candidates=record.get('candidates_examined')
        if (record.get('exhaustion_attempt')!=cfg['max_attempts']-1
            or statistic.get('attempts')!=cfg['max_attempts']
            or type(record.get('candidate_attempt')) is not int
            or not 0<=record['candidate_attempt']<=record['exhaustion_attempt']
            or row.get('attempt')!=record['candidate_attempt']
            or recovered not in {'target_bin_not_met','ambiguous_overlap_above_cap'}
            or not isinstance(raw,dict) or not isinstance(effective,dict)
            or any(type(v) is not int or v<0 for v in list(raw.values())+list(effective.values()))
            or raw!={**effective,recovered:effective.get(recovered,0)+1}
            or sum(raw.values())!=cfg['max_attempts']
            or sum(effective.values())!=cfg['max_attempts']-1
            or not isinstance(candidates,list) or not candidates
            or len(candidates)>cfg['max_attempts']
            or any(type(c.get('candidate_attempt')) is not int or c.get('found') is not False
                   for c in candidates[:-1])
            or any(candidates[i]['candidate_attempt']<=candidates[i+1]['candidate_attempt']
                   for i in range(len(candidates)-1))
            or candidates[-1].get('candidate_attempt')!=record['candidate_attempt']
            or candidates[-1].get('original_gate')!=recovered
            or candidates[-1].get('found') is not True
            or solver.get('policy')!=POLICY or solver.get('found') is not True
            or solver.get('selected_offsets')!=row.get('offsets')
            or solver.get('target_bin')!=row.get('overlap_bin')
            or solver.get('max_overlap')!=cfg['max_overlap']
            or solver.get('overlap_pixels')!=row.get('overlap_pixels')
            or solver.get('overlap_ratio')!=row.get('overlap_ratio')
            or type(solver.get('relative_positions_checked')) is not int
            or not 1<=solver['relative_positions_checked']<=4489):
            raise ValueError('Fallback v2 provenance differs from row/config/accounting')
        return
    if (record['policy']!=POLICY or record['found'] is not True or row['attempt']!=cfg['max_attempts']-1
        or record['selected_offsets']!=row['offsets'] or record['target_bin']!=row['overlap_bin']
        or record['max_overlap']!=cfg['max_overlap'] or record['overlap_pixels']!=row['overlap_pixels']
        or record['overlap_ratio']!=row['overlap_ratio']
        or type(record['relative_positions_checked']) is not int or not 1<=record['relative_positions_checked']<=4489):
        raise ValueError('Fallback provenance differs from committed row/config')
