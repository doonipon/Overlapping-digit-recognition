"""FP32 reference arithmetic cho replay E1, độc lập ATen/CPU dispatch.

Thứ tự phép toán theo kernels PyTorch 2.11 (RangeFactories/AffineGrid/
UpSample/GridSampler); kiểm exact bằng pilot CPU Kaggle đã khóa. Không epsilon,
không tolerance và không nhánh theo sample_id. Chỉ hỗ trợ geometry E1 64/4.
"""
from fractions import Fraction
import numpy as np

BACKEND='e1-f32-reference-v1'


def madd(a,b,c):
    """Một rounding FP32 cho a*b+c; sửa đúng midpoint để tránh double rounding."""
    a,b,c=np.broadcast_arrays(np.asarray(a,np.float32),np.asarray(b,np.float32),np.asarray(c,np.float32))
    value=np.asarray(a.astype(np.float64)*b.astype(np.float64)+c.astype(np.float64))
    result=np.asarray(value,dtype=np.float32).copy()
    lower=np.nextafter(result,np.float32(-np.inf));upper=np.nextafter(result,np.float32(np.inf))
    midlo=(lower.astype(np.float64)+result.astype(np.float64))*.5
    midhi=(upper.astype(np.float64)+result.astype(np.float64))*.5
    boundary=(value==midlo)|(value==midhi)
    # Float32 products fit exactly in float64. Only an exactly rounded midpoint
    # can hide the low bit of the addition; resolve those rare cases rationally.
    for index in zip(*np.nonzero(boundary)) if boundary.ndim else ([()] if boundary else []):
        exact=Fraction(float(a[index]))*Fraction(float(b[index]))+Fraction(float(c[index]))
        middle=Fraction(float(value[index]));lo=lower[index] if value[index]==midlo[index] else result[index]
        hi=result[index] if value[index]==midlo[index] else upper[index]
        if exact<middle:result[index]=lo
        elif exact>middle:result[index]=hi
    if not np.isfinite(result).all():raise FloatingPointError('Nonfinite reference arithmetic')
    return result


def dot4(values,weights):
    result=values[0]*weights[0]
    for j in range(1,4):result=madd(values[j],weights[j],result)
    return result


def affine_grid(theta):
    theta=np.asarray(theta,np.float32)
    if theta.shape!=(2,3):raise ValueError('Reference affine shape')
    step=np.float32(2/63);indices=np.arange(64,dtype=np.float32)
    axis=np.where(indices<32,madd(step,indices,np.float32(-1)),madd(-step,63-indices,np.float32(1)))
    axis=(axis*np.float32(63))/np.float32(64)
    x,y=np.meshgrid(axis,axis)
    return np.stack([(x*t[0]+y*t[1])+t[2] for t in theta],-1)


def bicubic_flow(flow):
    flow=np.asarray(flow,np.float32)
    if flow.shape!=(2,4,4):raise ValueError('Reference flow shape')
    a=-.75;x=(np.arange(64,dtype=np.float64)+.5)/16-.5;k=np.floor(x).astype(int);t=x-k
    # Dyadic coordinates/coefficients here are exactly representable before FP32.
    conv1=lambda v:((a+2)*v-(a+3))*v*v+1
    conv2=lambda v:((a*v-5*a)*v+8*a)*v-4*a
    weights=np.array([conv2(t+1),conv1(t),conv1(1-t),conv2(2-t)],np.float32)
    indices=np.array([np.clip(k+j-1,0,3) for j in range(4)])
    rows=[]
    for j in range(4):
        values=[flow[:,indices[j,:,None],indices[i,None,:]] for i in range(4)]
        rows.append(dot4(values,[weights[i][None,None,:] for i in range(4)]))
    return dot4(rows,[weights[i][None,:,None] for i in range(4)]).transpose(1,2,0)


def bilinear(image,grid):
    image=np.asarray(image,np.float32);grid=np.asarray(grid,np.float32)
    if image.shape!=(64,64) or grid.shape!=(64,64,2):raise ValueError('Reference sampler shape')
    xy=((grid+np.float32(1))*np.float32(32))-np.float32(.5)
    x,y=xy[...,0],xy[...,1];ix=np.floor(x).astype(int);iy=np.floor(y).astype(int)
    w=x-ix.astype(np.float32);n=y-iy.astype(np.float32);e=np.float32(1)-w;s=np.float32(1)-n
    values=[]
    for dx,dy in [(0,0),(1,0),(0,1),(1,1)]:
        valid=(ix+dx>=0)&(ix+dx<64)&(iy+dy>=0)&(iy+dy<64)
        values.append(np.where(valid,image[np.clip(iy+dy,0,63),np.clip(ix+dx,0,63)],np.float32(0)))
    return dot4(values,[s*e,s*w,n*e,n*w])


def warp(image,theta,flow,elastic_pixels):
    grid=affine_grid(theta)+bicubic_flow(flow)*np.float32(elastic_pixels/32)
    return bilinear(image,grid)
