"""Phase-centered IPW curves following Chabassier et al. (2026), sections 3.2 and 5.1."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numba import njit
from .nonmonotone import clean_signature


def curves_from_srsf(q, time):
    """Integrate q|q| exactly on each cell of a piecewise-linear SRSF.

    All original outcomes in this experiment start at zero. Values between
    these returned curve nodes are represented by linear interpolation.
    """
    q=np.asarray(q,float); a=q[...,:-1]; b=q[...,1:]; h=np.diff(time)
    same=a*b>=0
    increment=np.sign(a+b)*h*(a*a+a*b+b*b)/3
    fraction=np.divide(np.abs(a),np.abs(a)+np.abs(b),out=np.zeros_like(a),where=np.abs(a)+np.abs(b)>0)
    crossing=h*(np.sign(a)*a*a*fraction+np.sign(b)*b*b*(1-fraction))/3
    increment=np.where(same,increment,crossing)
    return np.concatenate([np.zeros(q.shape[:-1]+(1,)),np.cumsum(increment,axis=-1)],axis=-1)


def curve_srsf(curves,time):
    derivative=np.diff(curves,axis=-1)/np.diff(time)
    return np.sign(derivative)*np.sqrt(np.abs(derivative))


def cell_signature(q,time):
    return clean_signature(np.sign(q),np.abs(q)*np.sqrt(np.diff(time)))


def dp_steps(max_step=4):
    """Finite monotone path edges, with derivative restricted to [1/4,4]."""
    steps=[(i,j) for i in range(1,max_step+1) for j in range(1,max_step+1)
           if np.gcd(i,j)==1 and .25<=j/i<=4]
    offsets_q=np.zeros((len(steps),2*max_step),dtype=np.int64)
    offsets_p=offsets_q.copy(); factors=np.zeros_like(offsets_q,dtype=float)
    lengths=np.zeros(len(steps),dtype=np.int64)
    for k,(i,j) in enumerate(steps):
        breaks=np.unique(np.r_[np.arange(i+1)/i,np.arange(j+1)/j])
        midpoint=(breaks[1:]+breaks[:-1])/2; lengths[k]=len(midpoint)
        offsets_q[k,:lengths[k]]=np.floor(i*midpoint).astype(int)
        offsets_p[k,:lengths[k]]=np.floor(j*midpoint).astype(int)
        factors[k,:lengths[k]]=np.diff(breaks)*np.sqrt(i*j)
    return np.asarray(steps,dtype=np.int64),offsets_q,offsets_p,factors,lengths


@njit(cache=True)
def _dp_path(q,p,steps,oq,op,factors,lengths):
    m=len(q); best=np.full((m+1,m+1),-np.inf)
    chosen=np.full((m+1,m+1),-1,np.int64);best[0,0]=0.
    for i in range(1,m+1):
        for j in range(1,m+1):
            for k in range(len(steps)):
                di,dj=steps[k,0],steps[k,1]
                if i<di or j<dj:continue
                previous=best[i-di,j-dj]
                if not np.isfinite(previous):continue
                value=previous
                for r in range(lengths[k]):
                    value+=factors[k,r]*q[i-di+oq[k,r]]*p[j-dj+op[k,r]]/m
                if value>best[i,j]:best[i,j]=value;chosen[i,j]=k
    xx=np.empty(2*m+1);yy=np.empty(2*m+1);count=0;i=m;j=m
    while i>0 or j>0:
        xx[count]=i/m;yy[count]=j/m;count+=1
        k=chosen[i,j]
        if k<0:raise ValueError('DP endpoint is unreachable')
        i-=steps[k,0];j-=steps[k,1]
    xx[count]=0.;yy[count]=0.;count+=1
    return xx[:count][::-1],yy[:count][::-1],best[m,m]


def register(q,p,time,step_data=None):
    """Register source p to reference q; both are cellwise constant SRSFs."""
    if step_data is None:step_data=dp_steps()
    x,y,correlation=_dp_path(q,p,*step_data)
    gamma=np.interp(time,x,y);h=np.diff(time);speed=np.diff(gamma)/h
    # Exact L2 projection of (p o gamma)*sqrt(gamma') onto the cell basis.
    primitive=np.r_[0.,np.cumsum(p*h)]
    projected=np.diff(np.interp(gamma,time,primitive))/(h*np.sqrt(speed))
    distance=max(0.,float(np.sum(h*(q*q+p*p))-2*correlation))
    return gamma,projected,distance


def sphere_warp_mean(warps,weights,time,maxiter=100,tolerance=1e-9):
    """Weighted intrinsic mean, with positivity-preserving line search."""
    h=np.diff(time);speeds=np.diff(warps,axis=1)/h
    if np.any(speeds<=0):raise ValueError('Phase mean requires invertible warps')
    psi=np.sqrt(speeds);psi/=np.sqrt(np.sum(psi*psi*h,axis=1))[:,None]
    w=np.asarray(weights,float);w=w/w.sum()
    if np.any(w<0):raise ValueError('The published IPW construction uses nonnegative weights')
    current=w@psi;current/=np.sqrt(np.sum(current*current*h))
    def loss(mean):return float(w@np.arccos(np.clip(psi@(h*mean),-1.,1.))**2)
    objective=loss(current);history=[objective];converged=False;status='iteration_cap'
    norm=float('inf')
    for iteration in range(maxiter):
        dots=np.clip(psi@(h*current),-1.,1.);theta=np.arccos(dots)
        factor=np.divide(theta,np.sin(theta),out=np.ones_like(theta),where=theta>1e-8)
        tangent=(w*factor)@psi-float(w@(factor*dots))*current
        tangent-=np.sum(tangent*current*h)*current
        norm=float(np.sqrt(np.sum(tangent*tangent*h)))
        if norm<=tolerance:converged=True;status='gradient_tolerance';break
        accepted=False
        for power in range(25):
            length=2.**(-power)*norm
            trial=np.cos(length)*current+np.sin(length)*tangent/norm
            if np.any(trial<=1e-12):continue
            trial/=np.sqrt(np.sum(trial*trial*h));value=loss(trial)
            if value<=objective-1e-4*2.**(-power)*norm**2+1e-15:
                accepted=True;break
        if not accepted:status='line_search_stalled';break
        current=trial;objective=value;history.append(value)
    mean=np.r_[0.,np.cumsum(current*current*h)];mean/=mean[-1]
    return mean,dict(converged=converged,status=status,iterations=iteration+1,
        tangent_norm=norm,objective_history=history,
        minimum_mean_speed=float(np.min(np.diff(mean)/h)),
        maximum_mean_speed=float(np.max(np.diff(mean)/h)),
        mean_within_registration_speed_bounds=bool(np.all(np.diff(mean)/h>=.25-1e-10)
                                                  and np.all(np.diff(mean)/h<=4+1e-10)))


def phase_center_and_average(curves,warps,weights,time,phase_maxiter=100):
    w=np.asarray(weights,float);w=w/w.sum()
    mean_warp,info=sphere_warp_mean(warps,w,time,maxiter=phase_maxiter)
    inverse=np.interp(time,mean_warp,time)
    registered=np.stack([np.interp(np.interp(inverse,time,gamma),time,curve)
                         for curve,gamma in zip(curves,warps)])
    return w@registered,mean_warp,info


@dataclass
class ElasticCurveFit:
    curve: np.ndarray
    shape: np.ndarray
    mean_warp: np.ndarray
    risk: float
    shape_converged: bool
    shape_histories: list
    selected_start: int
    phase_info: dict


def elastic_curve_mean(curves,time,weights=None,*,maxiter=40,starts=2,
                       max_step=4,phase_maxiter=100,seed=1,tolerance=1e-5):
    """All three stages; no Sobolev constraint is imposed on this benchmark."""
    curves=np.asarray(curves,float);time=np.asarray(time,float)
    if curves.ndim!=2 or curves.shape[1]!=len(time):raise ValueError('Curve grid mismatch')
    if not np.allclose(time,np.linspace(0,1,len(time))):raise ValueError('Use a uniform unit grid')
    w=np.ones(len(curves)) if weights is None else np.asarray(weights,float)
    if np.any(w<0) or not np.isfinite(w).all() or w.sum()<=0:
        raise ValueError('Use finite nonnegative weights with positive total')
    keep=w>0;curves=curves[keep];w=w[keep];w/=w.sum()
    qs=curve_srsf(curves,time);h=np.diff(time);step_data=dp_steps(max_step)
    rng=np.random.default_rng(seed)
    indices=[int(np.argmax(w)),int(np.argmax(np.sum(qs*qs*h,axis=1)))]
    indices+=rng.permutation(len(qs)).tolist()
    initials=[w@qs];used=set()
    for index in indices:
        if len(initials)>=starts:break
        if index not in used:initials.append(qs[index].copy());used.add(index)
    def evaluate(candidate):
        fits=[register(candidate,q,time,step_data) for q in qs]
        return float(w@np.array([f[2] for f in fits])),np.stack([f[1] for f in fits]),np.stack([f[0] for f in fits])
    outputs=[];histories=[]
    for current in initials:
        value,aligned,warps=evaluate(current);history=[value];converged=False
        for _ in range(maxiter):
            update=w@aligned
            new_value,new_aligned,new_warps=evaluate(update)
            if new_value>value+1e-8*max(1.,abs(value)):
                raise RuntimeError('Exact finite-DP positive-weight objective unexpectedly increased')
            change=np.sqrt(np.sum((update-current)**2*h))
            risk_change=abs(new_value-value)
            current,value,aligned,warps=update,new_value,new_aligned,new_warps;history.append(value)
            if change<=tolerance*max(1.,np.sqrt(np.sum(current*current*h))) and risk_change<=tolerance:
                converged=True;break
        histories.append(history);outputs.append((value,current,warps,converged))
    chosen=int(np.argmin([o[0] for o in outputs]));value,shape,warps,converged=outputs[chosen]
    curve,mean_warp,phase_info=phase_center_and_average(curves,warps,w,time,phase_maxiter)
    if not np.allclose(curve[[0,-1]],w@curves[:,[0,-1]],atol=1e-10):
        raise RuntimeError('Phase centering failed to preserve weighted endpoint means')
    return ElasticCurveFit(curve,shape,mean_warp,value,converged,histories,chosen,phase_info)


def l2_error(a,b,time):
    return float(np.sqrt(np.trapezoid((np.asarray(a)-np.asarray(b))**2,time)))
