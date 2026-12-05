"""CPU stochastic painter and differentiable stroke refinement."""
from dataclasses import dataclass
import numpy as np
import torch

@dataclass(frozen=True)
class Stroke:
    x: float
    y: float
    rx: float
    ry: float
    angle: float
    rgb: tuple[float, float, float]
    opacity: float

def grid(h, w):
    y,x=np.mgrid[0:h,0:w].astype(np.float32)
    return x,y

def mask(stroke, x, y):
    dx,dy=x-stroke.x,y-stroke.y
    c,s=np.cos(stroke.angle),np.sin(stroke.angle)
    q=((c*dx+s*dy)/stroke.rx)**2+((-s*dx+c*dy)/stroke.ry)**2
    return (stroke.opacity*np.exp(-2*q)).astype(np.float32)

def apply(canvas, stroke, x, y):
    a=mask(stroke,x,y)[...,None]
    return canvas*(1-a)+np.asarray(stroke.rgb,dtype=np.float32)*a

def mse(a,b):
    return float(np.mean((a-b)**2))

def paint(target, budget=1800, candidates=32, seed=7, strategy="adaptive", capture=60):
    """Greedy stochastic search. Each accepted stroke decreases pixel MSE."""
    target=np.asarray(target,dtype=np.float32)
    if target.ndim!=3 or target.shape[-1]!=3 or not np.isfinite(target).all() or target.min()<0 or target.max()>1:
        raise ValueError("Expected finite HxWx3 RGB in [0,1]")
    if min(target.shape[:2])<2 or budget<1 or candidates<1 or capture<1 or strategy not in ("adaptive","uniform"):
        raise ValueError("Invalid painting configuration")
    h,w=target.shape[:2]
    rng=np.random.default_rng(seed)
    x,y=grid(h,w)
    canvas=np.full_like(target,0.94)
    strokes=[]; frames=[canvas.copy()]; history=[mse(canvas,target)]
    for i in range(budget):
        residual=target-canvas
        weights=np.sum(residual**2,axis=-1).ravel()+1e-8
        cdf=np.cumsum(weights,dtype=np.float64)
        best=None; best_loss=history[-1]
        # Spend the last half of the budget on progressively finer detail.
        t=i/max(1,budget-1)
        scale=max(.62,min(h,w)*.20*(1-t)**4+.62)
        for _ in range(candidates):
            idx=int(np.searchsorted(cdf,rng.random()*cdf[-1],side='right')) if strategy=="adaptive" else int(rng.integers(h*w))
            cy,cx=divmod(idx,w)
            rx=max(.48,scale*rng.uniform(.55,1.8))
            ry=max(.40,rx*rng.uniform(.25,1))
            opacity=float(rng.uniform(.55,1))
            proto=Stroke(cx,cy,rx,ry,float(rng.uniform(0,np.pi)),(0,0,0),opacity)
            # Evaluate candidate in a 3-radius local window. The omitted
            # Gaussian tails are below exp(-18); acceptance uses the full canvas.
            r=int(np.ceil(3*max(rx,ry)))
            sl=(slice(max(0,cy-r),min(h,cy+r+1)),slice(max(0,cx-r),min(w,cx+r+1)))
            a=mask(proto,x[sl],y[sl])[...,None]
            old=canvas[sl]; ref=target[sl]
            rgb=np.clip(np.sum(a*(ref-(1-a)*old),axis=(0,1))/max(float(np.sum(a*a)),1e-12),0,1)
            proposal=old*(1-a)+rgb*a
            delta=np.sum((proposal-ref)**2,dtype=np.float64)-np.sum((old-ref)**2,dtype=np.float64)
            loss=history[-1]+float(delta)/target.size
            if loss<best_loss:
                best=Stroke(cx,cy,rx,ry,proto.angle,tuple(map(float,rgb)),opacity)
                best_loss=loss
        best_loss=history[-1]
        if best is not None:
            proposal=apply(canvas,best,x,y)
            exact=mse(proposal,target)
            if exact<best_loss:
                canvas=proposal
                strokes.append(best)
                best_loss=exact
        history.append(best_loss)
        if (i+1)%capture==0 or i+1==budget:
            frames.append(canvas.copy())
    return canvas,strokes,history,frames

def refine(target, strokes, steps=60, lr=.04):
    """Optimize RGB and opacity jointly with differentiable alpha compositing.
    Geometry is fixed; best checkpoint is retained, including initialization.
    """
    if steps<0 or lr<=0:
        raise ValueError("Invalid refinement configuration")
    target=torch.as_tensor(target,dtype=torch.float32)
    h,w=target.shape[:2]
    if not strokes:
        return np.full((h,w,3),.94,np.float32),[]
    x,y=grid(h,w)
    # Store fixed unit-opacity geometry once.
    masks=torch.tensor(np.stack([mask(Stroke(s.x,s.y,s.rx,s.ry,s.angle,s.rgb,1),x,y) for s in strokes]))
    rgb=torch.nn.Parameter(torch.logit(torch.tensor([s.rgb for s in strokes]).clamp(1e-5,1-1e-5)))
    alpha=torch.nn.Parameter(torch.logit(torch.tensor([s.opacity for s in strokes]).clamp(1e-5,1-1e-5)))
    opt=torch.optim.Adam([rgb,alpha],lr=lr)
    original=np.full((h,w,3),.94,np.float32)
    for s in strokes:
        original=apply(original,s,x,y)
    best=original; best_loss=mse(original,target.numpy()); history=[best_loss]
    for i in range(steps+1):
        a=(masks*alpha.sigmoid()[:,None,None]).unsqueeze(-1)
        # Reverse cumulative transmittance gives exact ordered alpha compositing.
        rev=torch.flip(1-a,[0])
        trans=torch.flip(torch.cumprod(rev,dim=0),[0])
        suffix=torch.cat([trans[1:],torch.ones_like(trans[:1])],dim=0)
        canvas=(a*suffix*rgb.sigmoid()[:,None,None,:]).sum(0)+.94*trans[0]
        loss=((canvas-target)**2).mean()
        value=float(loss.detach())
        if value<best_loss:
            best_loss=value; best=canvas.detach().numpy().copy()
        history.append(best_loss)
        if i<steps:
            opt.zero_grad(); loss.backward(); opt.step()
    return best,history
