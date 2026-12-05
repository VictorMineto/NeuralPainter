import numpy as np
import pytest
import torch
from neural_painter.engine import Stroke, grid, apply, paint, refine, mse
from neural_painter.scene import landscape
from neural_painter.visualize import animation
from PIL import Image

def target():
    return np.asarray(landscape(24),dtype=np.float32)/255

def test_alpha_compositing():
    x,y=grid(5,5)
    s=Stroke(2,2,1,1,0,(1,0,0),.5)
    result=apply(np.zeros((5,5,3),np.float32),s,x,y)
    np.testing.assert_allclose(result[2,2],[.5,0,0])
    assert result.min()>=0 and result.max()<=1

@pytest.mark.parametrize("strategy",["uniform","adaptive"])
def test_monotonic_and_reproducible(strategy):
    a=target()
    c,s,h,f=paint(a,18,6,3,strategy,4)
    d,_,j,_=paint(a,18,6,3,strategy,4)
    np.testing.assert_array_equal(c,d)
    assert h==j and all(b<=a for a,b in zip(h,h[1:]))
    assert h[-1]<h[0]
    assert len(s)<=18 and len(h)==19
    assert mse(c,a)==h[-1]

def test_refinement():
    torch.set_num_threads(1)
    a=target()
    c,s,_,_=paint(a,15,5,3)
    r,h=refine(a,s,4)
    assert mse(r,a)<=mse(c,a)+1e-7
    assert np.isfinite(r).all()
    assert all(b<=a for a,b in zip(h,h[1:]))

def test_gif(tmp_path):
    a=target()
    _,_,_,frames=paint(a,8,4,capture=2)
    path=tmp_path/"test.gif"
    animation(a,frames,path)
    with Image.open(path) as im:
        assert im.is_animated and im.n_frames>=2

def test_invalid():
    with pytest.raises(ValueError):
        paint(np.ones((4,4,3))*2)
