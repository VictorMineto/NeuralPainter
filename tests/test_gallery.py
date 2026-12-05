import json
import numpy as np
import pytest
from PIL import Image
from neural_painter.scene import SCENES, make_scene
from neural_painter.cli import main
from neural_painter.engine import paint, mse

@pytest.mark.parametrize("name",SCENES)
def test_builtin_scene(name):
    target=np.asarray(make_scene(name,32),dtype=np.float32)/255
    assert target.shape==(32,32,3)
    assert np.std(target)>.05
    canvas,_,history,_=paint(target,24,8)
    assert mse(canvas,target)<history[0]
    assert all(b<=a for a,b in zip(history,history[1:]))

def test_gallery(tmp_path):
    main(["--gallery","--output",str(tmp_path),"--size","16","--strokes","6","--candidates","4"])
    data=json.loads((tmp_path/"summary.json").read_text())
    assert set(data)==set(SCENES)
    for name in SCENES:
        with Image.open(tmp_path/name/"adaptive.gif") as im:
            assert im.is_animated
        assert (tmp_path/name/"strokes.json").exists()
