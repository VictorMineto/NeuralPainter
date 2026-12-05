"""Original procedural artwork bundled as RGB benchmark targets."""
from importlib.resources import files
from PIL import Image

SCENES = ("alpine_dusk", "sunset_harbor", "desert_monolith", "abstract_garden")

def make_scene(name: str = "alpine_dusk", size: int = 128) -> Image.Image:
    if name not in SCENES:
        raise ValueError(f"Unknown scene: {name}. Choose from {SCENES}")
    if size < 2:
        raise ValueError("Size must be at least 2")
    resource=files("neural_painter").joinpath("data",name+".png")
    with resource.open("rb") as f, Image.open(f) as im:
        return im.convert("RGB").resize((size,size),Image.Resampling.LANCZOS)

def landscape(size: int = 128) -> Image.Image:
    """Backward-compatible alias for the original landscape benchmark."""
    return make_scene("alpine_dusk",size)
