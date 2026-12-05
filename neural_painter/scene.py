"""Reproducible, original procedural benchmark images."""
from PIL import Image, ImageDraw
import numpy as np

def landscape(size: int = 128) -> Image.Image:
    s = 512
    y, x = np.mgrid[0:s, 0:s] / (s - 1)
    t = np.clip(y * 1.5, 0, 1)[..., None]
    sky = (1-t)*np.array([28, 54, 91]) + t*np.array([247, 171, 120])
    im = Image.fromarray(sky.astype("uint8"))
    d = ImageDraw.Draw(im)
    d.ellipse((328, 64, 414, 150), fill=(255, 224, 153))
    d.polygon([(0,302),(108,127),(190,251),(270,175),(395,303),(512,185),(512,512),(0,512)], fill=(77,95,124))
    d.polygon([(62,202),(108,127),(151,196),(114,178),(99,190)], fill=(218,220,218))
    d.polygon([(0,351),(120,267),(225,343),(330,248),(512,349),(512,512),(0,512)], fill=(48,88,103))
    d.polygon([(0,380),(165,325),(261,371),(420,300),(512,341),(512,512),(0,512)], fill=(25,67,76))
    d.polygon([(0,416),(175,401),(267,416),(364,391),(512,405),(512,512),(0,512)], fill=(16,45,59))
    for cx, cy, h in [(58,444,91),(96,466,62),(454,461,100),(484,478,76)]:
        d.rectangle((cx-3,cy-h//3,cx+3,cy),fill=(14,30,39))
        for k in range(3):
            top=cy-h+k*h//5
            w=h*(0.19+0.07*k)
            d.polygon([(cx,top),(cx-w,top+h*.48),(cx+w,top+h*.48)],fill=(12,35,43))
    return im.resize((size,size),Image.Resampling.LANCZOS)
