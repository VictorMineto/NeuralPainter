"""Export high-fidelity side-by-side GIFs and measured error maps."""
from PIL import Image, ImageDraw, ImageFont, ImageOps
import numpy as np
import math

def image(a):
    return Image.fromarray(np.uint8(np.clip(a,0,1)*255+.5))

def psnr(a,b):
    return -10*math.log10(max(float(np.mean((a-b)**2)),1e-12))

def animation(target, frames, path, label="Adaptive stochastic painter", iterations=None, name="Neural Painter"):
    side=240; margin=24; gap=16
    width=side*3+margin*2+gap*2; height=side+155
    try:
        title=ImageFont.truetype("DejaVuSans-Bold.ttf",21)
        font=ImageFont.truetype("DejaVuSans.ttf",14)
    except OSError:
        title=font=ImageFont.load_default()
    if iterations is None:
        iterations=list(range(len(frames)))
    if len(iterations)!=len(frames):
        raise ValueError("One iteration label is required per frame")
    output=[]
    for i,frame in enumerate(frames):
        panel=Image.new("RGB",(width,height),"#101b2c")
        d=ImageDraw.Draw(panel)
        d.text((margin,13),"NEURAL PAINTER  /  "+name.replace("_"," ").upper(),font=title,fill="#f1f5f9")
        d.text((margin,43),label,font=font,fill="#9fb4ca")
        err=np.sqrt(np.mean((frame-target)**2,axis=-1))
        v=np.clip(err*4,0,1)
        heat=np.stack([np.clip(v*2,0,1),v*v,.10*(1-v)],axis=-1)
        for j,(im,caption) in enumerate([(image(target),"01  REFERENCE"),(image(frame),"02  CANVAS"),(image(heat),"03  ERROR  /  4x RMSE")]):
            x=margin+j*(side+gap)
            d.text((x,68),caption,font=font,fill="#9fb4ca")
            panel.paste(ImageOps.pad(im,(side,side),method=Image.Resampling.BICUBIC,color="#101b2c"),(x,89))
        d.text((margin,side+102),f"Iteration {iterations[i]}    |    PSNR {psnr(frame,target):.2f} dB    |    MSE {np.mean((frame-target)**2):.7f}",font=font,fill="#e1eaf2")
        d.rounded_rectangle((margin,side+128,width-margin,side+136),4,fill="#2c3b4e")
        d.rounded_rectangle((margin,side+128,margin+max(8,int((width-2*margin)*i/max(1,len(frames)-1))),side+136),4,fill="#70d6b3")
        output.append(panel)
    output[0].save(path,save_all=True,append_images=output[1:],duration=[120]*(len(output)-1)+[2000],loop=0,disposal=2)
