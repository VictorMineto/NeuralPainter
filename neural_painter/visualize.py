"""Export image panels, animated GIFs and measured convergence."""
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import math

def image(a):
    return Image.fromarray(np.uint8(np.clip(a,0,1)*255+.5))

def animation(target, frames, path, label="Adaptive stochastic painter"):
    side=256; margin=24; gap=18
    width=side*2+margin*2+gap; height=side+132
    try:
        title=ImageFont.truetype("DejaVuSans-Bold.ttf",19)
        font=ImageFont.truetype("DejaVuSans.ttf",13)
    except OSError:
        title=font=ImageFont.load_default()
    output=[]
    for i,frame in enumerate(frames):
        panel=Image.new("RGB",(width,height),"#101b2c")
        d=ImageDraw.Draw(panel)
        d.text((margin,14),"NEURAL PAINTER  /  INVERSE GRAPHICS",font=title,fill="#f1f5f9")
        d.text((margin,46),"REFERENCE",font=font,fill="#9fb4ca")
        d.text((margin+side+gap,46),"OPTIMIZED CANVAS",font=font,fill="#9fb4ca")
        panel.paste(image(target).resize((side,side),Image.Resampling.BICUBIC),(margin,68))
        panel.paste(image(frame).resize((side,side),Image.Resampling.BICUBIC),(margin+side+gap,68))
        err=float(np.mean((frame-target)**2))
        d.text((margin,side+80),f"{label}   |   MSE {err:.5f}",font=font,fill="#e1eaf2")
        d.rounded_rectangle((margin,side+105,width-margin,side+113),4,fill="#2c3b4e")
        d.rounded_rectangle((margin,side+105,margin+max(8,int((width-2*margin)*i/max(1,len(frames)-1))),side+113),4,fill="#70d6b3")
        output.append(panel)
    output[0].save(path,save_all=True,append_images=output[1:],duration=[140]*(len(output)-1)+[1800],loop=0,disposal=2)

def psnr(a,b):
    err=float(np.mean((a-b)**2))
    return -10*math.log10(max(err,1e-12))
