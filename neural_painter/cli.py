"""Command-line entry point; all results are generated, never hard-coded."""
import argparse
import json
from pathlib import Path
from dataclasses import asdict
import time
import numpy as np
from PIL import Image, ImageOps
import torch
from .scene import landscape
from .engine import paint, refine, mse
from .visualize import image, animation, psnr

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path)
    p.add_argument("--output",type=Path,default=Path("runs/demo"))
    p.add_argument("--size",type=int,default=96)
    p.add_argument("--strokes",type=int,default=240)
    p.add_argument("--candidates",type=int,default=24)
    p.add_argument("--seed",type=int,default=7)
    p.add_argument("--refine",type=int,default=40)
    p.add_argument("--compare",action="store_true")
    args=p.parse_args()
    if not 16<=args.size<=256 or not 1<=args.strokes<=2000 or args.candidates<1 or args.refine<0:
        p.error("Invalid size, stroke budget, candidate count or refinement steps")
    if args.refine and args.strokes*args.size**2>6_000_000:
        p.error("Refinement memory budget exceeded; reduce size/strokes or use --refine 0")
    torch.set_num_threads(2)
    target=ImageOps.contain(ImageOps.exif_transpose(Image.open(args.input)).convert("RGB"),(args.size,args.size)) if args.input else landscape(args.size)
    a=np.asarray(target,dtype=np.float32)/255
    if min(a.shape[:2])<2: p.error("Image too narrow after resizing")
    out=args.output; out.mkdir(parents=True,exist_ok=True)
    target.save(out/"target.png")
    results={}
    for strategy in (["uniform","adaptive"] if args.compare else ["adaptive"]):
        start=time.perf_counter()
        canvas,strokes,history,frames=paint(a,args.strokes,args.candidates,args.seed,strategy,max(1,args.strokes//36))
        image(canvas).save(out/f"{strategy}.png")
        animation(a,frames,out/f"{strategy}.gif",strategy.capitalize()+" stochastic painter")
        results[strategy]={"mse":mse(canvas,a),"psnr_db":psnr(canvas,a),"seconds":time.perf_counter()-start,"accepted_strokes":len(strokes),"history":history}
        if strategy=="adaptive":
            (out/"strokes.json").write_text(json.dumps([asdict(s) for s in strokes],indent=2))
            if args.refine:
                start=time.perf_counter()
                refined,trace=refine(a,strokes,args.refine)
                image(refined).save(out/"refined.png")
                animation(a,frames+[refined],out/"refined.gif","Stochastic search + Adam refinement")
                results["refined"]={"mse":mse(refined,a),"psnr_db":psnr(refined,a),"seconds":time.perf_counter()-start,"history":trace}
    (out/"metrics.json").write_text(json.dumps({"config":{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},"results":results},indent=2))
    print(json.dumps({k:{a:b for a,b in v.items() if a!="history"} for k,v in results.items()},indent=2))

if __name__=="__main__":
    main()
