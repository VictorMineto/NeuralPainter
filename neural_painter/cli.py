"""Run reproducible brush optimization on images or the built-in gallery."""
import argparse
import json
from pathlib import Path
from dataclasses import asdict
import time
import numpy as np
from PIL import Image, ImageOps
import torch
from .scene import SCENES, make_scene
from .engine import paint, refine, mse
from .visualize import image, animation, psnr

def run(target, out, args, name):
    a=np.asarray(target,dtype=np.float32)/255
    if min(a.shape[:2])<2:
        raise ValueError("Image too narrow after resizing")
    out.mkdir(parents=True,exist_ok=True)
    target.save(out/"target.png")
    results={}
    capture=max(1,args.strokes//48)
    iterations=[0]+list(range(capture,args.strokes+1,capture))
    if iterations[-1]!=args.strokes:
        iterations.append(args.strokes)
    for strategy in (["uniform","adaptive"] if args.compare else ["adaptive"]):
        start=time.perf_counter()
        canvas,strokes,history,frames=paint(a,args.strokes,args.candidates,args.seed,strategy,capture)
        elapsed=time.perf_counter()-start
        image(canvas).save(out/f"{strategy}.png")
        animation(a,frames,out/f"{strategy}.gif",strategy.capitalize()+" search",iterations,name)
        results[strategy]={"mse":mse(canvas,a),"psnr_db":psnr(canvas,a),"seconds":elapsed,"accepted_strokes":len(strokes),"history":history}
        if strategy=="adaptive":
            (out/"strokes.json").write_text(json.dumps([asdict(s) for s in strokes],indent=2))
            if args.refine:
                start=time.perf_counter()
                refined,trace=refine(a,strokes,args.refine)
                elapsed=time.perf_counter()-start
                image(refined).save(out/"refined.png")
                animation(a,frames+[refined],out/"refined.gif","Search + Adam",iterations+["Adam"],name)
                results["refined"]={"mse":mse(refined,a),"psnr_db":psnr(refined,a),"seconds":elapsed,"total_seconds":results["adaptive"]["seconds"]+elapsed,"history":trace}
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    (out/"metrics.json").write_text(json.dumps({"scene":name,"config":config,"results":results},indent=2))
    return {k:{a:b for a,b in v.items() if a!="history"} for k,v in results.items()}

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    source=p.add_mutually_exclusive_group()
    source.add_argument("--input",type=Path)
    source.add_argument("--scene",choices=SCENES,default="alpine_dusk")
    source.add_argument("--gallery",action="store_true")
    p.add_argument("--output",type=Path,default=Path("runs/demo"))
    p.add_argument("--size",type=int,default=128)
    p.add_argument("--strokes",type=int,default=1800)
    p.add_argument("--candidates",type=int,default=32)
    p.add_argument("--seed",type=int,default=7)
    p.add_argument("--refine",type=int,default=0,help="Adam steps; optional and memory-limited")
    p.add_argument("--compare",action="store_true")
    args=p.parse_args(argv)
    if not 16<=args.size<=256 or not 1<=args.strokes<=10000 or args.candidates<1 or args.refine<0:
        p.error("Invalid size, stroke budget, candidate count or refinement steps")
    if args.refine and args.strokes*args.size**2>6_000_000:
        p.error("Refinement memory budget exceeded; reduce size/strokes or use --refine 0")
    torch.set_num_threads(2)
    if args.gallery:
        results={name:run(make_scene(name,args.size),args.output/name,args,name) for name in SCENES}
        (args.output/"summary.json").write_text(json.dumps(results,indent=2))
    elif args.input:
        with Image.open(args.input) as im:
            target=ImageOps.contain(ImageOps.exif_transpose(im).convert("RGB"),(args.size,args.size))
        results=run(target,args.output,args,args.input.stem)
    else:
        results=run(make_scene(args.scene,args.size),args.output,args,args.scene)
    print(json.dumps(results,indent=2))

if __name__=="__main__":
    main()
