// Standalone reference gallery generator. Run with Node.js 18+.
import fs from 'node:fs';
function build(name){
 const N=64,B=1800,C=24,clamp=x=>Math.max(0,Math.min(1,x));
 const mix=(a,b,t)=>a.map((v,k)=>(v+(b[k]-v)*clamp(t))/255);
 function color(x,y){let c;
 const set=(a)=>a.map(v=>v/255), circle=(u,v,r)=>((x-u)**2+(y-v)**2)<r*r;
 if(name==="alpine_dusk"){c=mix([25,43,86],[252,170,113],y*1.6);if(circle(.73,.22,.085))c=set([255,224,153]);if(y>.59-.32*Math.exp(-((x-.22)**2)/.012)-.23*Math.exp(-((x-.7)**2)/.015))c=set([83,101,135]);if(y>.70-.15*Math.sin(x*9)**2)c=set([49,91,109]);if(y>.80-.12*Math.sin(x*5+1)**2)c=set([26,68,80]);if(y>.86+.03*Math.sin(x*14))c=set([16,45,59]);}
 else if(name==="sunset_harbor"){c=mix([68,42,99],[255,184,113],y*1.9);if(circle(.65,.35,.135))c=set([255,226,155]);if(y>.52){c=mix([118,100,145],[24,57,79],(y-.52)/.48);if(Math.abs(x-.65)<.035+.4*(y-.52)&&Math.sin(y*230+Math.sin(x*45)*2)>.35)c=mix([153,120,130],[254,180,102],.8-(y-.52));}for(const [u,v,s] of [[.25,.72,.16],[.77,.67,.10],[.51,.85,.23]]){if(y>v&&y<v+s*.10&&Math.abs(x-u)<s*.65)c=set([19,35,54]);if(y<v-.015&&y>v-s&&x<u&&x>u-(y-v+s)*.55)c=set([255,220,168]);if(y<v-.015&&y>v-s*.82&&x>u+.01&&x<u+.01+(y-v+s*.82)*.45)c=set([219,125,94]);}}
 else if(name==="desert_monolith"){c=mix([43,87,117],[255,206,151],y*1.5);if(circle(.22,.27,.12))c=set([255,226,163]);if(y>.59+.05*Math.sin(10*x))c=mix([214,147,94],[237,184,117],(y-.58)*3);if(y>.76+.055*Math.sin(x*8+1))c=set([194,117,77]);if(y>.88+.03*Math.cos(x*13))c=set([150,78,66]);if(x>.54&&x<.75&&y>.20+Math.abs(x-.65)*.85&&y<.66)c=set(x<.65?[196,135,106]:[105,76,80]);}
 else {c=mix([14,42,48],[47,83,74],y);for(let j=0;j<7;j++){let u=.10+j*.132,v=.43+.19*Math.sin(j*2.15),r=.085+.02*Math.cos(j);if(y>v&&Math.abs(x-u-.035*(y-v))<.006)c=set([141,173,110]);for(let k=0;k<7;k++){let a=2*Math.PI*k/7+j*.4;if(circle(u+r*.7*Math.cos(a),v+r*.7*Math.sin(a),r*.48))c=set([[234,126,99],[245,195,104],[166,143,201],[105,196,181]][j%4]);}if(circle(u,v,r*.37))c=set([255,230,167]);}}
 return c}
 const a=new Float32Array(N*N*3);
 for(let y=0;y<N;y++)for(let x=0;x<N;x++){let q=[0,0,0];for(let dx of [.25,.75])for(let dy of [.25,.75]){let c=color((x+dx)/N,(y+dy)/N);for(let k=0;k<3;k++)q[k]+=c[k]/4}a.set(q.map(v=>Math.round(v*255)/255),(y*N+x)*3)}
 let state=7;const rand=()=>{state=(Math.imul(1664525,state)+1013904223)>>>0;return state/4294967296};let canvas=new Float32Array(a.length).fill(.94);
 const loss=()=>{let z=0;for(let i=0;i<a.length;i++)z+=(canvas[i]-a[i])**2;return z/a.length};let history=[loss()],frames=[canvas.slice()],labels=[0],accepted=0;
 for(let i=0;i<B;i++){let cdf=new Float64Array(N*N),total=0;for(let p=0;p<cdf.length;p++){let e=1e-8;for(let k=0;k<3;k++)e+=(a[p*3+k]-canvas[p*3+k])**2;cdf[p]=total+=e}let best=0,stroke=null,scale=.62+N*.20*(1-i/(B-1))**4;
 for(let j=0;j<C;j++){let q=rand()*total,l=0,r=cdf.length-1;while(l<r){let m=(l+r)>>1;if(cdf[m]<=q)l=m+1;else r=m}let cx=l%N,cy=(l/N)|0,rx=Math.max(.48,scale*(.55+1.25*rand())),ry=Math.max(.4,rx*(.25+.75*rand())),op=.55+.45*rand(),ang=Math.PI*rand(),co=Math.cos(ang),si=Math.sin(ang),rad=Math.ceil(3*Math.max(rx,ry)),x0=Math.max(0,cx-rad),x1=Math.min(N-1,cx+rad),y0=Math.max(0,cy-rad),y1=Math.min(N-1,cy+rad),w=x1-x0+1,alphas=new Float32Array(w*(y1-y0+1)),den=0,num=[0,0,0];
 for(let y=y0;y<=y1;y++)for(let x=x0;x<=x1;x++){let dx=x-cx,dy=y-cy,z=op*Math.exp(-2*(((co*dx+si*dy)/rx)**2+((-si*dx+co*dy)/ry)**2));alphas[(y-y0)*w+x-x0]=z;den+=z*z;let p=(y*N+x)*3;for(let k=0;k<3;k++)num[k]+=z*(a[p+k]-(1-z)*canvas[p+k]);}
 let rgb=num.map(v=>clamp(v/Math.max(den,1e-12))),delta=0;for(let y=y0;y<=y1;y++)for(let x=x0;x<=x1;x++){let z=alphas[(y-y0)*w+x-x0],p=(y*N+x)*3;for(let k=0;k<3;k++){let old=canvas[p+k]-a[p+k],next=old+z*(rgb[k]-canvas[p+k]);delta+=next*next-old*old}}
 if(delta<best){best=delta;stroke={x0,x1,y0,y1,w,alphas,rgb}}
 }
 if(stroke){let {x0,x1,y0,y1,w,alphas,rgb}=stroke,prev=canvas;canvas=canvas.slice();for(let y=y0;y<=y1;y++)for(let x=x0;x<=x1;x++){let z=alphas[(y-y0)*w+x-x0],p=(y*N+x)*3;for(let k=0;k<3;k++)canvas[p+k]=prev[p+k]*(1-z)+rgb[k]*z}if(loss()<history.at(-1))accepted++;else canvas=prev}
 history.push(loss());if([30,60,120,180,240,360,480,720,960,1200,1500,1800].includes(i+1)){frames.push(canvas.slice());labels.push(i+1)}
 }
 const b64=bytes=>{let s="",abc="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";for(let i=0;i<bytes.length;i+=3){let a=bytes[i],b=bytes[i+1]||0,c=bytes[i+2]||0;s+=abc[a>>2]+abc[((a&3)<<4)|(b>>4)]+(i+1<bytes.length?abc[((b&15)<<2)|(c>>6)]:"=")+(i+2<bytes.length?abc[c&63]:"=")}return s};
 function png(panels){let w=N*panels.length,raw=[];for(let y=0;y<N;y++){raw.push(0);for(let p of panels)for(let x=0;x<N*3;x++)raw.push(Math.round(clamp(p[y*N*3+x])*255))}let z=[120,1],s1=1,s2=0;for(let i=0;i<raw.length;i+=65535){let n=Math.min(65535,raw.length-i);z.push(i+n===raw.length?1:0,n&255,n>>8,(~n)&255,((~n)>>8)&255);for(let j=i;j<i+n;j++){let b=raw[j];z.push(b);s1=(s1+b)%65521;s2=(s2+s1)%65521}}z.push(s2>>8,s2&255,s1>>8,s1&255);let out=[137,80,78,71,13,10,26,10],u32=n=>[(n>>>24)&255,(n>>>16)&255,(n>>>8)&255,n&255];function chunk(t,d){out.push(...u32(d.length));let crc=0xffffffff;for(let v of [...t].map(c=>c.charCodeAt(0)).concat(d)){out.push(v);crc^=v;for(let j=0;j<8;j++)crc=(crc>>>1)^((crc&1)?0xedb88320:0)}out.push(...u32((crc^0xffffffff)>>>0))}chunk("IHDR",[...u32(w),...u32(N),8,2,0,0,0]);chunk("IDAT",z);chunk("IEND",[]);return b64(out)}
 function gif(){
 // Smooth display resampling and a per-frame median-cut palette, preserving
 // the original floating-point reconstruction and measured metrics.
 const S=192,W=S*2,H=S,bytes=[],str=s=>{for(const c of s)bytes.push(c.charCodeAt(0))},u16=n=>bytes.push(n&255,n>>8);
 str("GIF89a");u16(W);u16(H);bytes.push(0x70,0,0);
 bytes.push(0x21,0xff,11);str("NETSCAPE2.0");bytes.push(3,1,0,0,0);
 function sample(p,x,y,k){
   let u=Math.max(0,Math.min(N-1,(x+.5)*N/S-.5)),v=Math.max(0,Math.min(N-1,(y+.5)*N/S-.5));
   let l=Math.floor(u),t=Math.floor(v),r=Math.min(N-1,l+1),b=Math.min(N-1,t+1),dx=u-l,dy=v-t;
   return Math.round(255*clamp((1-dy)*((1-dx)*p[(t*N+l)*3+k]+dx*p[(t*N+r)*3+k])+dy*((1-dx)*p[(b*N+l)*3+k]+dx*p[(b*N+r)*3+k])));
 }
 function palette(rgb){
   const hist=new Map();for(let i=0;i<rgb.length;i+=3){const r=rgb[i],g=rgb[i+1],b=rgb[i+2],key=((r>>3)<<10)|((g>>3)<<5)|(b>>3);let q=hist.get(key);if(!q){q=[0,0,0,0,key];hist.set(key,q)}q[0]+=r;q[1]+=g;q[2]+=b;q[3]++}
   const colors=[...hist.values()].map(q=>[q[0]/q[3],q[1]/q[3],q[2]/q[3],q[3],q[4]]);
   const box=c=>{let lo=[255,255,255],hi=[0,0,0],n=0;for(let p of c){for(let k=0;k<3;k++){lo[k]=Math.min(lo[k],p[k]);hi[k]=Math.max(hi[k],p[k])}n+=p[3]}let ranges=hi.map((v,k)=>v-lo[k]),axis=ranges.indexOf(Math.max(...ranges));return {c,n,axis,score:c.length>1?ranges[axis]*Math.sqrt(n):-1}};
   let boxes=[box(colors)];while(boxes.length<256){let j=0;for(let i=1;i<boxes.length;i++)if(boxes[i].score>boxes[j].score)j=i;let q=boxes[j];if(q.score<0)break;q.c.sort((a,b)=>a[q.axis]-b[q.axis]);let n=0,m=0;while(m<q.c.length-1&&n<q.n/2)n+=q.c[m++][3];m=Math.max(1,Math.min(q.c.length-1,m));boxes.splice(j,1,box(q.c.slice(0,m)),box(q.c.slice(m)))}
   let pal=boxes.map(q=>[0,1,2].map(k=>Math.round(q.c.reduce((s,p)=>s+p[k]*p[3],0)/q.n)));
   const lookup=new Map();for(let p of colors){let best=Infinity,j=0;for(let i=0;i<pal.length;i++){let d=(p[0]-pal[i][0])**2+(p[1]-pal[i][1])**2+(p[2]-pal[i][2])**2;if(d<best){best=d;j=i}}lookup.set(p[4],j)}
   let indexed=new Uint8Array(rgb.length/3);for(let i=0;i<indexed.length;i++)indexed[i]=lookup.get(((rgb[i*3]>>3)<<10)|((rgb[i*3+1]>>3)<<5)|(rgb[i*3+2]>>3));
   while(pal.length<256)pal.push([0,0,0]);return {pal,indexed};
 }
 for(let f=0;f<frames.length;f++){
   const rgb=new Uint8Array(W*H*3);for(let y=0;y<H;y++)for(let x=0;x<W;x++)for(let k=0;k<3;k++)rgb[(y*W+x)*3+k]=sample(x<S?a:frames[f],x%S,y,k);
   const {pal,indexed}=palette(rgb);
   bytes.push(0x21,0xf9,4,4);u16(f===frames.length-1?350:25);bytes.push(0,0,0x2c);u16(0);u16(0);u16(W);u16(H);bytes.push(0x87);for(let p of pal)bytes.push(...p);bytes.push(8);
   // GIF LZW, reset before the 9-bit dictionary overflows.
   let data=[],acc=0,bits=0,dict=new Map(),next=258;const code=n=>{acc|=n<<bits;bits+=9;while(bits>=8){data.push(acc&255);acc>>=8;bits-=8}};
   code(256);let prefix=indexed[0];for(let i=1;i<indexed.length;i++){let v=indexed[i],key=prefix*256+v;if(dict.has(key)){prefix=dict.get(key);continue}code(prefix);if(next<510){dict.set(key,next++)}else{code(256);dict.clear();next=258}prefix=v}code(prefix);code(257);if(bits)data.push(acc&255);
   for(let j=0;j<data.length;j+=255){let b=data.slice(j,j+255);bytes.push(b.length,...b)}bytes.push(0);
 }
 bytes.push(0x3b);return b64(bytes)
 }
 const metrics={scene:name,implementation:"JavaScript reference; truncated local Gaussian, independent RNG",size:N,iterations:B,candidates:C,seed:7,accepted,initial_mse:history[0],final_mse:history.at(-1),psnr_db:-10*Math.log10(history.at(-1)),checkpoints:[240,480,960,1800].map(i=>({iteration:i,psnr_db:-10*Math.log10(history[i])})),history};
 return {target:png([a]),final:png([canvas]),comparison:png([a,...[240,480,960,1800].map(i=>frames[labels.indexOf(i)])]),animation:gif(),metrics}
}
for(const name of process.argv.slice(2).length?process.argv.slice(2):["alpine_dusk","sunset_harbor","desert_monolith","abstract_garden"]){const r=build(name),dir='assets/gallery/'+name;fs.mkdirSync(dir,{recursive:true});fs.mkdirSync('neural_painter/data',{recursive:true});for(const [path,key] of [['neural_painter/data/'+name+'.png','target'],[dir+'/final.png','final'],[dir+'/comparison.png','comparison'],[dir+'/painting.gif','animation']])fs.writeFileSync(path,Buffer.from(r[key],'base64'));fs.writeFileSync(dir+'/metrics.json',JSON.stringify(r.metrics,null,2));console.log(name,r.metrics.psnr_db);}
