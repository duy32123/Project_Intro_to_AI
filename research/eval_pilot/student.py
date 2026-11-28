import gzip,json,sys,numpy as np,time
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'engine'))   # board.py / dataset.py are shared with the engine
from board import Board
from dataset import load
games={r['fen']:r['game'] for r in load(ROOT/'data/positions.jsonl.gz')}
xs=[];rs=[];ys=[];ts=[];ids=[]
for line in gzip.open(ROOT/'data/ladder_scores.jsonl.gz','rt'):
 f,sp,cp=json.loads(line)
 if cp is None or abs(cp)>1500:continue
 b=Board(f); x=np.zeros((2,1260),np.float32)
 for side in (0,1):
  for s,p in enumerate(b.a):
   if p:
    q=p if side==0 else -p;t=s if side==0 else (9-s//9)*9+s%9
    x[side,((abs(q)-1)+7*(q<0))*90+t]=1
 xs.append(x);ys.append((b.side*cp-b.score)/400);ts.append(sp=='train');ids.append(games[f])
x=np.array(xs);del xs
y=np.array(ys,np.float32);tr=np.array(ts);gs=np.array(ids)[~tr]
rng=np.random.default_rng(3160);h=32
w=rng.normal(0,.055,(1260,h)).astype('f');v=rng.normal(0,.1,h).astype('f');bias=np.full(h,.35,'f')
params=[w,v,bias]; m=[np.zeros_like(p) for p in params];vel=[a.copy() for a in m]
def pred(xx):
 a=xx@w+bias
 z=a.clip(0,1);return (z[:,0]-z[:,1])@v,z,a
best=None;step=0
for epoch in range(16):
 idx=rng.permutation(np.nonzero(tr)[0])
 for k in range(0,len(idx),192):
  batch=idx[k:k+192]; xx=x[batch]; target=y[batch]
  if rng.random()<.5:xx=xx.reshape(-1,2,14,10,9)[:,:,:,:,::-1].reshape(-1,2,1260)
  out,z,a=pred(xx); grad=(out-target).clip(-1,1)/len(batch)
  gz=grad[:,None,None]*np.array([1,-1],'f')[None,:,None]*v[None,None,:]*((a>0)&(a<1))
  g=[xx.reshape(-1,1260).T@gz.reshape(-1,h)+.0001*w,(z[:,0]-z[:,1]).T@grad,gz.sum(axis=(0,1))]
  step+=1
  for p,mm,vv,gg in zip(params,m,vel,g):
   mm*=.9;mm+=.1*gg;vv*=.999;vv+=.001*gg**2
   p-=.0012*(mm/(1-.9**step))/(np.sqrt(vv/(1-.999**step))+1e-8)
 e=np.abs(pred(x[~tr])[0]-y[~tr])*400;mae=e.mean()
 if best is None or mae<best[0]:best=(mae,epoch+1,[p.copy() for p in params])
print('best float MAE',best[:2])
w,v,bias=best[2];w[:]=np.round(w*128).clip(-127,127)/128;bias[:]=np.round(bias*128)/128
scale=np.max(np.abs(v))/127;v[:]=np.round(v/scale)*scale
print('sim quantized MAE',np.abs(pred(x[~tr])[0]-y[~tr]).mean()*400,'range',w.min(),w.max())

import struct
wq=np.rint(w*128).astype('i1')
bq=np.rint(bias*128).astype('<i2')
vq=np.rint(v/scale).astype('i1')
path=Path('student32.bin')
path.write_bytes(b'XQLAB032'+wq.tobytes()+bq.tobytes()+vq.tobytes()+struct.pack('<f',scale))
# Integer-accumulator reference on the held-out validation rows.
err=[]
for xx,target in zip(x[~tr],y[~tr]):
    acc=[bq.astype(np.int32)+wq[np.flatnonzero(z)].sum(axis=0,dtype=np.int32) for z in xx]
    diff=np.clip(acc[0],0,128)-np.clip(acc[1],0,128)
    residual=float(diff@vq.astype(np.int32))*float(scale)*400/128
    err.append(abs(residual-target*400))
print('integer MAE',np.mean(err),'binary bytes',path.stat().st_size)
if Path('baseline_errors.npy').exists():
    delta=np.array(err)-np.load('baseline_errors.npy')
    ids=np.unique(gs); sums=np.array([delta[gs==i].sum() for i in ids])
    counts=np.array([(gs==i).sum() for i in ids])
    pick=np.random.default_rng(42).integers(0,len(ids),(10000,len(ids)))
    print('delta vs PST, by-game bootstrap 95%',np.quantile(sums[pick].sum(1)/counts[pick].sum(1),[.025,.975]))
