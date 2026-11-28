import sys,gzip,json,numpy as np
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'engine'))   # board.py / dataset.py are shared with the engine
def index(piece, sq):
    rank,file=divmod(sq,9)
    if piece<0: rank=9-rank
    return (abs(piece)-1)*50+rank*5+min(file,8-file)

def design(board):
    x=np.zeros(350)
    for s,p in enumerate(board.a):
        if p: x[index(p,s)]+=1 if p>0 else -1
    return x


from board import Board,geometry
xs=[];ys=[];split=[];groups=[]
from dataset import load
games={r['fen']:r['game'] for r in load(ROOT/'data/positions.jsonl.gz')}
for line in gzip.open(ROOT/'data/ladder_scores.jsonl.gz','rt'):
 f,k,c=json.loads(line)
 if c is None or abs(c)>1500: continue
 b=Board(f); rel=np.zeros(16)
 for side in [-1,1]:
  king=b.kings[side]
  for ray in geometry(4,king):
   occupied=[b.a[s] for s in ray if b.a[s]]
   for idx,p in enumerate(occupied[:3]):
    if p*side<0 and abs(p) in (4,5):
     rel[(abs(p)-4)*3+idx]-=side
   if occupied and occupied[0]*side>0:
    for j,p in enumerate(occupied[1:3]):
     if p*side<0 and abs(p) in (4,5):
      rel[6+(abs(p)-4)*2+j]-=side
  for s,p in enumerate(b.a):
   if p!=-2*side:continue
   for t,leg in geometry(p,s):
    if t==king:rel[10+(b.a[leg]!=0)]-=side
 xs.append(np.r_[design(b),rel[:12]]);ys.append(b.side*c-b.score);split.append(k=='train');groups.append(games[f])
x=np.array(xs); y=np.array(ys); tr=np.array(split)
for n in (350,362):
 xx=x[:,:n]; gram=xx[tr].T@xx[tr]; rhs=xx[tr].T@y[tr]
 res=[]
 for lam in (3,30,300):
  w=np.linalg.solve(gram+lam*np.eye(n),rhs).round()
  errors=np.abs(y[~tr]-xx[~tr]@w)
  res.append((np.mean(errors),lam,errors))
 err,lam,es=min(res,key=lambda a:a[0]);print(n,lam,err)
 if n==350:base=es
 else:
  gs=np.array(groups)[~tr];ids=np.unique(gs); means=np.array([np.sum((es-base)[gs==g]) for g in ids]);cnt=np.array([(gs==g).sum() for g in ids]); sel=np.random.default_rng(42).integers(0,len(ids),(10000,len(ids)))
  print('games',len(ids),'paired bootstrap, validation delta',np.quantile(means[sel].sum(1)/cnt[sel].sum(1),[.025,.975]))

np.save("baseline_errors.npy",base)
