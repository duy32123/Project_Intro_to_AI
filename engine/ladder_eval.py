"""Distill teacher position scores into an incremental, symmetric piece-square table."""
import argparse
import gzip
import json
import queue
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from board import Board, PST
from dataset import load
from teacher import ROOT, ENGINE, REV, UCI, digest, resolve_engine

MODEL=ENGINE/'ladder_weights.json'
DATA=ROOT/'data/ladder_scores.jsonl.gz'

def index(piece, sq):
    rank,file=divmod(sq,9)
    if piece<0: rank=9-rank
    return (abs(piece)-1)*50+rank*5+min(file,8-file)

def design(board):
    x=np.zeros(350)
    for s,p in enumerate(board.a):
        if p: x[index(p,s)]+=1 if p>0 else -1
    return x

def activate(path=MODEL):
    model=json.loads(Path(path).read_text())
    w=model['delta']
    for p,s in PST:
        PST[p,s]+=round(w[index(p,s)])*(1 if p>0 else -1)

def collect(engine, depth, workers):
    rows=[r for r in load(ROOT/'data/positions.jsonl.gz') if r['split']!='test']
    threads=threading.local(); engines=[]
    def one(r):
        if not hasattr(threads,'uci'):
            threads.uci=UCI(engine,engine.parent/'pikafish.nnue')
            engines.append(threads.uci)
        u=threads.uci
        u.send('ucinewgame'); u.send('isready'); u.wait('readyok')
        u.send('position fen '+r['fen']); u.send('go depth '+str(depth))
        score=None
        while True:
            line=u.lines.get(timeout=120)
            if line is None: raise RuntimeError('teacher terminated')
            if line.startswith('bestmove '): break
            m=re.search(r'\bdepth (\d+) .*?score (cp|mate) (-?\d+)',line)
            if m and int(m[1])==depth and 'bound' not in line:
                score=int(m[3]) if m[2]=='cp' else None
        return [r['fen'],r['split'],score]
    tmp=DATA.with_suffix('.tmp')
    try:
        with ThreadPoolExecutor(workers) as pool,gzip.open(tmp,'wt') as f:
            for r in pool.map(one,rows): f.write(json.dumps(r)+'\n')
        tmp.replace(DATA)
    finally:
        for u in engines: u.close()

def fit(depth):
    X=[]; Y=[]; folds=[]
    for s in gzip.open(DATA,'rt'):
        fen,split,cp=json.loads(s)
        if cp is None or abs(cp)>1500: continue
        b=Board(fen)
        X.append(design(b)); Y.append(b.side*cp-b.score); folds.append(split)
    x,y,tr=np.array(X),np.array(Y),np.array(folds)=='train'
    gram=x[tr].T@x[tr]; rhs=x[tr].T@y[tr]
    candidates=[]
    for ridge in (3,30,300):
        w=np.linalg.solve(gram+ridge*np.eye(350),rhs)
        err=np.mean(np.abs(y[~tr]-x[~tr]@w.round()))
        candidates.append((float(err),ridge,w))
    err,ridge,w=min(candidates,key=lambda a:a[0])
    model=dict(method='ridge CP residual with original PST prior',teacher='Pikafish',depth=depth,
               scores_sha256=digest(DATA),train=int(tr.sum()),validation=int((~tr).sum()),
               val_mae_before=float(np.abs(y[~tr]).mean()),val_mae_after=err,ridge=ridge,delta=w.round().astype(int).tolist())
    MODEL.write_text(json.dumps(model))
    print({k:v for k,v in model.items() if k!='delta'},flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--collect',action='store_true');p.add_argument('--engine')
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    if a.collect: collect(resolve_engine(a.engine),8,a.workers)
    fit(8)
