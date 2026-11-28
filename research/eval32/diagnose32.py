"""Pair/sibling diagnosis for N vs N+32. Requires numpy and the engine modules.
pairs: python research/eval32/diagnose32.py pairs DIRECTORY_WITH_GAME_JSON
siblings: python research/eval32/diagnose32.py siblings parents.jsonl checkpoint.bin --engine FILE --net FILE
Each parent row: {"fen":"...", "group":"source-game-or-opening-group"}.
"""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import struct
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'engine'))

EXPECTED = "7c67f09a557d5536d622cd147677ec3fe5d4dbd8df0bee843ff72b964e4be189"

def bootstrap(values, counts):
    rng = np.random.default_rng(3160)
    estimates = []
    for _ in range(100):
        i = rng.integers(0, len(values), (500, len(values)))
        estimates.extend(values[i].sum(1) / counts[i].sum(1))
    return np.quantile(estimates, [.025, .975]).tolist()

def pairs(folder):
    grouped = collections.defaultdict(dict)
    tally = collections.Counter()
    for path in folder.rglob('*.json'):
        r = json.loads(path.read_text(encoding='utf-8-sig'))
        if not isinstance(r, dict) or {r.get('red'),r.get('black')} != {'N','N+32'}:
            continue
        g = r['fen']
        y = {'1-0':1.,'0-1':0.,'1/2-1/2':.5}[r['result']]
        value = y if r['red']=='N' else 1-y
        if r['red'] in grouped[g]: raise ValueError(f'Duplicate colour for {g}')
        grouped[g][r['red']] = value
        tally[value] += 1
    if len(grouped)!=50 or any(len(v)!=2 for v in grouped.values()) or [tally[k] for k in (1,.5,0)]!=[51,24,25]:
        raise ValueError(f'Expected the reported 50 complete pairs, 51/24/25. Found {len(grouped)} openings, {tally}')
    x=np.array([sum(v.values())/2 for v in grouped.values()])
    print('N score, percentile paired bootstrap 95%, histogram of pair averages:',x.mean(),bootstrap(x,np.ones(len(x))),dict(collections.Counter(x)))

def model(path):
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=EXPECTED: raise ValueError('Expected the arena checkpoint, not the pilot')
    w=np.frombuffer(raw,'i1',40320,8).reshape(1260,32)
    bias=np.frombuffer(raw,'<i2',32,40328)
    head=np.frombuffer(raw,'i1',32,40392)
    scale=struct.unpack_from('<f',raw,40424)[0]
    def residual(b):
        acc=[]
        for flip in (False,True):
            ids=[]
            for s,p in enumerate(b.a):
                if p:
                    q=-p if flip else p
                    t=(9-s//9)*9+s%9 if flip else s
                    ids.append((abs(q)-1+7*(q<0))*90+t)
            acc.append(np.clip(bias+w[ids].sum(0,dtype=np.int32),0,128))
        return int((acc[0]-acc[1])@head)*scale*400/128
    return residual

def metrics(y,x):
    i,j=np.triu_indices(len(x),1)
    a=np.sign(x[i]-x[j]); b=np.sign(y[i]-y[j])
    den=math.sqrt(float(a@a)*float(b@b))
    chosen=x==max(x)
    return dict(tau=float(a@b)/den if den else None,top1=float(np.mean(y[chosen]==max(y))),
                regret=float(max(y)-np.mean(y[chosen])))

def siblings(args):
    from board import Board, uci
    from teacher import UCI,digest
    pred=model(args.checkpoint)
    parents=[json.loads(s) for s in args.parents.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    if len({p['fen'] for p in parents})!=len(parents): raise ValueError('Duplicate parents')
    ident=f'{digest(args.engine)}:{digest(args.net)}:{args.depth}'
    engine=UCI(args.engine.resolve(),args.net.resolve())
    results=[]; skipped=collections.Counter()
    try:
        with sqlite3.connect(args.cache) as db:
            db.execute('CREATE TABLE IF NOT EXISTS labels(k TEXT PRIMARY KEY,cp INTEGER)')
            for row in parents:
                board=Board(row['fen']);side=board.side; vals=[]; children=[]
                for m in board.legal():
                    name=uci(m); cap=board.push(m);fen=board.fen();key=ident+fen
                    label=db.execute('SELECT cp FROM labels WHERE k=?',(key,)).fetchone()
                    if label is None:
                        cp=None
                        if board.legal(first=True):
                            engine.send('ucinewgame');engine.send('isready');engine.wait('readyok')
                            engine.send('position fen '+fen);engine.send('go depth '+str(args.depth))
                            while True:
                                line=engine.lines.get(timeout=120)
                                if line is None:raise RuntimeError('Pikafish exited')
                                if line.startswith('bestmove '):break
                                hit=re.search(r'\bdepth (\d+) .*?score (cp|mate) (-?\d+)',line)
                                if hit and int(hit[1])==args.depth and 'bound' not in line:
                                    cp=-int(hit[3]) if hit[2]=='cp' else None
                        with db:db.execute('INSERT INTO labels VALUES (?,?)',(key,cp))
                    else:cp=label[0]
                    base=math.trunc(5*board.score/8);r=pred(board)
                    def rnd(v):return math.copysign(math.floor(abs(v)+.5),v)
                    vals.append([cp,side*board.score,side*base]+[side*(base+rnd(l*r)) for l in (.25,.5,1)])
                    children.append(dict(move=name,capture=bool(cap),scores=vals[-1]))
                    board.pop(m,cap)
                if len(vals)<2 or any(v[0] is None for v in vals):
                    skipped['terminal_mate_or_missing_depth_or_single_move']+=1;continue
                arr=np.array(vals,float);names=['N','scale','lambda25','lambda50','N+32']
                results.append(dict(group=row['group'],fen=row['fen'],children=children,metrics={n:metrics(arr[:,0],arr[:,i+1]) for i,n in enumerate(names)}))
    finally:engine.close()
    args.output.write_text(json.dumps(dict(teacher=ident,skipped=skipped,parents=results)),encoding='utf-8')
    print('parents kept:',len(results),'skipped:',skipped)
    for k in ('tau','top1','regret'):
        grouped=collections.defaultdict(list)
        for row in results:
            m=row['metrics'];a=m['N'][k];b=m['N+32'][k]
            if a is not None and b is not None:grouped[row['group']].append(b-a)
        if grouped:
            sums=np.array([sum(v) for v in grouped.values()]);counts=np.array([len(v) for v in grouped.values()])
            print(k,'N+32 minus N:',sums.sum()/counts.sum(),'95%:',bootstrap(sums,counts),'parents:',counts.sum(),'groups:',len(counts))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='cmd',required=True)
    q=sub.add_parser('pairs');q.add_argument('folder',type=Path)
    q=sub.add_parser('siblings');q.add_argument('parents',type=Path);q.add_argument('checkpoint',type=Path)
    q.add_argument('--engine',type=Path,required=True);q.add_argument('--net',type=Path,required=True)
    q.add_argument('--depth',type=int,default=8);q.add_argument('--cache',default='sibling_labels.sqlite')
    q.add_argument('--output',type=Path,default=Path('sibling_results.json'))
    a=parser.parse_args()
    if a.cmd=='pairs':pairs(a.folder)
    else:siblings(a)
