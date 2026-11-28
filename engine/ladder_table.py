"""Train only the quiet piece/from/to ordering table on the packaged expert labels."""
import gzip,json
import numpy as np
from teacher import ROOT, ENGINE
from dataset import load
from model import train_ranker, TABLE
from board import uci
from ladder_fast import FastBoard

def table_index(b,m):
    s,t=m
    if b.side<0:
        s=(9-s//9)*9+s%9
        t=(9-t//9)*9+t%9
    return (abs(b.a[m[0]])-1)*8100+s*90+t

if __name__=='__main__':
    with gzip.open(ROOT/'data/teacher.jsonl.gz','rt') as f:
        next(f);labels=dict(json.loads(line) for line in f)
    splits={'train':[],'val':[]}
    for r in load(ROOT/'data/positions.jsonl.gz'):
        name=labels.get(r['fen'])
        if name is None: continue
        b=FastBoard(r['fen']);moves=[m for m in b.legal() if not b.a[m[1]]]
        names=[uci(m) for m in moves]
        if len(moves)>1 and name in names:
            splits[r['split']].append(([[table_index(b,m)] for m in moves],names.index(name)))
    w,stats=train_ranker(splits['train'],splits['val'],4,42)
    np.save(ENGINE/'ladder_table.npy',w[:TABLE])
    stats['eligible']={k:len(v) for k,v in splits.items()}
    (ENGINE/'ladder_table_metrics.json').write_text(json.dumps(stats,indent=2))
