"""Control teacher drift: relabel old train/val with the SAME teacher as arena.

Legacy pilot comparisons remain separate. Only matched-label candidates can be
selected for the final arena; validation is identical for both matched families.
"""
import argparse
import json
from pathlib import Path
from common import *
from train import fit
from splits import clean_samples


def matched_samples():
    path=OUT/'labels/old-training/labels.json'
    rows=json.loads(path.read_text(encoding='utf8'))
    return clean_samples([dict(r,score=Board(r['fen']).score) for r in rows if r['cp_red'] is not None and abs(r['cp_red'])<=1500], 'matched')


def select():
    candidates=[]
    for family in ('matched_scaled','augmented_matched_scaled'):
        for seed in SEEDS:
            path=OUT/'training'/family/str(seed)/'best.json'
            meta=json.loads(path.read_text(encoding='utf8'))
            candidates.append((meta,path.with_name('best.bin')))
    identities={m['validation_data_sha256'] for m,_ in candidates}
    if len(identities)!=1:raise ValueError('Candidates do not share identical validation')
    meta,path=min(candidates,key=lambda x:(x[0]['key'],x[0]['tag'],x[0]['seed']))
    out=ROOT/'research/eval32/selected';out.mkdir(parents=True,exist_ok=True)
    (out/'student32.bin').write_bytes(path.read_bytes())
    teacher=json.loads((OUT/'labels/old-training/metadata.json').read_text())
    dump(out/'metadata.json',dict(meta,network_sha256=digest(out/'student32.bin'),bytes=40428,format='XQLAB032',
         baseline_num=5,baseline_den=8,baseline_rounding='truncate toward zero AFTER whole handwritten score',
         residual_rounding='llround, nearest integer half away from zero',
         float_scale='little-endian float32 promoted to float64 for dot*scale*(400/128)',
         perspective='red; negate exactly once for side-to-move',selected_before_test=True,
         selection_validation='old validation split re-labelled with same teacher as arena; no test/holdout labels used',
         teacher=teacher,candidates=[dict(tag=m['tag'],seed=m['seed'],key=m['key']) for m,_ in candidates]))
    print('FINAL SELECTION',meta['tag'],meta['seed'],meta['epoch'],meta['metrics'],flush=True)


def main():
    data=matched_samples();train=[r for r in data if r['split']=='train'];val=[r for r in data if r['split']=='val']
    arena=json.loads((OUT/'arena_training.json').read_text(encoding='utf8'))
    old_meta=json.loads((OUT/'labels/old-training/metadata.json').read_text())
    arena_meta=json.loads((OUT/'labels/arena/metadata.json').read_text())
    if any(old_meta[k]!=arena_meta[k] for k in ('engine_sha256','nnue_sha256','requested_depth')):
        raise ValueError('Teacher mismatch between matched control and arena')
    for tag,rows in [('matched_scaled',train),('augmented_matched_scaled',train+[r for r in arena if r['split']=='train'])]:
        for seed in SEEDS:fit(rows,val,.625,seed,32,tag)
    select()

if __name__=='__main__':main()
