"""Freeze symmetry-clean splits using FEN only, never test scores."""
import gzip
import json
from common import *


def clean_samples(rows, name):
    with gzip.open(ROOT/'data/positions.jsonl.gz','rt',encoding='utf8') as f:corpus=list(map(json.loads,f))
    test={canonical(r['fen']) for r in corpus if r['split']=='test'}
    validation={canonical(r['fen']) for r in corpus if r['split']=='val'}
    seen={'train':set(),'val':set()};clean=[];counts={}
    for row in rows:
        split=row['split'];key=canonical(row['fen'])
        reason=None
        if split not in seen:reason='not_train_or_val'
        elif key in test:reason='overlap_sealed_test_geometry'
        elif split=='train' and key in validation:reason='overlap_validation_geometry'
        elif key in seen[split]:reason='within_split_canonical_duplicate'
        if reason:counts[reason]=counts.get(reason,0)+1;continue
        seen[split].add(key);clean.append(row)
    assert not seen['train']&seen['val']
    dump(OUT/('split_audit_'+name+'.json'),dict(
        rule='Priority test > val > train; remove lower-priority geometry collisions and deduplicate canonical per split before training',
        canonical='normalize side to move by colour/rank flip, then minimum horizontal mirror',
        input_n=len(rows),kept_n=len(clean),excluded=counts,
        counts={s:sum(r['split']==s for r in clean) for s in seen},
        groups={s:len({r['group'] for r in clean if r['split']==s}) for s in seen},
        test_scores_read=False,train_val_canonical_overlap=0,train_test_canonical_overlap=0,
        validation_test_canonical_overlap=0))
    return clean

if __name__=='__main__':
    rows=clean_samples(old_samples(),'legacy')
    print('Clean legacy train/validation:',len(rows))
