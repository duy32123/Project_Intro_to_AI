"""Controlled baseline-1 versus baseline-5/8 with symmetry-clean old labels."""
from common import *
from splits import clean_samples
from train import fit

if __name__=='__main__':
    data=clean_samples(old_samples(),'legacy')
    train=[r for r in data if r['split']=='train'];val=[r for r in data if r['split']=='val']
    for tag,baseline in [('clean_original',1.),('clean_scaled',.625)]:
        for seed in SEEDS:fit(train,val,baseline,seed,32,tag)
