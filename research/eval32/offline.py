"""Open sealed test metrics ONLY after final validation selection is locked."""
import json
import time
from common import *
from ladder_eval import design
from splits import clean_samples


def main():
    selected=ROOT/'research/eval32/selected/metadata.json'
    meta=json.loads(selected.read_text(encoding='utf8'))
    if 'selection_validation' not in meta:raise ValueError('Run train_matched.py before opening test')
    receipt=OUT/'test_opening_receipt.json'
    identity=dict(selected_sha256=meta['network_sha256'],metadata_sha256=digest(selected),
                  selection='validation only; all model weights locked before test metrics',
                  metric_code_sha256=digest(__file__))
    if receipt.exists() and json.loads(receipt.read_text())!=identity:
        raise ValueError('Selected model changed after opening test; preserve old results and create a new experiment')
    dump(receipt,identity)
    old=clean_samples(old_samples(),'legacy');val=[r for r in old if r['split']=='val']
    datasets={'legacy_validation':val}
    for key,folder in [('old_test','old-test'),('fresh_holdout','holdout'),('matched_validation','old-training')]:
        raw=json.loads((OUT/'labels'/folder/'labels.json').read_text(encoding='utf8'))
        datasets[key]=[dict(r,score=Board(r['fen']).score) for r in raw if r['cp_red'] is not None
                       and abs(r['cp_red'])<=1500 and (key!='matched_validation' or r['split']=='val')]
        if key=='matched_validation':datasets[key]=clean_samples(datasets[key],'matched_validation_offline')
    configs=[dict(name='N',mode='N'),dict(name='N-scale',mode='N-scale'),dict(name='E',mode='E'),
             dict(name='pilot_original_16',mode='network',baseline=1,network=str(PILOT/'student32.bin'),family='pilot')]
    seeds=[]
    for family in ('clean_original','clean_scaled','matched_scaled','augmented_matched_scaled'):
        for control in ('best16','best'):
            candidates=[]
            for seed in SEEDS:
                path=OUT/'training'/family/str(seed)/(control+'.json')
                item=json.loads(path.read_text());candidates.append((item,path.with_suffix('.bin')))
                seeds.append(dict(family=family,budget=16 if control=='best16' else 32,seed=seed,
                                  epoch=item['epoch'],metrics=item['metrics'],network_sha256=digest(path.with_suffix('.bin'))))
            m,path=min(candidates,key=lambda x:(x[0]['key'],x[0]['seed']))
            configs.append(dict(name=family+('_16' if control=='best16' else '_32'),mode='network',
                                baseline=m['baseline'],network=str(path),family=family,
                                seed=m['seed'],epoch=m['epoch'],calibration=m['metrics']['calibration'],
                                n_train=m['n_train'],training_data_sha256=m['training_data_sha256']))
    pst=np.array(json.loads((ROOT/'engine/ladder_weights.json').read_text())['delta'])
    results=[];prediction_cache={}
    for config in configs:
        net=load_network(config['network']) if config['mode']=='network' else None
        for domain,rows in datasets.items():
            # Augmented legacy arena descends from old test sources: never score it there.
            if domain=='old_test' and config.get('family','').startswith('augmented'):continue
            if domain=='old_test' and config['name'] in ('E','pilot_original_16'):continue
            pred=[]
            for r in rows:
                board=Board(r['fen'])
                if net:
                    base=board.score if config['baseline']==1 else scale_score(board.score)
                    value=base+residual(accumulators(board,net),net)
                elif config['mode']=='E':value=board.score+design(board)@pst
                else:value=evaluate(board,config['mode'])
                pred.append(value)
            stats=metrics(pred,[r['cp_red'] for r in rows],[r['group'] for r in rows],bootstrap=1000)
            prediction_cache[config['name'],domain]=np.array(pred)
            if 'calibration' in config:stats['train_calibrated_mae']=float(np.abs(np.array(pred)*config['calibration']-np.array([r['cp_red'] for r in rows])).mean())
            results.append(dict(model=config['name'],domain=domain,config=config,**stats))
        print('offline complete',config['name'],flush=True)
        dump(OUT/'offline_metrics.json',dict(selected_sha256=meta['network_sha256'],models=results,seeds=seeds,
                      note='Quantized integer inference, deployed rounding. Seed and checkpoint choices use validation only. Bootstrap conditional on fixed checkpoint.'))
    from scipy.stats import spearmanr
    differences=[]
    for left,right,domain in [('clean_scaled_16','clean_original_16','legacy_validation'),
                              ('clean_scaled_32','clean_original_32','legacy_validation'),
                              ('augmented_matched_scaled_32','matched_scaled_32','fresh_holdout')]:
        rows=datasets[domain];y=np.array([r['cp_red'] for r in rows]);groups=np.array([r['group'] for r in rows])
        a,b=prediction_cache[left,domain],prediction_cache[right,domain]
        unique=np.unique(groups);indices=[np.flatnonzero(groups==g) for g in unique]
        rng=np.random.default_rng(20261126);values=[]
        for _ in range(1000):
            take=np.concatenate([indices[i] for i in rng.integers(0,len(indices),len(indices))])
            values.append([float((np.abs(a[take]-y[take])-np.abs(b[take]-y[take])).mean()),
                           float(spearmanr(a[take],y[take]).statistic-spearmanr(b[take],y[take]).statistic)])
        interval=np.nanquantile(np.array(values),[.025,.975],axis=0)
        differences.append(dict(left=left,right=right,domain=domain,n=len(rows),groups=len(unique),
                 mae_delta=float((np.abs(a-y)-np.abs(b-y)).mean()),
                 spearman_delta=float(spearmanr(a,y).statistic-spearmanr(b,y).statistic),
                 paired_group_bootstrap_95=dict(mae=interval[:,0].tolist(),spearman=interval[:,1].tolist())))
    dump(OUT/'offline_metrics.json',dict(selected_sha256=meta['network_sha256'],models=results,seeds=seeds,
         paired_differences=differences,note='Quantized integer inference. Validation-only choices. Group bootstrap conditional on fixed checkpoints, not model-selection uncertainty.'))

if __name__=='__main__':main()
