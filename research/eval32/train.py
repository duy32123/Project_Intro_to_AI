"""32 epochs x 3 fixed seeds. Checkpoints and RNG/optimizer state each epoch."""
import argparse
import json
import struct
import time
from pathlib import Path
import numpy as np
import torch
from common import *


def inputs(rows):
    result=np.full((len(rows),2,32),1260,dtype=np.int64)
    for i,r in enumerate(rows):
        for view,ids in enumerate(feature_ids(Board(r['fen']))):result[i,view,:len(ids)]=ids
    return torch.from_numpy(result)


def quantize(params):
    w,v,b=[p.detach().cpu().numpy() for p in params]
    wq=np.rint(w*128).clip(-127,127).astype('i1')
    bq=np.rint(b*128).clip(-32768,32767).astype('<i2')
    scale=np.float32(max(float(np.max(np.abs(v)))/127,1e-12))
    vq=np.rint(v/scale).clip(-127,127).astype('i1')
    return b'XQLAB032'+wq.tobytes()+bq.tobytes()+vq.tobytes()+struct.pack('<f',scale)


def quant_predict(raw,xx,base):
    w=np.frombuffer(raw,dtype='i1',count=40320,offset=8).reshape(1260,32)
    b=np.frombuffer(raw,dtype='<i2',count=32,offset=40328)
    head=np.frombuffer(raw,dtype='i1',count=32,offset=40392).astype(np.int32)
    scale=struct.unpack_from('<f',raw,40424)[0]
    w=torch.from_numpy(np.vstack([w,np.zeros((1,32),dtype='i1')]).astype(np.int32))
    b=torch.from_numpy(b.astype(np.int32));head=torch.from_numpy(head)
    result=[]
    with torch.no_grad():
        for offset in range(0,len(xx),512):
            acc=(w[xx[offset:offset+512]].sum(2,dtype=torch.int32)+b).clamp(0,128)
            dot=((acc[:,0]-acc[:,1])*head).sum(1).numpy()
            result.extend(signed_round(dot.astype(float)*scale*(400.0/128.0)))
    return np.array(base)+np.array(result)


def fit(rows,validation,baseline,seed,epochs,tag):
    torch.set_num_threads(1);torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    out=OUT/'training'/tag/str(seed);out.mkdir(parents=True,exist_ok=True)
    xx=inputs(rows);vx=inputs(validation)
    yy=torch.tensor([(r['cp_red']-r['score']*baseline)/400 for r in rows],dtype=torch.float32)
    base_train=[r['score'] if baseline==1 else scale_score(r['score']) for r in rows]
    base_val=[r['score'] if baseline==1 else scale_score(r['score']) for r in validation]
    target=np.array([r['cp_red'] for r in validation]);train_y=np.array([r['cp_red'] for r in rows])
    # Float training retains pilot's exact baseline; deployed metrics use truncation.
    w=torch.nn.Parameter(torch.randn(1260,32)*.055)
    v=torch.nn.Parameter(torch.randn(32)*.1)
    bias=torch.nn.Parameter(torch.full((32,),.35))
    params=[w,v,bias]
    optimizer=torch.optim.Adam(params,lr=.0012)
    history=[];best=None;start=0
    checkpoint=out/'latest.pt'
    contract=dict(tag=tag,seed=seed,epochs=epochs,baseline=baseline,n_train=len(rows),n_validation=len(validation),
                  training_data_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest(),
                  validation_data_sha256=hashlib.sha256(json.dumps(validation,sort_keys=True).encode()).hexdigest(),
                  selection='max quantized validation Spearman; tie min train-calibrated validation MAE; then earliest epoch',
                  validation_source='unchanged old validation; no test labels accessed',
                  code_sha256=digest(__file__),torch_version=torch.__version__)
    if checkpoint.exists():
        saved=torch.load(checkpoint,weights_only=False,map_location='cpu')
        if saved['contract']!=contract:raise ValueError('Training resume contract changed')
        for p,value in zip(params,saved['params']):p.data.copy_(value)
        optimizer.load_state_dict(saved['optimizer']);rng.bit_generator.state=saved['rng']
        torch.set_rng_state(saved['torch_rng']);history=saved['history'];best=saved['best'];start=saved['epoch']
    dump(out/'config.json',contract)
    # Checkpoint policy is fixed before reading any sealed test labels.
    for epoch in range(start,epochs):
        begin=time.perf_counter()
        order=rng.permutation(len(rows))
        for offset in range(0,len(order),192):
            batch=order[offset:offset+192];ids=xx[batch].clone()
            if rng.random()<.5:
                valid=ids!=1260
                ids[valid]=ids[valid]//90*90+ids[valid]%90//9*9+8-ids[valid]%9
            padded=torch.cat([w,torch.zeros(1,32)],0)
            z=(padded[ids].sum(2)+bias).clamp(0,1)
            prediction=(z[:,0]-z[:,1])@v
            loss=torch.nn.functional.huber_loss(prediction,yy[batch],delta=1)+.00005*(w*w).sum()
            optimizer.zero_grad();loss.backward();optimizer.step()
        raw=quantize(params)
        pred=quant_predict(raw,vx,base_val)
        train_pred=quant_predict(raw,xx,base_train)
        cal=calibration(train_pred,train_y)
        stats=metrics(pred,target)
        stats.update(epoch=epoch+1,calibration=cal,calibrated_mae=float(np.abs(pred*cal-target).mean()),
                     elapsed_seconds=time.perf_counter()-begin)
        key=(-stats['spearman'],stats['calibrated_mae'],epoch+1)
        if best is None or tuple(key)<tuple(best['key']):
            best=dict(key=list(key),metrics=stats,epoch=epoch+1)
            (out/'best.bin').write_bytes(raw)
            dump(out/'best.json',dict(contract,**best,weight_sha256=digest(out/'best.bin')))
        if epoch<16:
            control=out/'best16.json'
            prev=json.loads(control.read_text()) if control.exists() else None
            if prev is None or tuple(key)<tuple(prev['key']):
                (out/'best16.bin').write_bytes(raw)
                dump(control,dict(contract,key=list(key),metrics=stats,epoch=epoch+1,
                                  weight_sha256=digest(out/'best16.bin')))
        history.append(stats);dump(out/'history.json',history)
        state=dict(contract=contract,params=[p.detach().clone() for p in params],optimizer=optimizer.state_dict(),
                   rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),history=history,best=best,epoch=epoch+1)
        tmp=checkpoint.with_suffix('.tmp');torch.save(state,tmp);tmp.replace(checkpoint)
        print(f'{tag} seed={seed} epoch={epoch+1}/{epochs} rho={stats["spearman"]:.6f} '
              f'MAE={stats["mae"]:.3f} calibrated={stats["calibrated_mae"]:.3f}',flush=True)
    return out


def main():
    p=argparse.ArgumentParser();p.add_argument('--augmented',type=Path);p.add_argument('--epochs',type=int,default=32)
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS);p.add_argument('--select',action='store_true')
    a=p.parse_args()
    if not 1<=a.epochs<=32:raise ValueError('epochs must be 1..32')
    data=old_samples();train=[r for r in data if r['split']=='train'];val=[r for r in data if r['split']=='val']
    if a.augmented:
        extra=json.loads(a.augmented.read_text(encoding='utf8'))
        train+= [r for r in extra if r['split']=='train']
        configs=[('augmented_scaled',.625)]
    else:configs=[('old_original',1.),('old_scaled',.625)]
    for tag,baseline in configs:
        for seed in a.seeds:fit(train,val,baseline,seed,a.epochs,tag)
    if a.select:
        candidates=[]
        for path in (OUT/'training').glob('*scaled/*/best.json'):
            candidates.append((json.loads(path.read_text()),path.with_name('best.bin')))
        chosen,path=min(candidates,key=lambda x:(x[0]['key'],x[0]['tag'],x[0]['seed']))
        out=ROOT/'research/eval32/selected';out.mkdir(parents=True,exist_ok=True)
        (out/'student32.bin').write_bytes(path.read_bytes())
        dump(out/'metadata.json',dict(chosen,network_sha256=digest(out/'student32.bin'),
                 format='XQLAB032',bytes=40428,baseline_num=5,baseline_den=8,
                 baseline_rounding='truncate toward zero AFTER whole handwritten score',
                 residual_rounding='llround, nearest integer half away from zero',
                 float_scale='little-endian float32 promoted to float64 for dot*scale*(400/128)',
                 perspective='red; negate exactly once for side-to-move',selected_before_test=True,
                 candidates=[dict(tag=m['tag'],seed=m['seed'],key=m['key']) for m,_ in candidates]))
        print('SELECTED',chosen['tag'],chosen['seed'],chosen['epoch'],chosen['metrics'],flush=True)

if __name__=='__main__':main()
