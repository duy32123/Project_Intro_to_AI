"""Build provenance manifests; label collection is separate from test reporting."""
import argparse
import concurrent.futures
import gzip
import json
import queue
import random
import re
import sqlite3
import threading
import time
from pathlib import Path
from common import *
from board import uci,PST
from teacher import UCI


def corpus():
    with gzip.open(ROOT/'data/positions.jsonl.gz','rt',encoding='utf8') as f:return list(map(json.loads,f))


def manifests():
    old=corpus();oldkeys={canonical(r['fen']) for r in old}
    arena=json.loads((OUT/'arena_positions.json').read_text(encoding='utf8'))
    parent={r['group']:r['group'] for r in arena}
    def find(x):
        while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
        return x
    for r in arena:
        for g in r.get('linked_groups',[]):parent[find(g)]=find(r['group'])
    pools={};removed=0
    for r in arena:
        if r['canonical'] in oldkeys:removed+=1;continue
        pools.setdefault(find(r['group']),[]).append(r)
    rng=random.Random(20261126);groups=sorted(pools);rng.shuffle(groups)
    validation=set(groups[:max(1,len(groups)//5)])
    chosen=[]
    for group in groups:
        pool=pools[group][:];rng.shuffle(pool)
        for r in pool[:20]:chosen.append(dict(fen=r['fen'],group=group,
                    split='val' if group in validation else 'train',source='legacy_arena',canonical=r['canonical']))
    dump(OUT/'arena_manifest.json',chosen)
    excluded=oldkeys|{r['canonical'] for r in arena}
    # New seeded self-play sources, not old test openings. Different source games
    # for arena and offline holdout; reject symmetry-normalized overlap.
    fresh=[];holdout=[];used=set(excluded)
    for game in range(150):
        b=Board();rng=random.Random(731000+game)
        target=8+game%11
        for ply in range(70):
            moves=b.legal()
            if not moves or b.draw():break
            key=canonical(b.fen())
            take=(game<50 and ply==target) or (game>=50 and ply in (target,target+12,target+24))
            if take and key not in used and len(moves)>=2:
                r=dict(fen=b.fen(),group=f'fresh-{game}',source_game=f'fresh-{game}',
                       source='new_randomized_selfplay',seed=731000+game,ply=ply,canonical=key)
                (fresh if game<50 else holdout).append(r);used.add(key)
            if rng.random()<.4:move=rng.choice(moves)
            else:
                def score(m):
                    s,t=m;p,q=b.a[s],b.a[t]
                    return b.side*(PST[p,t]-PST[p,s]-(PST[q,t] if q else 0))+rng.uniform(0,90)
                move=max(moves,key=score)
            b.push(move)
    if len(fresh)!=50:raise RuntimeError(f'Expected 50 new arena openings, got {len(fresh)}')
    assert not ({r['canonical'] for r in fresh}&{r['canonical'] for r in holdout})
    dump(OUT/'new_openings.json',dict(schema_version=1,source='fresh self-play seeds 731000..731049',
             forbidden_sources=['old corpus (all splits)','all 500 legacy games','offline holdout'],openings=fresh))
    dump(OUT/'holdout_manifest.json',holdout)
    dump(OUT/'data_plan.json',dict(
        old_test_positions=sum(r['split']=='test' for r in old),arena_unique_fens=len(arena),
        arena_removed_old_canonical_overlap=removed,arena_selected=len(chosen),
        arena_groups=len(groups),arena_train_groups=len(groups)-len(validation),arena_val_groups=len(validation),
        group_rule='source game union all colours/matchups/openings and canonical transpositions',
        old_test_policy='Only corpus-only models evaluated on old test. Augmented models use independent new-source holdout.',
        fresh_arena_openings=len(fresh),holdout_positions=len(holdout),holdout_groups=len({r['group'] for r in holdout}),
        new_manifest_canonical_overlap_old_and_legacy=0,new_manifest_source_overlap_holdout=0,
        legacy_canonical_split_overlap={a+'/'+b:len({canonical(r['fen']) for r in old if r['split']==a}&{canonical(r['fen']) for r in old if r['split']==b})
                                        for a,b in [('train','val'),('train','test'),('val','test')]},
        legacy_cleaning='final training removes train-vs-validation/test symmetry collisions and deduplicates within split; historical pilot is exploratory only',
        origin_policy='Never use new holdout/openings or old test labels for selection; primary validation fixed old val for all models'))
    print('MANIFESTS',len(chosen),'arena training candidates,',len(fresh),'new arena openings,',len(holdout),'offline holdout',flush=True)


def label(which,engine,net,workers):
    if which in ('old-test','old-training'):
        rows=[dict(fen=r['fen'],group='old-'+str(r['game']),source_game=r['game'],split=r['split'])
              for r in corpus() if (r['split']=='test')==(which=='old-test')]
    else:rows=json.loads((OUT/('arena_manifest.json' if which=='arena' else 'holdout_manifest.json')).read_text(encoding='utf8'))
    engine=engine.resolve(strict=True);net=net.resolve(strict=True)
    meta=dict(engine_sha256=digest(engine),nnue_sha256=digest(net),requested_depth=8,
              engine_path=str(engine),nnue_path=str(net),threads=1,perspective='side_to_move',
              score_transform='cp_red = side * cp_stm; mate stored separately and excluded from CP regression',
              source_manifest_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest())
    # Capture actual UCI identification without trusting executable filename.
    import subprocess
    intro=subprocess.run([str(engine)],input='uci\nquit\n',text=True,capture_output=True,cwd=engine.parent,timeout=30)
    meta['engine_uci_ids']=[s for s in intro.stdout.splitlines() if s.startswith('id ')]
    out=OUT/'labels'/which;out.mkdir(parents=True,exist_ok=True)
    stored=out/'metadata.json'
    if stored.exists() and json.loads(stored.read_text())!=meta:raise ValueError('Teacher/manifest changed; preserve cache and choose fresh output')
    dump(stored,meta)
    local=threading.local();engines=[];lock=threading.Lock();stopping=threading.Event()
    def one(row):
        for attempt in range(3):
            if stopping.is_set():raise concurrent.futures.CancelledError()
            try:
                if not getattr(local,'uci',None):
                    local.uci=UCI(engine,net)
                    with lock:engines.append(local.uci)
                u=local.uci
                u.send('ucinewgame');u.send('isready');u.wait('readyok')
                u.send('position fen '+row['fen']);u.send('go depth 8')
                latest=None;best=None
                while True:
                    line=u.lines.get(timeout=180)
                    if line is None:raise RuntimeError('Teacher exited')
                    if line.startswith('bestmove '):best=line.split()[1];break
                    match=re.search(r'\bdepth (\d+).*?\bscore (cp|mate) (-?\d+)',line)
                    if match and 'lowerbound' not in line and 'upperbound' not in line:
                        latest=(int(match[1]),match[2],int(match[3]))
                if latest is None or latest[0]<8:raise ValueError('No exact depth-8 teacher score')
                board=Board(row['fen'])
                if best not in {uci(m) for m in board.legal()} and board.legal():raise ValueError('Illegal teacher move')
                cp=latest[2] if latest[1]=='cp' else None
                return dict(row,depth=latest[0],requested_depth=8,score_kind=latest[1],score_stm=latest[2],
                            cp_red=board.side*cp if cp is not None else None,bestmove=best,
                            perspective='side_to_move',engine_sha256=meta['engine_sha256'],nnue_sha256=meta['nnue_sha256'])
            except Exception:
                if getattr(local,'uci',None):local.uci.close();local.uci=None
                if attempt==2:raise
    try:
        with sqlite3.connect(out/'cache.sqlite') as db:
            db.execute('CREATE TABLE IF NOT EXISTS labels(fen TEXT PRIMARY KEY,payload TEXT NOT NULL)')
            done={x[0] for x in db.execute('SELECT fen FROM labels')}
            todo=[r for r in rows if r['fen'] not in done]
            print(which,'cached',len(done),'remaining',len(todo),flush=True)
            pool=concurrent.futures.ThreadPoolExecutor(workers)
            futures=[]
            try:
                futures=[pool.submit(one,r) for r in todo]
                for i,future in enumerate(concurrent.futures.as_completed(futures),1):
                    result=future.result()
                    with db:db.execute('INSERT INTO labels VALUES (?,?)',(result['fen'],json.dumps(result)))
                    if i%100==0:print(which,'labels',i,'/',len(todo),flush=True)
            except BaseException:
                stopping.set()
                for future in futures:future.cancel()
                for u in engines:u.close()
                pool.shutdown(wait=True,cancel_futures=True)
                raise
            else:pool.shutdown(wait=True)
            exported=[json.loads(x[0]) for x in db.execute('SELECT payload FROM labels ORDER BY fen')]
            dump(out/'labels.json',exported)
            if which=='arena':
                eligible=[]
                for r in exported:
                    if r['cp_red'] is None or abs(r['cp_red'])>1500:continue
                    eligible.append(dict(r,score=Board(r['fen']).score))
                dump(OUT/'arena_training.json',eligible)
            print(which,'COMPLETE',len(exported),'labels; no test metrics computed',flush=True)
    finally:
        for u in engines:u.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['manifests','label'])
    p.add_argument('--set',choices=['old-test','old-training','arena','holdout']);p.add_argument('--engine',type=Path);p.add_argument('--net',type=Path)
    p.add_argument('--workers',type=int,default=2);a=p.parse_args()
    if a.command=='manifests':manifests()
    else:
        if not a.set or not a.engine or not a.net:p.error('label needs --set --engine --net')
        label(a.set,a.engine,a.net,a.workers)
