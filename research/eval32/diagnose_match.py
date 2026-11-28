"""Frozen-checkpoint diagnostics. Never trains or modifies the demo binaries.
python -B -u research/eval32/diagnose_match.py all
"""
import argparse,collections,concurrent.futures,ctypes as ct,json,math,os,random,re,sqlite3,subprocess,sys,threading,time
from pathlib import Path
import numpy as np
from scipy.stats import kendalltau
from common import ROOT,digest,dump,load_network,accumulators,residual,scale_score
from board import Board,uci,PST,Z,TURN
from teacher import UCI
import ladder_tree32 as original32
from ladder_tree import NativeSearch,Cancel
from search import Search,INF

OUT=ROOT/'research/eval32/diagnosis_n32'
MODELS={'N':(0,0.),'lambda0':(1,0.),'lambda0.25':(2,.25),'lambda0.5':(2,.5),'N+32':(2,1.)}
SEED=20261126
EXPECTED='7c67f09a557d5536d622cd147677ec3fe5d4dbd8df0bee843ff72b964e4be189'


def log(message):
    OUT.mkdir(parents=True,exist_ok=True)
    print(message,flush=True)
    with (OUT/'progress.log').open('a',encoding='utf8') as f:f.write(str(message)+'\n')


def elo(p):
    return float(400*np.log10(p/(1-p))) if 0<p<1 else ('-inf' if p<=0 else '+inf')


def bootstrap(sums,counts,seed=3160,n=50000):
    rng=np.random.default_rng(seed);sums=np.array(sums);counts=np.array(counts);values=[]
    for _ in range((n+499)//500):
        take=rng.integers(0,len(sums),(min(500,n-len(values)),len(sums)))
        values.extend(sums[take].sum(1)/counts[take].sum(1))
    return np.quantile(values,[.025,.975]).tolist()


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    candidates=[]
    for p in (ROOT/'runs').glob('*/summary.json'):
        s=json.loads(p.read_text(encoding='utf8'))
        if any(h.get('left')=='N' and h.get('right')=='N+32' and h.get('wdl')==[51,24,25] for h in s.get('matchups',[])):candidates.append(p.parent)
    if len(candidates)!=1:raise ValueError(f'Expected exactly one matching run: {candidates}')
    run=candidates[0];config=json.loads((run/'config.json').read_text());summary=json.loads((run/'summary.json').read_text())
    assert config['artifacts']['student32']==EXPECTED
    checkpoint=ROOT/'research/eval32/selected/student32.bin';assert digest(checkpoint)==EXPECTED
    for name,path in [('native32','engine/native/windows-x64-tree32.dll'),('native_baseline','engine/native/windows-x64-tree.dll')]:
        assert digest(ROOT/path)==config['artifacts'][name]
    groups=collections.defaultdict(list);tally=collections.Counter();traces=collections.defaultdict(list)
    game_manifest=[];reasons=collections.Counter()
    for path in sorted(run.glob('game-*.json')):
        g=json.loads(path.read_text())
        if {g['red'],g['black']}!={'N','N+32'}:continue
        value={'1-0':1.,'0-1':0.,'1/2-1/2':.5}[g['result']]
        if g['red']!='N':value=1-value
        groups[g['fen']].append(dict(file=path.name,red=g['red'],black=g['black'],result=g['result'],N_points=value))
        tally[value]+=1;reasons[g['reason']]+=1
        b=Board(g['fen'])
        for move in g['moves']:
            legal={uci(m):m for m in b.legal()};assert move in legal,(path,move);b.push(legal[move])
        if g['reason']=='no_legal_moves':
            assert not b.legal();winner=g['black'] if b.side==1 else g['red']
            assert g['result']==('1-0' if winner==g['red'] else '0-1')
        for t in g.get('traces',[]):traces[g['red'] if t['side']==1 else g['black']].append(t)
        game_manifest.append(dict(file=path.name,sha256=digest(path),fen=g['fen']))
    problems=[];pair_rows=[]
    opening_ids={r['fen']:r['group'] for r in config['opening_manifest']['openings']}
    for fen,pair in groups.items():
        if len(pair)!=2 or {g['red'] for g in pair}!={'N','N+32'}:problems.append(dict(fen=fen,games=pair))
        pair_rows.append(dict(opening_id=opening_ids.get(fen),fen=fen,games=pair,N_points=sum(g['N_points'] for g in pair)))
    assert len(groups)==50 and not problems and [tally[k] for k in (1,.5,0)]==[51,24,25]
    assert set(groups)==set(config['openings'])
    pair_rows.sort(key=lambda r:r['opening_id']);x=np.array([r['N_points']/2 for r in pair_rows])
    ci=bootstrap(x,np.ones(50));old=next(h for h in summary['matchups'] if h['right']=='N+32')
    trace_stats={}
    for name,ts in traces.items():
        measured=[t for t in ts if 'nodes' in t and 'elapsed' in t and 'depth' in t]
        trace_stats[name]=dict(moves=len(ts),mean_depth=float(np.mean([t['depth'] for t in measured])),
             nodes=sum(t['nodes'] for t in measured),elapsed=sum(t['elapsed'] for t in measured),
             pooled_nps=sum(t['nodes'] for t in measured)/sum(t['elapsed'] for t in measured),
             zero_depth=sum(t['depth']==0 for t in measured))
    assert len(set(opening_ids.values()))==50 and all(r['opening_id'] for r in pair_rows)
    dump(OUT/'pairs.json',dict(run=str(run.relative_to(ROOT)),config=config,summary_row=old,
         WDL_N=[51,24,25],N_score=float(x.mean()),N_score_bootstrap_95=ci,N_delta_elo=elo(x.mean()),
         N_delta_elo_bootstrap_95=[elo(c) for c in ci],N32_score=1-float(x.mean()),
         N32_score_bootstrap_95=[1-ci[1],1-ci[0]],N32_delta_elo=elo(1-x.mean()),
         N32_delta_elo_bootstrap_95=[elo(1-ci[1]),elo(1-ci[0])],
         pair_points_histogram={str(p):sum(r['N_points']==p for r in pair_rows) for p in (0,.5,1,1.5,2)},
         missing_duplicate_unswapped=problems,rows=pair_rows,trace_stats=trace_stats,reasons=dict(reasons),
         game_manifest=game_manifest,bootstrap=dict(seed=3160,replicates=50000,unit='whole two-colour opening pair'),
         comparison_to_summary=dict(score_matches=old['score']==float(x.mean()),bootstrap_95_from_summary=old['paired_bootstrap_score_95'],
                                   hoeffding_95_from_summary=old['score_interval_95'])))
    meta=json.loads((ROOT/'research/eval32/selected/metadata.json').read_text())
    assert meta['baseline']==.625
    frozen=OUT/'checkpoint.bin'
    if frozen.exists():assert digest(frozen)==EXPECTED
    else:frozen.write_bytes(checkpoint.read_bytes())
    dump(OUT/'checkpoint_metadata.json',meta)
    holdout=ROOT/'research/eval32/results/holdout_manifest.json'
    parents=json.loads(holdout.read_text());random.Random(SEED).shuffle(parents);parents=parents[:300]
    manifest=[]
    for i,row in enumerate(parents):
        b=Board(row['fen']);children=[]
        for m in b.legal():
            captured=b.push(m)
            children.append(dict(move=uci(m),fen=b.fen(),capture=bool(captured),captured_piece=captured))
            b.pop(m,captured)
        manifest.append(dict(row,id=i,children=children))
    path=OUT/'parents.jsonl';text=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in manifest)
    if path.exists():assert path.read_text(encoding='utf8')==text,'Parent list changed'
    else:path.write_text(text,encoding='utf8')
    dump(OUT/'manifest.json',dict(seed=SEED,parents=len(manifest),source_games=len({r['group'] for r in manifest}),
        source=str(holdout.relative_to(ROOT)),source_sha256=digest(holdout),parents_sha256=digest(path),
        legal_children=sum(len(r['children']) for r in manifest),checkpoint_sha256=EXPECTED,
        selection='Use all 290 available fresh holdout parents, shuffled before any child labels. No resampling after exclusion.'))
    log(f'Confirmed {run.name}: 50 complete pairs, N 51/24/25, bootstrap score {ci}; frozen {len(manifest)} parents')


def parents():return [json.loads(s) for s in (OUT/'parents.jsonl').read_text(encoding='utf8').splitlines()]


def build():
    native=OUT/'native';native.mkdir(exist_ok=True)
    source=(ROOT/'engine/native/tree_eval32.c').read_text()
    replacement='''static double diagnose_lambda=1.0;
static int diagnose_residual(const Tree *t){
    int dot=0;
    for(int j=0;j<32;j++){
        int a=t->acc[0][j],b=t->acc[1][j];
        a=a<0?0:a>128?128:a;b=b<0?0:b>128?128:b;
        dot+=(a-b)*t->network->head[j];
    }
    return (int)llround((double)dot*(double)t->network->scale*(400.0/128.0)*diagnose_lambda);
}
static int static_eval(const Tree *t){'''
    source=source.replace('static int static_eval(const Tree *t){',replacement).replace(
        'if(t->evaluator==2)red+=eval32_residual(t->acc,t->network);','if(t->evaluator==2)red+=diagnose_residual(t);')
    source+='''
EXPORT int diagnose_child(const Piece *board,int side,int score,int gameply,uint64_t key,uint64_t turn,
 const uint64_t *z,const int *pst,const uint64_t *prior,int nprior,int mode,const Eval32Net *net,
 double lambda,int *out,uint64_t *nodes){
 if(nprior<1 || nprior>241 || mode<0 || mode>2 || !net)return -1;
 Tree *t=diagnostic_tree(board,side,score,pst,mode,net);if(!t)return -2;
 t->stack=calloc(MAX_PLY,sizeof(Frame));if(!t->stack){free(t);return -3;}
 t->z=z;t->key=key;t->turn=turn;t->root_ply=gameply-1;
 memcpy(t->previous,prior,nprior*sizeof(uint64_t));t->previous_len=nprior;
 diagnose_lambda=lambda;
 out[0]=static_eval(t);
 t->cancel=diagnose_never_cancel;
 out[1]=quiet_search(t,-INF,INF,1,3);
 *nodes=t->nodes;free(t->stack);free(t);return 0;
}
'''
    source=source.replace('EXPORT int diagnose_child(', 'static int diagnose_never_cancel(void){return 0;}\nEXPORT int diagnose_child(')
    path=native/'diagnose.c';path.write_text(source,encoding='utf8');binary=native/'diagnose.dll'
    spec=native/'build.json';sources={n:digest(ROOT/'engine/native'/n) for n in ('tree_eval32.c','tree.c','movegen.c','eval32.h')}
    if spec.exists() and binary.exists():
        old=json.loads(spec.read_text())
        if old['diagnose_source_sha256']==digest(path) and old['binary_sha256']==digest(binary):return
    zig=ROOT/'tools/zig-0.13/ziglang/zig.exe'
    cmd=[str(zig),'cc','-O3','-target','x86_64-windows-gnu','-shared','-I',str(ROOT/'engine/native'),str(path),'-o',str(binary)]
    env=os.environ.copy();env['ZIG_GLOBAL_CACHE_DIR']=str(ROOT/'research/eval32/results/zig-cache');env['ZIG_LOCAL_CACHE_DIR']=str(native/'zig-local')
    subprocess.run(cmd,env=env,check=True)
    dump(spec,dict(command=cmd,sources=sources,diagnose_source_sha256=digest(path),binary_sha256=digest(binary),
        changes='Separate diagnostic DLL; residual multiplier and standalone full-window child static/q exports only; demo sources and DLL untouched'))
    log('Built isolated diagnostic DLL')


class Native:
    def __init__(self):
        self.lib=ct.CDLL(str(OUT/'native/diagnose.dll'));I=ct.c_int;U=ct.c_uint64;P=ct.POINTER
        self.lib.diagnose_child.argtypes=[P(ct.c_int8),I,I,I,U,U,P(U),P(I),P(U),I,I,P(original32.Network),ct.c_double,P(I),P(U)]
        self.lib.diagnose_child.restype=I
        self.pst=(I*1350)(*[PST.get((p,s),0) for p in range(-7,8) for s in range(90)])
        self.z=(U*1350)(*[Z.get((p,s),0) for p in range(-7,8) for s in range(90)])
        self.net=original32.Network.from_buffer_copy((OUT/'checkpoint.bin').read_bytes()[8:])
    def child(self,b,model):
        mode,lam=MODELS[model];out=(ct.c_int*2)();nodes=ct.c_uint64();prior=list(b.count.elements())
        rc=self.lib.diagnose_child((ct.c_int8*90)(*b.a),b.side,b.score,b.ply,b.key,TURN,self.z,self.pst,
             (ct.c_uint64*len(prior))(*prior),len(prior),mode,ct.byref(self.net),lam,out,ct.byref(nodes))
        assert rc==0,rc
        return [-out[0],-out[1]],nodes.value # child STM -> parent STM


def native_tests():
    native=Native();net=load_network(OUT/'checkpoint.bin');stop=threading.Event();checks=0
    for row in parents()[:10]:
        b=Board(row['fen']);values={name:[] for name in MODELS}
        before=(b.fen(),b.score,b.key,b.count.copy())
        for m in b.legal():
            q=b.push(m)
            raw=residual(accumulators(b,net),net,False);base=scale_score(b.score)
            for name,(mode,lam) in MODELS.items():
                pair,_=native.child(b,name);values[name].append(pair[1])
                expect=b.score if mode==0 else base+(int(np.sign(lam*raw)*np.floor(abs(lam*raw)+.5)) if mode==2 else 0)
                assert pair[0]==-b.side*expect,(name,pair,expect)
            reference=-Search().quiescence(b,-INF,INF,1,3)
            assert values['N'][-1]==reference,(row,m,values['N'][-1],reference)
            b.pop(m,q);checks+=1
        assert before==(b.fen(),b.score,b.key,b.count)
        for name in ('N','lambda0','N+32'):
            if name=='N':engine=NativeSearch('B',None,stop,False)
            else:
                original32.configure('N-scale' if name=='lambda0' else 'N+32',OUT/'checkpoint.bin')
                engine=original32.NativeSearch32('B',None,stop,False)
            engine.play_mode=True;r=engine.run(b,1)
            assert r['score']==max(values[name]),(name,row['fen'],r,max(values[name]))
    # Tie-sensitive metrics cross-check the supplied diagnose32.py.
    from diagnose32 import metrics as previous_metrics
    for y,x in [([2,2,1],[3,3,2]),([3,2,1],[1,1,1]),([1,1,1],[3,2,1]),([1,3,2],[2,3,1])]:
        a=move_metrics(np.array(y),np.array(x));b=previous_metrics(np.array(y,float),np.array(x,float))
        assert a['top1']==b['top1'] and a['regret']==b['regret']
        assert (a['tau'] is None and b['tau'] is None) or abs(a['tau']-b['tau'])<1e-12
    dump(OUT/'native_tests.json',dict(passed=True,parents=10,child_checks=checks,
        checks=['N static equals handwritten evaluator','lambda0 exactly N-scale; lambda1 exactly deployed integer N+32',
                'N full-window q equals Python N q at ply1 left3','max child q equals actual demo DLL depth1 play-mode root for all three evaluators',
                'make/undo parent invariant','tie metrics equal existing diagnose32 metrics']))
    log(f'Native full-window tests passed on 10 parents / {checks} children')


def teacher_identity():
    metadata=json.loads((ROOT/'research/eval32/results/labels/holdout/metadata.json').read_text())
    engine=Path(metadata['engine_path']);net=Path(metadata['nnue_path'])
    assert digest(engine)==metadata['engine_sha256'] and digest(net)==metadata['nnue_sha256']
    return dict(engine_path=str(engine),nnue_path=str(net),engine_sha256=digest(engine),nnue_sha256=digest(net),
         depth=8,threads=1,hash_MB=16,multipv=1,perspective='child side to move; negate once for parent side to move',
         reset='ucinewgame and isready between every child',version=metadata['engine_uci_ids'])


def collect(limit=None):
    identity=teacher_identity();meta=OUT/'teacher.json'
    if meta.exists():assert json.loads(meta.read_text())==identity
    else:dump(meta,identity)
    rows=parents()[:limit];items={c['fen']:c for r in rows if len(r['children'])>=2 for c in r['children']}
    # Independent polarity controls for Red and Black, with an obvious rook capture.
    control=Board()
    control.a[0]=0;control.a[54]=-4 # Black rook hangs on a3 in a full starting army.
    control=Board(control.fen())
    flipped=Board(control.fen());flipped.a=[-control.a[(9-s//9)*9+s%9] for s in range(90)];flipped.side=-control.side
    controls=[]
    for b,name in [(control,'red_rook_capture'),(Board(flipped.fen()),'black_rook_capture')]:
        capture=next(m for m in b.legal() if abs(b.a[m[1]])==4)
        before=b.score*b.side;q=b.push(capture)
        controls.append(dict(name=name,move=uci(capture),child_fen=b.fen(),parent_side=-b.side,material_gain=(-b.side)*b.score-before))
        items[b.fen()]={}
    local=threading.local();engines=[];lock=threading.Lock();stopping=threading.Event()
    def one(fen):
        for attempt in range(3):
            if stopping.is_set():raise concurrent.futures.CancelledError()
            try:
                if not getattr(local,'engine',None):
                    local.engine=UCI(Path(identity['engine_path']),Path(identity['nnue_path']))
                    for command in ('setoption name Hash value 16','setoption name MultiPV value 1'):local.engine.send(command)
                    local.engine.send('isready');local.engine.wait('readyok')
                    with lock:engines.append(local.engine)
                e=local.engine;e.send('ucinewgame');e.send('isready');e.wait('readyok')
                e.send('position fen '+fen);e.send('go depth 8');last=None
                while True:
                    line=e.lines.get(timeout=180)
                    if line is None:raise RuntimeError('Teacher exited')
                    if line.startswith('bestmove '):best=line.split()[1];break
                    match=re.search(r'\bdepth (\d+).*?\bscore (cp|mate) (-?\d+)',line)
                    if match and 'lowerbound' not in line and 'upperbound' not in line:last=(int(match[1]),match[2],int(match[3]))
                if last is None:raise ValueError('Missing exact score')
                # Terminal positions legitimately return depth 0 mate; retain them
                # as mate exclusions, never fabricate a cp value or depth 8.
                if last[1]=='cp' and last[0]!=8:raise ValueError(('Wrong CP depth',fen,last))
                return dict(fen=fen,depth=last[0],kind=last[1],score_child_stm=last[2],
                    cp_parent_stm=-last[2] if last[1]=='cp' else None,bestmove=best,requested_depth=8)
            except Exception:
                if getattr(local,'engine',None):local.engine.close();local.engine=None
                if attempt==2:raise
    try:
        with sqlite3.connect(OUT/'teacher.sqlite') as db:
            db.execute('CREATE TABLE IF NOT EXISTS labels(fen TEXT PRIMARY KEY,payload TEXT NOT NULL)')
            known={r[0] for r in db.execute('SELECT fen FROM labels')};todo=[f for f in items if f not in known]
            log(f'Teacher {len(rows)} parents: {len(items)} unique children+controls, {len(todo)} uncached')
            pool=concurrent.futures.ThreadPoolExecutor(2);futures=[]
            try:
                futures=[pool.submit(one,fen) for fen in todo]
                for i,f in enumerate(concurrent.futures.as_completed(futures),1):
                    value=f.result()
                    with db:db.execute('INSERT INTO labels VALUES (?,?)',(value['fen'],json.dumps(value)))
                    if i%100==0:log(f'Cached {i}/{len(todo)} child labels')
            except BaseException:
                stopping.set()
                for f in futures:f.cancel()
                for e in engines:e.close()
                pool.shutdown(wait=True,cancel_futures=True);raise
            else:pool.shutdown(wait=True)
            for c in controls:
                label=json.loads(db.execute('SELECT payload FROM labels WHERE fen=?',(c['child_fen'],)).fetchone()[0])
                assert label['kind']=='cp' and label['cp_parent_stm']>0,(c,label)
                c['teacher']=label
            dump(OUT/'sign_controls.json',controls)
            labels={r[0]:json.loads(r[1]) for r in db.execute('SELECT fen,payload FROM labels')}
            assert all(c['fen'] in labels for r in rows if len(r['children'])>=2 for c in r['children'])
            dump(OUT/('pilot10.json' if limit else 'collection.json'),dict(parents=len(rows),required_unique_labels=len(items),
                 requested_children=sum(len(r['children']) for r in rows if len(r['children'])>=2),
                 unique_labels=len(labels),complete=True,sign_controls_passed=True,teacher_sha256=digest(meta)))
            log(f'Collection complete for {len(rows)} parents; positive rook-capture controls for both colours passed')
    finally:
        for e in engines:e.close()


def move_metrics(y,x):
    chosen=x==x.max();tau=kendalltau(x,y,variant='b').statistic
    return dict(top1=float(np.mean(y[chosen]==y.max())),tau=float(tau) if np.isfinite(tau) else None,
                regret=float(y.max()-np.mean(y[chosen])),tie_count=int(chosen.sum()))


def score(limit=None):
    native=Native();kept=[];excluded=[]
    with sqlite3.connect(OUT/'teacher.sqlite') as db:labels={r[0]:json.loads(r[1]) for r in db.execute('SELECT fen,payload FROM labels')}
    for row in parents()[:limit]:
        if len(row['children'])<2:excluded.append(dict(id=row['id'],reason='zero_or_single_legal_move'));continue
        missing=[c['move'] for c in row['children'] if c['fen'] not in labels]
        assert not missing,(row['id'],missing)
        bad=[dict(move=c['move'],label=labels[c['fen']]) for c in row['children'] if labels[c['fen']]['kind']!='cp']
        if bad:excluded.append(dict(id=row['id'],reason='at_least_one_mate_child',children=bad));continue
        b=Board(row['fen']);by_name={uci(m):m for m in b.legal()};children=[]
        for child in row['children']:
            q=b.push(by_name[child['move']]);assert b.fen()==child['fen']
            values={name:native.child(b,name)[0] for name in MODELS}
            b.pop(by_name[child['move']],q)
            children.append(dict(child,teacher=labels[child['fen']]['cp_parent_stm'],predictions=values))
        y=np.array([c['teacher'] for c in children]);metrics={}
        for level,column in [('static',0),('quiescence',1)]:
            metrics[level]={name:move_metrics(y,np.array([c['predictions'][name][column] for c in children])) for name in MODELS}
        kept.append(dict(id=row['id'],fen=row['fen'],group=row['group'],children=children,metrics=metrics))
    output='pilot10_scores.json' if limit else 'scores.json'
    dump(OUT/output,dict(parents=kept,excluded=excluded,requested=len(parents()[:limit]),
        metric_rules=dict(top1='Uniform expectation over evaluator argmax ties; any teacher argmax is correct',
           regret='Teacher max minus mean teacher cp over evaluator argmax; uniform tie expectation',
           tau='Kendall tau-b within each parent; undefined all-tied groups omitted only for tau',
           quiescence='Each child independent full [-200000,200000] window, ply=1, left=3; preserve parent make/undo history',
           averaging='Compute per parent, then unweighted parent mean; bootstrap whole source games',
           cp_filter='No abs(cp) cutoff; exclude whole parent if any child mate; never drop a bad move to inflate score')))
    log(f'{output}: {len(kept)} usable parents; exclusions {dict(collections.Counter(r["reason"] for r in excluded))}')


def aggregate():
    data=json.loads((OUT/'scores.json').read_text());rows=data['parents'];results=[];differences=[]
    for level in ('static','quiescence'):
        for name in MODELS:
            for metric in ('top1','tau','regret'):
                selected=[r for r in rows if r['metrics'][level][name][metric] is not None]
                vals=[r['metrics'][level][name][metric] for r in selected]
                results.append(dict(level=level,model=name,metric=metric,n=len(vals),groups=len({r['group'] for r in selected}),mean=float(np.mean(vals)) if vals else None))
        for name in list(MODELS)[1:]:
            for metric in ('top1','tau','regret'):
                grouped=collections.defaultdict(list)
                for r in rows:
                    a=r['metrics'][level]['N'][metric];b=r['metrics'][level][name][metric]
                    if a is not None and b is not None:grouped[r['group']].append(b-a)
                sums=[sum(v) for v in grouped.values()];counts=[len(v) for v in grouped.values()]
                differences.append(dict(level=level,model=name,reference='N',metric=metric,
                    delta=sum(sums)/sum(counts),n=sum(counts),groups=len(counts),
                    paired_group_bootstrap_95=bootstrap(sums,counts,SEED,10000)))
    dump(OUT/'metrics.json',dict(results=results,differences=differences,
        exclusions=collections.Counter(r['reason'] for r in data['excluded']),requested=data['requested'],
        kept=len(rows),child_moves=sum(len(r['children']) for r in rows),bootstrap_seed=SEED,
        lambda_policy='Exploratory on already-used fresh holdout. No claim of independent lambda selection; no new arena run.'))
    sensitivity=[]
    for level in ('static','quiescence'):
        for name in ('lambda0','lambda0.25','lambda0.5'):
            for metric in ('top1','tau','regret'):
                grouped=collections.defaultdict(list)
                for r in rows:
                    a=r['metrics'][level]['N+32'][metric];b=r['metrics'][level][name][metric]
                    if a is not None and b is not None:grouped[r['group']].append(b-a)
                sums=[sum(v) for v in grouped.values()];counts=[len(v) for v in grouped.values()]
                sensitivity.append(dict(level=level,model=name,reference='N+32',metric=metric,
                   delta=sum(sums)/sum(counts),n=sum(counts),groups=len(counts),
                   paired_group_bootstrap_95=bootstrap(sums,counts,SEED,10000)))
    dump(OUT/'lambda_sensitivity.json',dict(exploratory=True,differences=sensitivity,
               caution='Multiple post-hoc lambda comparisons, no multiplicity adjustment. New openings required for confirmation.'))
    log('Aggregated parent means and source-game paired bootstrap intervals')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['all','prepare','build','pilot','collect','score','aggregate','report'],default='all',nargs='?');a=p.parse_args()
    if a.stage in ('all','prepare'):prepare()
    if a.stage in ('all','build'):build();native_tests()
    if a.stage in ('all','pilot'):collect(10);score(10)
    if a.stage in ('all','collect'):
        assert (OUT/'pilot10.json').exists() and json.loads((OUT/'pilot10.json').read_text())['complete']
        collect()
    if a.stage in ('all','score'):score()
    if a.stage in ('all','aggregate'):aggregate()
    if a.stage in ('all','report'):
        subprocess.run([sys.executable,'-B','-u',str(ROOT/'research/eval32/diagnose_report.py')],check=True,cwd=ROOT)
