"""Exact accumulator oracle, baseline invariants and native speed diagnostics."""
import argparse
import ctypes as ct
import json
import random
import statistics
import threading
import time
import numpy as np
from common import *
from board import PST,uci,START
from ladder_tree import NativeSearch
import ladder_tree32 as native


def verify(path):
    native.configure('N+32',path);lib=native.tree_lib();net=load_network(path)
    I=ct.c_int;ptr=ct.POINTER
    lib.eval32_trace.argtypes=[ptr(ct.c_int8),I,I,ptr(I),ptr(native.Network),ptr(I),I,ptr(I)]
    lib.eval32_trace.restype=I
    pst=(I*1350)(*[PST.get((p,s),0) for p in range(-7,8) for s in range(90)])
    rng=random.Random(8855);states=0;captures=0
    rows=[r for r in old_samples() if r['split']=='val']
    for trial in range(100):
        start=START if trial%3==0 else rows[trial*17%len(rows)]['fen']
        b=Board(start);initial=Board(start);moves=[];reference=[]
        def record():
            reference.append(np.r_[accumulators(b,net).ravel(),b.score,b.side*evaluate(b,'N+32',net)])
        record();undos=[]
        for _ in range(80):
            legal=b.legal()
            if not legal or b.draw():break
            eating=[m for m in legal if b.a[m[1]]]
            m=rng.choice(eating if eating and rng.random()<.6 else legal)
            captures+=bool(b.a[m[1]]);moves.append(m[0]*90+m[1]);q=b.push(m);undos.append((m,q));record()
        for m,q in reversed(undos):b.pop(m,q);record()
        array=(I*len(moves))(*moves);out=(I*(66*len(reference)))()
        errors=lib.eval32_trace((ct.c_int8*90)(*initial.a),initial.side,initial.score,pst,
                              ct.byref(native.network),array,len(moves),out)
        assert errors==0,('native rebuild mismatch',trial,errors)
        actual=np.ctypeslib.as_array(out).reshape(-1,66)
        expected=np.array(reference)
        if not np.array_equal(actual,expected):
            dump(OUT/'failure_trace.json',dict(fen=start,moves=moves,actual=actual.tolist(),expected=expected.tolist()))
            raise AssertionError('C/Python accumulator or score mismatch')
        assert np.array_equal(actual[0],actual[-1]);states+=len(reference)
    stop=threading.Event();baseline_matches=0;scaled_differences=[]
    for row in rows[::max(1,len(rows)//40)][:40]:
        b=Board(row['fen'])
        old=NativeSearch('B',None,stop,False).run(b,3)
        native.configure('N');new=native.NativeSearch32('B',None,stop,False).run(b,3)
        assert all(old[k]==new[k] for k in ('move','score','depth','nodes')),(row,old,new)
        baseline_matches+=1
        native.configure('N-scale');scaled=native.NativeSearch32('B',None,stop,False).run(b,3)
        expected=old['score'] if abs(old['score'])>90000 else scale_score(old['score'])
        assert scaled['score']==expected,(row,old,scaled,expected)
        if old['move']!=scaled['move']:
            scaled_differences.append(dict(fen=row['fen'],baseline=old,scaled=scaled,
                         cause='root value matches exact monotone transform; integer scaling introduces extra equal-valued best moves'))
    native.configure('N+32',path)
    # Exercise the same incremental operations through normal AND quiescence search.
    quiescence=[]
    for row in rows[::200][:8]:
        s=native.NativeSearch32('B',None,stop,False);s.play_mode=True
        b=Board(row['fen']);before=(b.fen(),b.score,b.key,b.count.copy())
        quiescence.append(s.run(b,3))
        assert before==(b.fen(),b.score,b.key,b.count)
    result=dict(platform=__import__('platform').platform(),accumulator_states=states,captures=captures,
                exact_reference_match=True,baseline_fixed_depth_exact_matches=baseline_matches,
                N_scale_root_scores_match_monotone_transform=True,rounding_move_differences=scaled_differences,
                quiescence_searches=len(quiescence),network_sha256=digest(path))
    checked=__import__('os').environ.get('XQLAB_EVAL32_VERIFY')=='1'
    result['rebuild_assertion_at_every_static_eval_including_quiescence']=checked
    dump(OUT/('native_verification_checked.json' if checked else 'native_verification.json'),result);print(json.dumps(result),flush=True)


def benchmark(path):
    native.configure('N+32',path);lib=native.tree_lib();I=ct.c_int;ptr=ct.POINTER
    lib.eval32_micro.argtypes=[ptr(ct.c_int8),I,I,ptr(I),I,ptr(native.Network),I,I,I]
    lib.eval32_micro.restype=ct.c_int64
    pst=(I*1350)(*[PST.get((p,s),0) for p in range(-7,8) for s in range(90)])
    rows=[r for r in old_samples() if r['split']=='val'][::100][:20]
    stop=threading.Event();measurements=[];rng=random.Random(20261126)
    modes=['N','N-scale','N+32']
    for repeat in range(3):
        for row in rows:
            b=Board(row['fen']);legal=b.legal()
            if not legal:continue
            m=next((m for m in legal if b.a[m[1]]),legal[0]);packed=m[0]*90+m[1]
            cells=(ct.c_int8*90)(*b.a)
            order=modes[:];rng.shuffle(order)
            for mode in order:
                native.configure(mode,path)
                for kind in (0,1):
                    iterations=100000
                    before=time.perf_counter_ns()
                    checksum=lib.eval32_micro(cells,b.side,b.score,pst,modes.index(mode),
                              ct.byref(native.network) if native.network else None,packed,iterations,kind)
                    elapsed=time.perf_counter_ns()-before
                    measurements.append(dict(kind='leaf_eval' if kind==0 else 'push_pop',mode=mode,repeat=repeat,
                            fen=row['fen'],ns_per_call=elapsed/iterations,iterations=iterations,checksum=checksum))
                engine=NativeSearch('B',None,stop,False) if mode=='N' else native.NativeSearch32('B',None,stop,False)
                engine.play_mode=True
                result=engine.run(b,4)
                measurements.append(dict(kind='fixed_depth_search',mode=mode,repeat=repeat,fen=row['fen'],**result,
                                         nps=result['nodes']/max(result['seconds'],1e-9)))
                engine=NativeSearch('B',None,stop,False) if mode=='N' else native.NativeSearch32('B',None,stop,False)
                engine.play_mode=True
                result=engine.run(b,64,.1)
                measurements.append(dict(kind='timed_search',mode=mode,repeat=repeat,fen=row['fen'],**result,
                                         nps=result['nodes']/max(result['seconds'],1e-9)))
        dump(OUT/'native_measurements.json',measurements)
        print('benchmark repeat',repeat+1,'/3',flush=True)
    summary=[]
    for kind in ('leaf_eval','push_pop','fixed_depth_search','timed_search'):
        for mode in modes:
            take=[r for r in measurements if r['kind']==kind and r['mode']==mode]
            if kind in ('leaf_eval','push_pop'):
                totals=[statistics.median(r['ns_per_call'] for r in take if r['repeat']==rep) for rep in range(3)]
                record=dict(kind=kind,mode=mode,median_ns=statistics.median(totals),repeats=totals)
            else:
                totals=[sum(r['seconds'] for r in take if r['repeat']==rep) for rep in range(3)]
                record=dict(kind=kind,mode=mode,median_seconds=statistics.median(totals),
                            median_nodes=statistics.median(sum(r['nodes'] for r in take if r['repeat']==rep) for rep in range(3)),
                            median_nps=statistics.median(sum(r['nodes'] for r in take if r['repeat']==rep)/max(totals[rep],1e-9) for rep in range(3)),
                            median_depth=statistics.median(statistics.mean(r['depth'] for r in take if r['repeat']==rep) for rep in range(3)),repeats=totals)
            summary.append(record)
    dump(OUT/'native_benchmark.json',dict(platform=__import__('platform').platform(),positions=len(rows),repeats=3,
                  network_sha256=digest(path),measurements=summary,note='sequential same CPU; whole-search nodes may differ with evaluator; no fixed-tree claim'))
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--student',type=Path,default=native.DEFAULT_STUDENT)
    p.add_argument('--bench',action='store_true');a=p.parse_args()
    benchmark(a.student) if a.bench else verify(a.student)
