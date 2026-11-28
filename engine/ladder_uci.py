"""UCI XiangqiLab engine. Fairy-style wire ranks 1..10 by default."""
import argparse
import re
import sys
import threading
import time
from pathlib import Path
import numpy as np
from board import Board, START, uci
from search import Search
from model import candidates, scores
from ladder_eval import activate

class MatchSearch(Search):
    def __init__(self,variant,weights,stop_event,lazy):
        super().__init__(variant,weights)
        self.stop_event=stop_event
        self.lazy=lazy

    def visit(self,*args):
        if self.stop_event.is_set(): raise TimeoutError
        return super().visit(*args)

    def order(self,b,moves,d,ply):
        if not self.lazy or not ply or d<2 or self.weights is None:
            return super().order(b,moves,d,ply)
        tt=self.tt.get(b.key)
        killers=self.killers[ply]
        head=[]; tail=[]
        for m in moves:
            if m==tt or b.a[m[1]] or m in killers: head.append(m)
            else: tail.append(m)
        prefix,_=super().order(b,head,d,ply)
        def ordered():
            yield from prefix
            if len(tail)>1:
                values=scores(self.weights,candidates(b,tail))
                self.calls+=1
                yield from sorted(tail,key=dict(zip(tail,values)).get,reverse=True)
            else: yield from tail
        return ordered(),None

def convert(move,shift):
    if move in ('0000','(none)'): return move
    if not re.fullmatch(r'[a-i]\d{1,2}[a-i]\d{1,2}',move): raise ValueError(move)
    return re.sub(r'\d+',lambda x:str(int(x[0])+shift),move)

def budget(tokens,side):
    def get(k,default):
        return int(tokens[tokens.index(k)+1]) if k in tokens else default
    if 'movetime' in tokens: return max(.001,get('movetime',100)*.001-.005)
    clock='w' if side==1 else 'b'
    if clock+'time' in tokens:
        remaining=get(clock+'time',1000)
        allowance=remaining/max(1,get('movestogo',22))+.75*get(clock+'inc',0)
        return max(.001,min(allowance,.35*remaining,remaining-25)/1000)
    return None

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--variant',choices=['A','B','C1','C2'],default='B')
    p.add_argument('--weights',type=Path,default=Path('runs/main'))
    p.add_argument('--eval',action='store_true');p.add_argument('--lazy',action='store_true')
    p.add_argument('--ranks',type=int,choices=[0,1],default=1)
    p.add_argument('--fast',action='store_true')
    p.add_argument('--table',action='store_true')
    p.add_argument('--native',action='store_true')
    p.add_argument('--static-eval',choices=['N','N-scale','N+32'],default='N')
    p.add_argument('--student',type=Path,default=Path(__file__).resolve().parents[1]/'research/eval32/selected/student32.bin')
    p.add_argument('--tt',action='store_true')
    a=p.parse_args()
    if a.static_eval!='N' and (not a.native or a.eval or a.table):
        p.error('N-scale/N+32 require --native with original ordering and PST')
    board_cls=Board
    search_cls=MatchSearch
    if a.fast:
        from ladder_fast import FastBoard
        board_cls=FastBoard
    if a.tt:
        from ladder_tt import BoundSearch,HistoryBoard
        board_cls=HistoryBoard
        search_cls=BoundSearch
    if a.native:
        from ladder_tree import NativeSearch
        search_cls=NativeSearch
        if a.static_eval!='N':
            from ladder_tree32 import NativeSearch32,configure
            configure(a.static_eval,a.student)
            search_cls=NativeSearch32
        if a.table:
            import ctypes, ladder_tree
            w=np.ascontiguousarray(np.load(Path(__file__).with_name('ladder_table.npy')),dtype=np.float64)
            if w.shape!=(7*8100,): raise ValueError('Invalid quiet table shape')
            ladder_tree.ordering_table=w.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    if a.eval: activate()
    weights=np.load(a.weights/(a.variant+'.npy')) if a.variant.startswith('C') else None
    b=board_cls();base=START;played=[]
    stop=threading.Event(); worker=None
    def halt():
        if worker and worker.is_alive(): stop.set();worker.join()
    def output(s): print(s,flush=True)
    def think(tokens):
        try:
            engine=search_cls(a.variant,weights,stop,a.lazy)
            engine.play_mode=True
            depth=int(tokens[tokens.index('depth')+1]) if 'depth' in tokens else 64
            r=engine.run(b,depth,budget(tokens,b.side))
            output(f"info depth {r['depth']} score cp {r['score']} nodes {r['nodes']} time {int(1000*r['seconds'])}")
            output('bestmove '+convert(r['move'] or '0000',a.ranks))
        except Exception as exc:
            output('info string search error '+str(exc));output('bestmove 0000')
    try:
        for line in sys.stdin:
            parts=line.strip().split()
            if not parts: continue
            cmd=parts[0]
            if cmd=='uci':
                output('id name XiangqiLab '+(a.static_eval if a.native else a.variant)+(' PST' if a.eval else ''))
                output('id author XiangqiLab');output('option name UCI_Variant type combo default xiangqi var xiangqi');output('uciok')
            elif cmd=='isready': output('readyok')
            elif cmd=='quit': break
            elif cmd=='stop': halt()
            elif cmd=='ucinewgame':
                halt();b=board_cls();base=START;played=[]
            elif cmd=='position':
                halt()
                sep=parts.index('moves') if 'moves' in parts else len(parts)
                fen=START if parts[1]=='startpos' else ' '.join(parts[2:sep])
                sequence=parts[sep+1:]
                if fen!=base or sequence[:len(played)]!=played:
                    b=board_cls(fen);base=fen;played=[]
                for name in sequence[len(played):]:
                    m={uci(m):m for m in b.legal()}[convert(name,-a.ranks)]
                    b.push(m);played.append(name)
            elif cmd=='go':
                halt();stop.clear();worker=threading.Thread(target=think,args=(parts,));worker.start()
    finally: halt()

if __name__=='__main__': main()
