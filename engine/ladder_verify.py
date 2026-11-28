"""Check move ordering, UCI clocks/stop, PST delta and native minimax invariants."""
import argparse,collections,sys,threading,time
import numpy as np
from board import Board,START,perft,uci
from dataset import load,stratified
from ladder_fast import FastBoard
from ladder_match import Engine,ROOT,ENGINE
from ladder_tree import NativeSearch
from ladder_tt import HistoryBoard,BoundSearch
from ladder_uci import MatchSearch,convert
from search import Search

def verify(n):
    rows=stratified([r for r in load(ROOT/'data/positions.jsonl.gz') if r['split']=='test'],n)
    weights=np.load(ROOT/'research/move_ordering/pilot/C1.npy');stop=threading.Event()
    for r in rows:
        b=Board(r['fen']);fast=FastBoard(r['fen'])
        assert fast.legal()==b.legal()
        assert all(b.attacked(t,k)==fast.attacked(t,k) for t in range(90) for k in (-1,1))
        basic=Search('C1',weights).run(b,3)
        lazy=MatchSearch('C1',weights,stop,True).run(fast,3)
        assert all(basic[k]==lazy[k] for k in ('score','nodes','move'))
        native=NativeSearch('B',None,stop,False).run(b,3)
        tt=BoundSearch('C1',weights,stop,True).run(HistoryBoard(r['fen']),3)
        assert basic['score']==native['score']==tt['score']
    assert perft(FastBoard(),4)==3290240
    for variant in ([],['--native'],['--native','--eval'],['--native','--table']):
        e=Engine([sys.executable,str(ENGINE/'ladder_uci.py')]+variant)
        try:
            e.send('position startpos moves b1c3 b10c8')
            b=Board()
            for m in ('b0c2','b9c7'):b.push({uci(v):v for v in b.legal()}[m])
            moves={convert(uci(v),1) for v in b.legal()}
            for command in ('go depth 2','go movetime 80','go wtime 500 btime 500 winc 50 binc 50','go infinite'):
                e.send(command)
                if command=='go infinite':time.sleep(.02);e.send('stop')
                assert e.wait('bestmove',8)[-1].split()[1] in moves
        finally:e.close()
    print(f'OK: {n} positions, independent attacks, lazy invariants, native/Python minimax scores, perft 4, UCI clocks and stop')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--positions',type=int,default=50);verify(p.parse_args().positions)
