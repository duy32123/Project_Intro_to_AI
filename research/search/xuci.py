"""UCI front end for xtree. Same wire conventions as ladder_uci.py (Fairy ranks 1..10); adds `go nodes N`.
python research/search/xuci.py --flags 0                      # N search, handwritten eval
python research/search/xuci.py --flags 0 --student BLOB       # same search, eval32 student (XQLAB032) or XNET NNUE
"""
import argparse
import os
import sys
import threading
from pathlib import Path
if '--dll' in sys.argv: os.environ['XTREE_DLL'] = sys.argv[sys.argv.index('--dll') + 1]   # before xtree picks its DLL
from xtree import XSearch, Keep, FLAGS, set_rfp_margin
from board import Board, START, uci
from ladder_uci import convert, budget


def main():
    p = argparse.ArgumentParser(); p.add_argument('--flags', type=int, default=0); p.add_argument('--student', type=Path)
    p.add_argument('--dll', help='xtree DLL for this player (default: XTREE_DLL or the standard build)')
    p.add_argument('--rfp-margin', type=int, help='XF_RFP margin per depth (default 120, compiled in xtree.c)')
    a = p.parse_args()
    if a.rfp_margin is not None: set_rfp_margin(a.rfp_margin)
    blob = a.student.read_bytes() if a.student else None
    b = Board(); base = START; played = []; stop = threading.Event(); worker = None
    keep = Keep() if a.flags & FLAGS['keep_tt'] else None   # one table per game; cleared whenever the game changes
    def reset():
        if keep: keep.clear()
    def output(s): print(s, flush=True)
    def halt():
        if worker and worker.is_alive(): stop.set(); worker.join()
    def think(tokens):
        try:
            get = lambda k, d: int(tokens[tokens.index(k) + 1]) if k in tokens else d
            e = XSearch((3 if blob[:4] == b'XNET' else 2) if blob else 0, blob, a.flags, stop, keep)
            seconds = budget(tokens, b.side); soft = None
            clock = ('wtime' if b.side == 1 else 'btime')
            if a.flags & FLAGS['tm'] and seconds and clock in tokens:
                # XF_TM: no new iteration after 0.7 x the usual allowance; a running one may continue up to 2.5 x
                # (never more than 40% of the remaining clock).
                remaining = get(clock, 0) / 1000
                soft, seconds = 0.7 * seconds, max(seconds, min(2.5 * seconds, 0.4 * remaining - 0.03))
            r = e.run(b, get('depth', 64), seconds, get('nodes', 0), soft)
            output(f"info depth {r['depth']} score cp {r['score']} nodes {r['nodes']} time {int(1000 * r['seconds'])}")
            output('bestmove ' + convert(r['move'] or '0000', 1))
        except Exception as exc:
            output('info string search error ' + str(exc)); output('bestmove 0000')
    try:
        for line in sys.stdin:
            parts = line.strip().split()
            if not parts: continue
            cmd = parts[0]
            if cmd == 'uci':
                output(f'id name XiangqiLab xtree flags={a.flags}' + (' student' if blob else ''))
                output('id author XiangqiLab'); output('option name UCI_Variant type combo default xiangqi var xiangqi'); output('uciok')
            elif cmd == 'isready': output('readyok')
            elif cmd == 'quit': break
            elif cmd == 'stop': halt()
            elif cmd == 'ucinewgame': halt(); b = Board(); base = START; played = []; reset()
            elif cmd == 'position':
                halt(); sep = parts.index('moves') if 'moves' in parts else len(parts)
                fen = START if parts[1] == 'startpos' else ' '.join(parts[2:sep]); seq = parts[sep + 1:]
                if fen != base or seq[:len(played)] != played:
                    b = Board(fen); base = fen; played = []; reset()
                for name in seq[len(played):]:
                    b.push({uci(m): m for m in b.legal()}[convert(name, -1)]); played.append(name)
            elif cmd == 'go':
                halt(); stop.clear(); worker = threading.Thread(target=think, args=(parts,)); worker.start()
    finally:
        halt()


if __name__ == '__main__':
    main()
