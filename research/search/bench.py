"""Fixed bench: 50 positions, fixed depth, play mode. Prints total nodes + a signature of (move, score, depth, nodes).
python -B research/search/bench.py verify          # xtree flags=0 == tree.dll (N) and == tree32.dll (N+32 student)
python -B research/search/bench.py run --flags 0 [--depth 5] [--student PATH]
python -B research/search/bench.py seq --flags 1 [--depth 6]   # replay 20 stored games; per-side engine keeps state across moves
A pure speed change must keep the signature; a search change must report its new signature and node total.
"""
import argparse
import gzip
import hashlib
import json
import sys
import threading
import time
from pathlib import Path
from xtree import ROOT, HERE, XSearch, Keep, digest
from board import Board
from dataset import stratified

V3 = ROOT / 'research/distill/results/selected/quiet.bin'


def positions():
    with gzip.open(ROOT / 'data/positions.jsonl.gz', 'rt', encoding='utf8') as f:
        rows = [r for r in map(json.loads, f) if r['split'] == 'val']
    picked = stratified(rows, 50)
    assert len(picked) == 50
    return [r['fen'] for r in picked]


def run(engine, depth, nodes=0):
    out = []
    for fen in positions():
        if getattr(engine, 'keep', None): engine.keep.clear()   # bench positions are independent games
        b = Board(fen); r = engine.run(b, depth, None, nodes) if isinstance(engine, XSearch) else engine.run(b, depth)
        out.append(dict(fen=fen, move=r['move'], score=r['score'], depth=r['depth'], nodes=r['nodes'], seconds=r['seconds']))
    sig = hashlib.sha256(json.dumps([(r['move'], r['score'], r['depth'], r['nodes']) for r in out]).encode()).hexdigest()
    return dict(signature=sig, total_nodes=sum(r['nodes'] for r in out), seconds=sum(r['seconds'] for r in out), rows=out)


def same(a, b, label):
    for x, y in zip(a['rows'], b['rows']):
        assert (x['move'], x['score'], x['depth'], x['nodes']) == (y['move'], y['score'], y['depth'], y['nodes']), (label, x, y)
    print(f'{label}: identical on 50 positions, {a["total_nodes"]} nodes', flush=True)


def verify(depth):
    from ladder_tree import NativeSearch
    import ladder_tree32 as t32
    stop = threading.Event()
    base = NativeSearch('B', None, stop, False); base.play_mode = True
    a = run(base, depth); b = run(XSearch(0), depth); same(a, b, 'N tree.dll vs xtree evaluator0')
    t32.configure('N+32', V3); s = t32.NativeSearch32('B', None, stop, False); s.play_mode = True
    c = run(s, depth); d = run(XSearch(2, V3.read_bytes()), depth); same(c, d, 'tree32.dll N+32(V3) vs xtree evaluator2')
    limit = a['total_nodes'] // 100
    e1 = run(XSearch(0), 64, limit); e2 = run(XSearch(0), 64, limit); same(e1, e2, f'node limit {limit} repeatable')
    assert all(r['nodes'] <= limit + 1 for r in e1['rows'])
    result = dict(passed=True, depth=depth, xtree_sha256=digest(ROOT / 'engine/native/windows-x64-xtree.dll'),
                  N=dict(signature=a['signature'], total_nodes=a['total_nodes'], seconds=a['seconds']),
                  N_plus_V3=dict(signature=c['signature'], total_nodes=c['total_nodes'], seconds=c['seconds']),
                  node_limit=dict(limit=limit, signature=e1['signature']))
    (HERE / 'results').mkdir(exist_ok=True); (HERE / 'results/bench_verify.json').write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != 'passed'}, indent=1))


def sequences(count=20, plies=80):
    """Opening-set-A games already played (runs/distill-depth5, N vs V3); only the move sequences are used."""
    out = []
    for path in sorted((ROOT / 'runs/distill-depth5').glob('game-*.json')):
        r = json.loads(path.read_text())
        if {r['red'], r['black']} == {'V3', 'N'} and len(r['moves']) >= 40: out.append((r['fen'], r['moves'][:plies]))
        if len(out) == count: break
    return out


def seq(flags, depth, student=None):
    """Same positions searched by a stateless engine (flags & ~1) and by the candidate; one engine per side per game."""
    from board import uci
    blob = student.read_bytes() if student else None
    rows = []
    for fen, moves in sequences():
        b = Board(fen); engines = {}
        for side in (1, -1):
            engines[side] = (XSearch(2 if blob else 0, blob, flags & ~1), XSearch(2 if blob else 0, blob, flags, None, Keep()))
        for move in moves:
            base, cand = engines[b.side]
            x = base.run(b, depth); y = cand.run(b, depth)
            rows.append(dict(base_nodes=x['nodes'], cand_nodes=y['nodes'], same_move=x['move'] == y['move'],
                             same_score=x['score'] == y['score']))
            b.push({uci(m): m for m in b.legal()}[move])
    import numpy as np
    bn = np.array([r['base_nodes'] for r in rows], float); cn = np.array([r['cand_nodes'] for r in rows], float)
    ratio = cn / bn; rng = np.random.default_rng(3160)
    boot = [cn[i].sum() / bn[i].sum() for i in (rng.integers(0, len(rows), len(rows)) for _ in range(5000))]
    res = dict(flags=flags, depth=depth, searches=len(rows), base_nodes=int(bn.sum()), cand_nodes=int(cn.sum()),
               total_ratio=float(cn.sum() / bn.sum()), total_ratio_95=[float(q) for q in np.quantile(boot, [.025, .975])],
               median_ratio=float(np.median(ratio)), same_move=float(np.mean([r['same_move'] for r in rows])),
               same_score=float(np.mean([r['same_score'] for r in rows])))
    (HERE / 'results').mkdir(exist_ok=True)
    (HERE / f'results/seq_flags{flags}_d{depth}{"_student" if blob else ""}.json').write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))


def main():
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['verify', 'run', 'seq'])
    p.add_argument('--depth', type=int, default=5); p.add_argument('--flags', type=int, default=0); p.add_argument('--student', type=Path)
    a = p.parse_args()
    if a.stage == 'verify': return verify(a.depth)
    if a.stage == 'seq': return seq(a.flags, a.depth, a.student)
    blob = a.student.read_bytes() if a.student else None
    e = XSearch(3 if blob[:4] == b'XNET' else 2, blob, a.flags) if blob else XSearch(0, None, a.flags)
    r = run(e, a.depth)
    print(f'flags={a.flags} depth={a.depth} signature={r["signature"][:16]} nodes={r["total_nodes"]} seconds={r["seconds"]:.2f}')


if __name__ == '__main__':
    main()
