"""Paired arena for candidate eval32 blobs vs N. Reuses ladder_match.Engine/game/report unchanged.
Fixed depth (algorithm check):  python -B research/distill/arena.py --depth 5 --openings A --out runs/distill-depth5 --bots V2=... V4=...
Clock (main result):            python -B research/distill/arena.py --base 10 --inc 0.1 --jobs 4 --openings B --out runs/distill-clock ...
Each --bots NAME=PATH plays NAME vs N on every opening, both colours.
"""
import argparse
import json
import math
import os
import platform
import queue
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from dcommon import ROOT, OUT, Board, uci, digest, dump, log
sys.path.insert(0, str(ROOT / 'engine'))
from ladder_match import Engine, game, report  # noqa: E402
from ladder_uci import convert  # noqa: E402


def game_depth(commands, fen, red, black, depth, limit):
    """Same rules as ladder_match.game, but every move is `go depth D` (no clock)."""
    engines = {}; b = Board(fen); moves = []; traces = []
    try:
        for side, name in ((1, red), (-1, black)):
            cmd, skill = commands[name]; e = Engine(cmd, skill); engines[side] = e
            e.send('ucinewgame'); e.ready()
        while True:
            legal = {uci(m): m for m in b.legal()}
            if not legal: reason = 'no_legal_moves'; winner = -b.side; break
            if b.draw() or len(moves) >= limit:
                reason = 'repetition' if b.count[b.key] >= 3 else 'move_limit'; winner = 0; break
            side = b.side; e = engines[side]
            pos = 'position fen ' + fen + ((' moves ' + ' '.join(convert(m, 1) for m in moves)) if moves else '')
            e.send(pos); e.ready(); start = time.perf_counter()
            e.send(f'go depth {depth}')
            lines = e.wait('bestmove', 600); reply = lines[-1].split()[1]
            info = {}
            for line in lines:
                for key in ('depth', 'nodes', 'time'):
                    m = re.search(r'\b' + key + r' (\d+)', line)
                    if m: info[key] = int(m[1])
            traces.append(dict(side=side, elapsed=time.perf_counter() - start, **info))
            move = convert(reply, -1)
            if move not in legal: raise RuntimeError(f'Illegal move {reply}: {b.fen()}')
            b.push(legal[move]); moves.append(move)
    finally:
        for e in engines.values(): e.close()
    return dict(red=red, black=black, result={1: '1-0', 0: '1/2-1/2', -1: '0-1'}[winner], reason=reason, fen=fen,
                moves=moves, traces=traces)


def summarize(out, names, openings):
    rows = [json.loads(p.read_text()) for p in sorted(out.glob('game-*.json'))]
    result = {}
    for name in names:
        pairs = {}
        stats = {name: dict(nodes=0, elapsed=0., depth=[]), 'N': dict(nodes=0, elapsed=0., depth=[])}
        for r in rows:
            if {r['red'], r['black']} != {name, 'N'}: continue
            v = {'1-0': 1., '0-1': 0., '1/2-1/2': .5}[r['result']]
            pairs.setdefault(r['fen'], []).append(v if r['red'] == name else 1 - v)
            for t in r['traces']:
                who = r['red'] if t['side'] == 1 else r['black']
                if 'nodes' in t:
                    stats[who]['nodes'] += t['nodes']; stats[who]['elapsed'] += t['elapsed']; stats[who]['depth'].append(t.get('depth', 0))
        full = [sum(v) / 2 for v in pairs.values() if len(v) == 2]
        if not full: continue
        x = np.array(full); rng = np.random.default_rng(3160)
        boot = x[rng.integers(0, len(x), (50000, len(x)))].mean(1); lo, hi = np.quantile(boot, [.025, .975])
        elo = lambda p: 400 * math.log10(p / (1 - p)) if 0 < p < 1 else (float('-inf') if p <= 0 else float('inf'))
        flat = [v for vs in pairs.values() if len(vs) == 2 for v in vs]
        result[name] = dict(pairs=len(full), W=flat.count(1.), D=flat.count(.5), L=flat.count(0.), score=float(x.mean()),
                            score_bootstrap_95=[float(lo), float(hi)], delta_elo=elo(x.mean()),
                            delta_elo_bootstrap_95=[elo(lo), elo(hi)],
                            verdict='not distinguishable from 50%' if lo <= .5 <= hi else ('better than N' if lo > .5 else 'worse than N'),
                            search={k: dict(mean_depth=float(np.mean(s['depth'])) if s['depth'] else None,
                                            nps=s['nodes'] / s['elapsed'] if s['elapsed'] else None) for k, s in stats.items()})
    dump(out / 'summary.json', dict(results=result, bootstrap='50000 resamples of whole two-colour opening pairs, seed 3160'))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--bots', nargs='+', required=True, help='NAME=PATH_TO_XQLAB032_BLOB')
    p.add_argument('--openings', choices=['A', 'B'], required=True); p.add_argument('--pairs', type=int, default=100)
    p.add_argument('--depth', type=int); p.add_argument('--base', type=float, default=10); p.add_argument('--inc', type=float, default=.1)
    p.add_argument('--jobs', type=int, default=4); p.add_argument('--limit', type=int, default=160)
    p.add_argument('--out', type=Path, required=True); p.add_argument('--seed', type=int, default=3160)
    a = p.parse_args()
    manifest_path = OUT / f'openings_{a.openings}.json'
    openings = [r['fen'] for r in json.loads(manifest_path.read_text())['openings']][:a.pairs]
    uci_base = [sys.executable, str(ROOT / 'engine/ladder_uci.py'), '--variant', 'B', '--weights', str((ROOT / 'runs/main').resolve()), '--native']
    commands = {'N': (uci_base, None)}; blobs = {}
    for item in a.bots:
        name, path = item.split('=', 1); path = Path(path).resolve(strict=True)
        if name == 'N' or name in commands: p.error('Duplicate bot ' + name)
        raw = path.read_bytes()
        if (len(raw), raw[:8]) not in ((40428, b'XQLAB032'), (80844, b'XQLAB064')): p.error('Invalid blob ' + str(path))
        commands[name] = (uci_base + ['--static-eval', 'N+32', '--student', str(path)], None)
        blobs[name] = dict(path=str(path), sha256=digest(path))
    names = list(blobs)
    out = a.out if a.out.is_absolute() else ROOT / a.out
    cfg = dict(mode=f'depth {a.depth}' if a.depth else f'clock {a.base}+{a.inc}', openings=a.openings,
               openings_sha256=digest(manifest_path), pairs=len(openings), limit=a.limit, jobs=a.jobs, seed=a.seed, blobs=blobs,
               sources={s: digest(ROOT / s) for s in ('engine/ladder_match.py', 'engine/ladder_uci.py', 'engine/ladder_tree.py', 'engine/ladder_tree32.py',
                        'engine/native/tree.c', 'engine/native/tree_eval32.c', 'engine/native/eval32.h', 'engine/board.py')},
               binaries={n: digest(ROOT / 'engine/native' / n) for n in ('windows-x64-tree.dll', 'windows-x64-tree32.dll')}
               if os.name == 'nt' else {}, platform=platform.platform())
    out.mkdir(parents=True, exist_ok=True); config = out / 'config.json'; spec = json.dumps(cfg, indent=2, sort_keys=True)
    if config.exists() and config.read_text() != spec: p.error('Configuration changed. Choose a fresh --out.')
    config.write_text(spec)
    tasks = [(fen, name) for fen in openings for name in names]; random.Random(a.seed).shuffle(tasks)
    rows = []; lock = threading.Lock(); total = 2 * len(tasks)
    def pair(item):
        i, (fen, name) = item
        for side, (red, black) in enumerate(((name, 'N'), ('N', name))):
            path = out / f'game-{2 * i + side + 1:04d}.json'
            if path.exists(): r = json.loads(path.read_text())
            else:
                r = game_depth(commands, fen, red, black, a.depth, a.limit) if a.depth else game(commands, fen, red, black, a.base, a.inc, a.limit)
                tmp = path.with_suffix('.tmp'); tmp.write_text(json.dumps(r)); tmp.replace(path)
            with lock:
                rows.append(r); report(out, rows, [(n, 'N') for n in names])
                print(f"{len(rows)}/{total} {red} vs {black}: {r['result']} ({r['reason']}, {len(r['moves'])} plies)", flush=True)
    with ThreadPoolExecutor(a.jobs) as pool:
        for _ in pool.map(pair, enumerate(tasks)): pass
    res = summarize(out, names, openings)
    for n, r in res.items():
        log(f"{out.name} {n} vs N: {r['W']}/{r['D']}/{r['L']} score {r['score']:.3f} CI {r['score_bootstrap_95']} -> {r['verdict']}")


if __name__ == '__main__':
    main()
