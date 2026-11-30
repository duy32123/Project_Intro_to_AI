"""Paired match between two xtree configurations (research/search/xuci.py), both colours on every opening.
Same nodes (CPU-independent, can run beside training):
    python -B research/search/xmatch.py --cand N1a=1 --base N=0 --nodes 50000 --openings A --out runs/search-n1a-nodes50k
Clock (only on an idle machine; --jobs = number of performance cores, 6 on an i7-13620H):
    python -B research/search/xmatch.py --cand N1a=1 --base N=0 --clock 10 0.1 --openings B --jobs 4 --out runs/search-n1a-clock
A side is NAME=FLAGS, NAME=FLAGS:STUDENT_BLOB or NAME=fairy:SKILL (Fairy-Stockfish, skill -20..20). Score is the candidate's, bootstrapped over whole opening pairs.
SPRT (stops when the log-likelihood ratio crosses a bound; pentanomial normal approximation over opening pairs):
    python -B research/search/xmatch.py ... --clock 10 0.1 --openings AB --jobs 6 --sprt 0 10 --out runs/...
"""
import argparse
import hashlib
import json
import math
import os
import platform
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'engine'))
from board import Board, uci  # noqa: E402
from ladder_match import Engine, game  # noqa: E402
from ladder_uci import convert  # noqa: E402

OPENINGS = ROOT / 'research/distill/results'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def game_go(commands, fen, red, black, go, limit):
    """ladder_match.game rules, but every move is a fixed `go ...` command (nodes or depth; no clock)."""
    engines = {}; b = Board(fen); moves = []; traces = []
    try:
        for side, name in ((1, red), (-1, black)):
            e = Engine(*commands[name]); engines[side] = e
            e.send('ucinewgame'); e.ready()
        while True:
            legal = {uci(m): m for m in b.legal()}
            if not legal: reason = 'no_legal_moves'; winner = -b.side; break
            if b.draw() or len(moves) >= limit:
                reason = 'repetition' if b.count[b.key] >= 3 else 'move_limit'; winner = 0; break
            side = b.side; e = engines[side]
            e.send('position fen ' + fen + ((' moves ' + ' '.join(convert(m, 1) for m in moves)) if moves else '')); e.ready()
            start = time.perf_counter(); e.send(go)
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


def elo_score(e):
    return 1 / (1 + 10 ** (-e / 400))


def sprt_llr(pair_scores, elo0, elo1):
    """GSPRT normal approximation on pair scores (0, .25, .5, .75, 1): N (s1 - s0)(2 mean - s0 - s1) / (2 var)."""
    x = np.asarray(pair_scores, float)
    if len(x) < 2: return 0.0
    var = x.var()
    if var <= 0: var = 1e-3
    s0, s1 = elo_score(elo0), elo_score(elo1)
    return float(len(x) * (s1 - s0) * (2 * x.mean() - s0 - s1) / (2 * var))


def summarize(out, cand, base):
    rows = [json.loads(p.read_text()) for p in sorted(out.glob('game-*.json'))]
    pairs = {}; stats = {cand: dict(nodes=0, elapsed=0., depth=[]), base: dict(nodes=0, elapsed=0., depth=[])}
    for r in rows:
        v = {'1-0': 1., '0-1': 0., '1/2-1/2': .5}[r['result']]
        pairs.setdefault(r['fen'], []).append(v if r['red'] == cand else 1 - v)
        for t in r['traces']:
            who = r['red'] if t['side'] == 1 else r['black']
            if 'nodes' in t:
                s = stats[who]; s['nodes'] += t['nodes']; s['elapsed'] += t['elapsed']; s['depth'].append(t.get('depth', 0))
    full = [sum(v) / 2 for v in pairs.values() if len(v) == 2]
    if not full: return None
    x = np.array(full); rng = np.random.default_rng(3160)
    boot = x[rng.integers(0, len(x), (50000, len(x)))].mean(1); lo, hi = np.quantile(boot, [.025, .975])
    elo = lambda p: 400 * math.log10(p / (1 - p)) if 0 < p < 1 else (float('-inf') if p <= 0 else float('inf'))
    flat = [v for vs in pairs.values() if len(vs) == 2 for v in vs]
    res = dict(candidate=cand, baseline=base, pairs=len(full), W=flat.count(1.), D=flat.count(.5), L=flat.count(0.),
               score=float(x.mean()), score_bootstrap_95=[float(lo), float(hi)], delta_elo=elo(x.mean()),
               delta_elo_bootstrap_95=[elo(lo), elo(hi)],
               verdict='not distinguishable from 50%' if lo <= .5 <= hi else ('candidate better' if lo > .5 else 'candidate worse'),
               search={k: dict(mean_depth=float(np.mean(s['depth'])) if s['depth'] else None,
                               mean_nodes=s['nodes'] / len(s['depth']) if s['depth'] else None,
                               nps=s['nodes'] / s['elapsed'] if s['elapsed'] else None) for k, s in stats.items()},
               bootstrap='50000 resamples of whole two-colour opening pairs, seed 3160')
    (out / 'summary.json').write_text(json.dumps(res, indent=2))
    return res


def side(spec):
    """NAME=FLAGS[@RFP_MARGIN][:BLOB] (xuci) or NAME=fairy:SKILL (Fairy-Stockfish 14 largeboard, 1 thread, 16 MB hash, classical eval).
    Returns name, (command, skill or None), info."""
    name, rest = spec.split('=', 1)
    if rest.startswith('fairy:'):
        from ladder_match import fairy_binary
        skill = int(rest.split(':', 1)[1]); assert -20 <= skill <= 20, skill
        exe = fairy_binary(None)
        return name, ([str(exe)], skill), dict(engine='Fairy-Stockfish 14 largeboard', skill=skill, sha256=digest(exe))
    if rest.startswith('pikafish:'):   # NAME=pikafish:depth:D or NAME=pikafish:nodes:N (research/search/pikafish_proxy.py)
        _, kind, n = rest.split(':'); assert kind in ('depth', 'nodes'), kind
        from pikafish_proxy import EXE
        return name, ([sys.executable, '-B', str(HERE / 'pikafish_proxy.py'), f'--{kind}', str(int(n))], None), \
            dict(engine='Pikafish 2026-09-06', limit=f'{kind} {int(n)}', sha256=digest(EXE))
    flags, _, blob = rest.partition(':'); flags, _, margin = flags.partition('@')
    cmd = [sys.executable, '-B', str(HERE / 'xuci.py'), '--flags', str(int(flags))]
    info = dict(flags=int(flags))
    if margin: cmd += ['--rfp-margin', str(int(margin))]; info.update(rfp_margin=int(margin))
    if blob:
        path = Path(blob).resolve(strict=True); cmd += ['--student', str(path)]; info.update(student=str(path), student_sha256=digest(path))
    return name, (cmd, None), info


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cand', required=True); p.add_argument('--base', required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--nodes', type=int); g.add_argument('--depth', type=int); g.add_argument('--clock', type=float, nargs=2)
    p.add_argument('--openings', choices=['A', 'B', 'AB', 'C', 'ABC'], required=True); p.add_argument('--pairs', type=int, default=200)
    p.add_argument('--sprt', type=float, nargs=2, metavar=('ELO0', 'ELO1')); p.add_argument('--alpha', type=float, default=.05)
    p.add_argument('--beta', type=float, default=.05); p.add_argument('--min-pairs', type=int, default=10)
    p.add_argument('--jobs', type=int, default=8); p.add_argument('--limit', type=int, default=160)
    p.add_argument('--cand-dll'); p.add_argument('--base-dll')
    p.add_argument('--out', type=Path, required=True); p.add_argument('--seed', type=int, default=3160)
    a = p.parse_args()
    (cn, ccmd, cinfo), (bn, bcmd, binfo) = side(a.cand), side(a.base)
    for dll, (cmd, _), info in ((a.cand_dll, ccmd, cinfo), (a.base_dll, bcmd, binfo)):
        if dll:   # one side on its own engine build (e.g. old vs new move generator, same search node for node)
            path = Path(dll).resolve(strict=True); cmd += ['--dll', str(path)]; info.update(dll=str(path), dll_sha256=digest(path))
    if cn == bn: p.error('Names must differ')
    cores = (os.cpu_count() or 2) // 2   # physical cores on SMT machines; on hybrid CPUs use only the performance cores
    if a.clock and a.jobs > cores: p.error(f'Clock games: at most one job per physical core ({cores} here)')
    sets = list(a.openings)   # 'AB' -> A then B; 'ABC' -> A, B, C (research/search/openings_c.py)
    manifests = [OPENINGS / f'openings_{x}.json' for x in sets]
    openings = [r['fen'] for m in manifests for r in json.loads(m.read_text())['openings']][:a.pairs]
    manifest = manifests[0]
    commands = {cn: ccmd, bn: bcmd}
    mode = f'nodes {a.nodes}' if a.nodes else f'depth {a.depth}' if a.depth else f'clock {a.clock[0]}+{a.clock[1]}'
    cfg = dict(mode=mode, candidate={cn: cinfo}, baseline={bn: binfo}, openings=a.openings,
               openings_sha256=[digest(m) for m in manifests], sprt=dict(elo=a.sprt, alpha=a.alpha, beta=a.beta, min_pairs=a.min_pairs) if a.sprt else None,
               pairs=len(openings), limit=a.limit, jobs=a.jobs, seed=a.seed, platform=platform.platform(),
               sources={s: digest(ROOT / s) for s in ('engine/native/xtree.c', 'research/search/xtree.py', 'research/search/xuci.py',
                                                      'research/search/xmatch.py', 'engine/ladder_match.py', 'engine/ladder_uci.py', 'engine/board.py')},
               binary=digest(Path(os.environ['XTREE_DLL']).resolve() if os.environ.get('XTREE_DLL') else
                             ROOT / 'engine/native' / ('windows-x64-xtree.dll' if os.name == 'nt' else 'linux-x64-xtree.so')),
               binary_path=os.environ.get('XTREE_DLL', 'default'))
    out = a.out if a.out.is_absolute() else ROOT / a.out
    out.mkdir(parents=True, exist_ok=True); config = out / 'config.json'; spec = json.dumps(cfg, indent=2, sort_keys=True)
    if config.exists() and config.read_text() != spec: p.error('Configuration changed. Choose a fresh --out.')
    config.write_text(spec)
    order = list(enumerate(openings)); random.Random(a.seed).shuffle(order)
    lock = threading.Lock(); done = [0]; total = 2 * len(order)
    pair_scores = []; stop = threading.Event(); lower = math.log(a.beta / (1 - a.alpha)); upper = math.log((1 - a.beta) / a.alpha)
    verdict = [None]

    def play(item):
        i, fen = item
        if stop.is_set(): return
        got = []
        for s, (red, black) in enumerate(((cn, bn), (bn, cn))):
            path = out / f'game-{2 * i + s + 1:04d}.json'
            if path.exists(): r = json.loads(path.read_text())
            else:
                if a.clock: r = game(commands, fen, red, black, a.clock[0], a.clock[1], a.limit)
                else: r = game_go(commands, fen, red, black, f'go nodes {a.nodes}' if a.nodes else f'go depth {a.depth}', a.limit)
                tmp = path.with_suffix('.tmp'); tmp.write_text(json.dumps(r)); tmp.replace(path)
            v = {'1-0': 1., '0-1': 0., '1/2-1/2': .5}[r['result']]; got.append(v if r['red'] == cn else 1 - v)
            with lock:
                done[0] += 1
                print(f"{done[0]}/{total} {red} vs {black}: {r['result']} ({r['reason']}, {len(r['moves'])} plies)", flush=True)
        if a.sprt:
            with lock:
                pair_scores.append(sum(got) / 2); llr = sprt_llr(pair_scores, *a.sprt)
                print(f'  SPRT pairs {len(pair_scores)} score {np.mean(pair_scores):.3f} LLR {llr:+.2f} [{lower:.2f}, {upper:.2f}]', flush=True)
                if not stop.is_set() and len(pair_scores) >= a.min_pairs and (llr >= upper or llr <= lower):
                    verdict[0] = 'H1 accepted (candidate gains)' if llr >= upper else 'H0 accepted (no gain)'; stop.set()
    with ThreadPoolExecutor(a.jobs) as pool:
        for _ in pool.map(play, order): pass
    res = summarize(out, cn, bn)
    if a.sprt:
        res['sprt'] = dict(elo0=a.sprt[0], elo1=a.sprt[1], alpha=a.alpha, beta=a.beta, pairs=len(pair_scores),
                           llr=sprt_llr(pair_scores, *a.sprt), bounds=[lower, upper], verdict=verdict[0] or 'inconclusive (openings exhausted)')
        (out / 'summary.json').write_text(json.dumps(res, indent=2)); res['verdict'] += ' | SPRT: ' + res['sprt']['verdict']
    line = (f"{out.name} {cn} vs {bn} [{mode}]: {res['W']}/{res['D']}/{res['L']} score {res['score']:.3f} "
            f"CI [{res['score_bootstrap_95'][0]:.3f}, {res['score_bootstrap_95'][1]:.3f}] -> {res['verdict']}")
    with open(HERE / 'results/progress.log', 'a', encoding='utf8') as f: f.write(time.strftime('%Y-%m-%d %H:%M:%S ') + line + '\n')
    print(line); print(json.dumps(res['search'], indent=1))


if __name__ == '__main__':
    main()
