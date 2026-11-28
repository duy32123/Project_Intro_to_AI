"""Summarise the final arenas (paired bootstrap over openings). python -B research/distill/final_summary.py"""
import json, math, pathlib, numpy as np
from dcommon import ROOT, OUT, dump
V = {'1-0': 1., '0-1': 0., '1/2-1/2': .5}
elo = lambda p: 400 * math.log10(p / (1 - p)) if 0 < p < 1 else (math.inf if p >= 1 else -math.inf)
def pairs(run):
    g = {}
    for p in (ROOT / 'runs' / run).glob('game-*.json'):
        r = json.loads(p.read_text()); key = frozenset((r['red'], r['black']))
        g.setdefault((key, r['fen']), []).append(r)
    return g
def boot(x, n=50000):
    x = np.asarray(x); rng = np.random.default_rng(3160); b = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.quantile(b, .025)), float(np.quantile(b, .975))]
def match(g, left, right):
    per = {}; wdl = [0, 0, 0]
    for (key, fen), rs in g.items():
        if key != frozenset((left, right)) or len(rs) != 2: continue
        vs = [V[r['result']] if r['red'] == left else 1 - V[r['result']] for r in rs]
        for v in vs: wdl[{1.: 0, .5: 1, 0.: 2}[v]] += 1
        per[fen] = sum(vs) / 2
    x = list(per.values()); lo, hi = boot(x); s = float(np.mean(x))
    return dict(pairs=len(x), W=wdl[0], D=wdl[1], L=wdl[2], score=s, ci=[lo, hi], elo=elo(s), elo_ci=[elo(lo), elo(hi)]), per
def search(run, names):
    st = {n: [0, 0., []] for n in names}
    for p in (ROOT / 'runs' / run).glob('game-*.json'):
        r = json.loads(p.read_text())
        for t in r.get('traces', []):
            who = r['red'] if t['side'] == 1 else r['black']
            if who in st and 'nodes' in t: st[who][0] += t['nodes']; st[who][1] += t['elapsed']; st[who][2].append(t.get('depth', 0))
    return {n: dict(nps=v[0] / v[1] if v[1] else None, mean_depth=float(np.mean(v[2])) if v[2] else None) for n, v in st.items()}
out = {}
for run in ('final-depth5', 'final-clock-j6'):
    g = pairs(run); res = {}; per = {}
    for b in 'ABCDE': res[b], per[b] = match(g, b, 'N')
    diffs = {}
    for a, b in (('E', 'D'), ('E', 'C'), ('C', 'A'), ('D', 'B'), ('D', 'C')):
        common = sorted(set(per[a]) & set(per[b])); d = [per[a][f] - per[b][f] for f in common]
        diffs[f'{a}-{b}'] = dict(diff=float(np.mean(d)), ci=boot(d), n=len(d))
    out[run] = dict(vs_N=res, paired=diffs, search=search(run, list('ABCDEN')))
g = pairs('final-ladder-j6'); lad = {}
for l, r in (('NE', 'N'), ('N', 'Fairy-5'), ('N', 'Fairy5'), ('N+32', 'Fairy-5'), ('N+32', 'Fairy5')): lad[f'{l} vs {r}'] = match(g, l, r)[0]
out['final-ladder-j6'] = lad
dump(OUT / 'final_summary.json', out)
for run, v in out.items():
    print('==', run)
    items = v['vs_N'].items() if 'vs_N' in v else v.items()
    for k, m in items: print(f"{k:16s} {m['W']}/{m['D']}/{m['L']} score {m['score']:.3f} [{m['ci'][0]:.3f},{m['ci'][1]:.3f}] elo {m['elo']:+.0f} [{m['elo_ci'][0]:+.0f},{m['elo_ci'][1]:+.0f}]")
    if 'paired' in v:
        for k, d in v['paired'].items(): print(f"  {k}: {d['diff']:+.3f} [{d['ci'][0]:+.3f},{d['ci'][1]:+.3f}]")
        print('  search', {k: (round(s['mean_depth'], 2), int(s['nps'])) for k, s in v['search'].items() if s['nps']})
