"""Unseal the final holdout (300 parents, Pikafish depth 8 children) for the frozen candidate list.
Candidates: N (handwritten eval), cells A, B, C (original selection) and D, E (v2 window selection).
Nets are scored with netw.QSearch (bit-equal to native for width 32, verify_netw.py); N uses the native diagnostic DLL.
python -B research/distill/final_holdout.py"""
import json
import sqlite3
import numpy as np
from dcommon import OUT, digest, dump, log
from native_eval import Evaluator, score_parents, summarize
from netw import Net, QSearch

CANDIDATES = dict(A='cellA.bin', B='cellB.bin', C='cellC.bin', D='cellD_v2.bin', E='cellE_v2.bin')


def parents():
    with sqlite3.connect(OUT / 'holdout_teacher.sqlite') as db:
        labels = {r[0]: json.loads(r[1]) for r in db.execute('SELECT fen,payload FROM labels')}
    out = []
    for line in (OUT / 'holdout_final.jsonl').read_text(encoding='utf8').splitlines():
        r = json.loads(line); kids = []
        for c in r['children']:
            v = labels[c['fen']]
            kids.append(dict(c, teacher=-v['score_stm'] if v['kind'] == 'cp' else None))
        out.append(dict(r, children=kids))
    return out


def boot(x, seed=3160, n=20000):
    x = np.asarray(x, float); rng = np.random.default_rng(seed); b = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.quantile(b, .025)), float(np.quantile(b, .975))]


def main():
    hold = parents(); sel = OUT / 'selected'
    evals = {'N': Evaluator()}
    for name, f in CANDIDATES.items(): evals[name] = QSearch(Net((sel / f).read_bytes()))
    rows = {name: score_parents(e, hold) for name, e in evals.items()}
    ids = [r['id'] for r in rows['N']]
    assert all([r['id'] for r in v] == ids for v in rows.values())
    res = {}
    for name, rs in rows.items():
        s = summarize(rs); reg = [r['q']['regret'] for r in rs]; top = [r['q']['top1'] for r in rs]
        s.update(q_regret_95=boot(reg), q_top1_95=boot(top))
        if name != 'N':
            base = [r['q']['regret'] for r in rows['N']]
            s['q_regret_minus_N'] = float(np.mean(np.subtract(reg, base))); s['q_regret_minus_N_95'] = boot(np.subtract(reg, base))
        res[name] = s
    d = np.subtract([r['q']['regret'] for r in rows['E']], [r['q']['regret'] for r in rows['D']])
    dump(OUT / 'final_holdout.json', dict(parents_scored=len(ids), holdout_sha256=digest(OUT / 'holdout_final.jsonl'),
         candidates={k: dict(file=v, sha256=digest(sel / v)) for k, v in CANDIDATES.items()}, results=res,
         E_minus_D_q_regret=float(d.mean()), E_minus_D_q_regret_95=boot(d),
         rule='regret/top1 vs Pikafish depth-8 children, q = full-window quiescence; parents with a mate child skipped; '
              'bootstrap over parents (20000, seed 3160)'))
    for k, s in res.items():
        log(f"final holdout {k}: q_regret {s['q_regret']:.1f} {s['q_regret_95']} q_top1 {s['q_top1']:.3f} static_regret {s['static_regret']:.1f}")
    log(f'final holdout E-D q_regret {d.mean():+.2f} {boot(d)}')


if __name__ == '__main__':
    main()
