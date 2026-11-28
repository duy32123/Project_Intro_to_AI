"""Offline 2x2 table. Every cell's per-seed best checkpoint (3 each) and the selected one, scored with the
Python QSearch (== native for width 32) on: validation parents (used for selection -> optimistic) and the
254 diagnosis parents (never used for selection of these models; descriptive). Sealed final holdout NOT read.
python -B research/distill/width_offline.py
"""
import collections
import json
import numpy as np
from dcommon import OUT, digest, dump, log
from native_eval import score_parents, summarize, Evaluator
from netw import Net, QSearch
from offline_rank import diagnosis_parents

CELLS = ['A', 'B', 'C', 'D']; SEEDS = [3160, 3161, 3162]; SEED = 20261126
CONTRASTS = [('B', 'A', 'capacity @ current data'), ('D', 'C', 'capacity @ expanded data'),
             ('C', 'A', 'data @ width 32'), ('D', 'B', 'data @ width 64')]


def paired(per_a, per_b, level, metric):
    g = collections.defaultdict(list)
    for x, y in zip(per_a, per_b):
        assert x['id'] == y['id']
        if x[level][metric] is not None and y[level][metric] is not None: g[x['group']].append(y[level][metric] - x[level][metric])
    s = np.array([sum(v) for v in g.values()]); c = np.array([len(v) for v in g.values()])
    take = np.random.default_rng(SEED).integers(0, len(s), (10000, len(s))); boot = s[take].sum(1) / c[take].sum(1)
    return dict(delta=float(s.sum() / c.sum()), ci95=np.quantile(boot, [.025, .975]).tolist(), groups=len(s))


def main():
    val = [r for r in json.loads((OUT / 'pairs_dataset.json').read_text(encoding='utf8')) if r['split'] == 'val']
    sets = dict(validation=val, diagnosis254=diagnosis_parents()); report = dict(sets={})
    for name, parents in sets.items():
        per_sel = {c: score_parents(QSearch(Net((OUT / f'selected/cell{c}.bin').read_bytes())), parents) for c in CELLS}
        per_sel['N'] = score_parents(Evaluator(None), parents)
        seeds = {c: [summarize(score_parents(QSearch(Net((OUT / f'width/{c}/{s}/best.bin').read_bytes())), parents)) for s in SEEDS] for c in CELLS}
        out = dict(selected={k: summarize(v) for k, v in per_sel.items()},
                   per_seed={c: dict(q_regret=[x['q_regret'] for x in seeds[c]], q_top1=[x['q_top1'] for x in seeds[c]],
                                     mean_q_regret=float(np.mean([x['q_regret'] for x in seeds[c]])),
                                     mean_q_top1=float(np.mean([x['q_top1'] for x in seeds[c]]))) for c in CELLS},
                   contrasts=[dict(a=b, b=a, meaning=m, **{f'{lvl}_{met}': paired(per_sel[b], per_sel[a], lvl, met)
                                                          for lvl in ('q', 'static') for met in ('regret', 'top1')})
                              for a, b, m in CONTRASTS],
                   vs_N={c: {met: paired(per_sel['N'], per_sel[c], 'q', met) for met in ('regret', 'top1')} for c in CELLS})
        report['sets'][name] = out
        log(f'{name}: ' + ' | '.join(f'{c} q_regret={out["selected"][c]["q_regret"]:.1f} (seeds mean {out["per_seed"][c]["mean_q_regret"]:.1f}) '
                                     f'q_top1={out["selected"][c]["q_top1"]:.3f}' for c in CELLS) + f' | N q_regret={out["selected"]["N"]["q_regret"]:.1f}')
        for x in out['contrasts']:
            log(f'  {x["b"]}-{x["a"]} ({x["meaning"]}): q_regret {x["q_regret"]["delta"]:+.2f} {np.round(x["q_regret"]["ci95"], 2).tolist()}  '
                f'q_top1 {x["q_top1"]["delta"]:+.3f} {np.round(x["q_top1"]["ci95"], 3).tolist()}')
    report['models'] = {c: digest(OUT / f'selected/cell{c}.bin') for c in CELLS}
    report['notes'] = ['validation parents chose the checkpoints -> optimistic for every cell (same 96 candidates per cell)',
                       '254 diagnosis parents have been inspected repeatedly -> descriptive only', 'sealed holdout untouched']
    dump(OUT / 'width_offline.json', report)


if __name__ == '__main__':
    main()
