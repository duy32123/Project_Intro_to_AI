"""Gate G1: sibling-ranking metrics of N, V1..V5 on validation parents (gate) and the 254 diagnosis parents (descriptive).
python -B research/distill/offline_rank.py
"""
import collections
import json
import numpy as np
from dcommon import OUT, DIAG, V1_BLOB, digest, dump, log
from native_eval import Evaluator, score_parents, summarize

SEED = 20261126


def candidates():
    c = {'N': None, 'V1': V1_BLOB, 'V2': OUT / 'selected/lambda0.25.bin'}
    for name, file in (('V0', 'value'), ('V3', 'quiet'), ('V4', 'rank'), ('V5', 'rankq')):
        path = OUT / f'selected/{file}.bin'
        if path.exists(): c[name] = path
    return c


def diagnosis_parents():
    rows = json.loads((DIAG / 'scores.json').read_text())['parents']
    return [dict(id=r['id'], group=r['group'], fen=r['fen'],
                 children=[dict(move=c['move'], teacher=c['teacher']) for c in r['children']]) for r in rows]


def deltas(per, ref, names):
    out = []
    for name in names:
        if name == ref: continue
        for level in ('static', 'q'):
            for metric in ('top1', 'tau', 'regret'):
                grouped = collections.defaultdict(list)
                for a, b in zip(per[ref], per[name]):
                    assert a['id'] == b['id']
                    x, y = a[level][metric], b[level][metric]
                    if x is not None and y is not None: grouped[a['group']].append(y - x)
                sums = np.array([sum(v) for v in grouped.values()]); counts = np.array([len(v) for v in grouped.values()])
                rng = np.random.default_rng(SEED); take = rng.integers(0, len(sums), (10000, len(sums)))
                boot = sums[take].sum(1) / counts[take].sum(1)
                out.append(dict(model=name, reference=ref, level=level, metric=metric, delta=float(sums.sum() / counts.sum()),
                                ci95=np.quantile(boot, [.025, .975]).tolist(), groups=len(sums)))
    return out


def main():
    models = candidates()
    val = [r for r in json.loads((OUT / 'pairs_dataset.json').read_text(encoding='utf8')) if r['split'] == 'val']
    report = dict(models={k: (digest(v) if v else 'handwritten') for k, v in models.items()})
    for setname, parents in (('validation', val), ('diagnosis254', diagnosis_parents())):
        per = {name: score_parents(Evaluator(path.read_bytes() if path else None), parents) for name, path in models.items()}
        report[setname] = dict(summary={n: summarize(r) for n, r in per.items()},
                               vs_V1=deltas(per, 'V1', models), vs_V2=deltas(per, 'V2', models), vs_N=deltas(per, 'N', models))
        log(f'{setname}: ' + ' | '.join(f'{n} q_top1={s["q_top1"]:.4f} q_regret={s["q_regret"]:.1f}'
                                        for n, s in report[setname]['summary'].items()))
    gate = {}
    for name in ('V4', 'V5', 'V3', 'V0'):
        if name not in models: continue
        find = lambda ref: next(d for d in report['validation'][f'vs_{ref}'] if d['model'] == name and d['level'] == 'q' and d['metric'] == 'regret')
        v1, v2 = find('V1'), find('V2')
        gate[name] = dict(q_regret_vs_V1=v1, q_regret_vs_V2=v2,
                          passed=bool(v1['ci95'][1] < 0 and v2['ci95'][0] <= 0))
    report['G1'] = dict(rule='q-regret on validation parents: CI vs V1 entirely below 0, and not worse than V2 (CI vs V2 not entirely above 0)',
                        results=gate, note='diagnosis254 already used for lambda exploration: descriptive only, never a gate')
    dump(OUT / 'offline_rank.json', report)
    for n, g in gate.items(): log(f'G1 {n}: {"PASS" if g["passed"] else "FAIL"}  vs V1 {g["q_regret_vs_V1"]["delta"]:+.2f} {g["q_regret_vs_V1"]["ci95"]}  vs V2 {g["q_regret_vs_V2"]["delta"]:+.2f} {g["q_regret_vs_V2"]["ci95"]}')


if __name__ == '__main__':
    main()
