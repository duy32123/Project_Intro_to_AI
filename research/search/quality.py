"""Equal-time move quality on the sealed distill holdout: each search variant picks a move within a fixed time budget;
regret = Pikafish depth-8 best child - chosen child (cp, parent side). Parents with a mate child are skipped.
python -B research/search/quality.py --flags 0 --seconds 0.2 [--student BLOB]
Set XTREE_DLL to the build under test. Run variants as separate single-threaded processes.
"""
import argparse
import json
import sqlite3
import numpy as np
from xtree import ROOT, HERE, XSearch, digest
from board import Board

HOLD = ROOT / 'research/distill/results'
E = HOLD / 'selected/cellE_v2.bin'


def parents():
    with sqlite3.connect(HOLD / 'holdout_teacher.sqlite') as db:
        lab = {r[0]: json.loads(r[1]) for r in db.execute('SELECT fen,payload FROM labels')}
    out = []
    for line in (HOLD / 'holdout_final.jsonl').read_text(encoding='utf8').splitlines():
        r = json.loads(line); kids = {}
        for c in r['children']:
            v = lab[c['fen']]
            if v['kind'] != 'cp': kids = None; break
            kids[c['move']] = -v['score_stm']
        if kids and len(kids) >= 2: out.append((r['id'], r['fen'], kids))
    return out


def main():
    p = argparse.ArgumentParser(); p.add_argument('--flags', type=int, required=True)
    p.add_argument('--seconds', type=float, required=True); p.add_argument('--student', default=str(E))
    a = p.parse_args(); blob = open(a.student, 'rb').read()
    rows = []
    for pid, fen, kids in parents():
        e = XSearch(2, blob, a.flags)
        r = e.run(Board(fen), 64, a.seconds)
        best = max(kids.values())
        rows.append(dict(id=pid, move=r['move'], depth=r['depth'], nodes=r['nodes'],
                         regret=best - kids[r['move']], top1=int(kids[r['move']] == best)))
    res = dict(flags=a.flags, seconds=a.seconds, student_sha256=digest(a.student), parents=len(rows),
               regret=float(np.mean([r['regret'] for r in rows])), top1=float(np.mean([r['top1'] for r in rows])),
               mean_depth=float(np.mean([r['depth'] for r in rows])), mean_nodes=float(np.mean([r['nodes'] for r in rows])),
               rows=rows)
    out = HERE / f'results/quality_f{a.flags}_t{a.seconds}.json'; out.write_text(json.dumps(res, indent=1))
    print(f"flags={a.flags} t={a.seconds}s parents={len(rows)} regret={res['regret']:.1f} top1={res['top1']:.3f} "
          f"depth={res['mean_depth']:.2f} nodes={res['mean_nodes']:.0f}", flush=True)


if __name__ == '__main__':
    main()
