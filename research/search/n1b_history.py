"""N1b history-safety test: same board, different history. H2 = the real game history. H1 = H2 plus two extra
occurrences of ~30 positions two plies ahead, so in H1 reaching any of them is an immediate repetition draw.
Warm a carried table on H1, then search H2 with that table; with exact-depth reuse (flags 3) the H2 score must equal a
cold search of H2. Also reports how often H1 really changes the score (the test has teeth only if it does).
python -B research/search/n1b_history.py --flags 3 [--depth 5]
"""
import argparse
import json
import random
from xtree import XSearch, Keep, HERE
from bench import sequences
from board import Board, uci


def grandchildren(b, rng, k=30):
    keys = []
    for m in b.legal():
        q = b.push(m)
        for r in b.legal():
            q2 = b.push(r); keys.append(b.key); b.pop(r, q2)
        b.pop(m, q)
    rng.shuffle(keys)
    return keys[:k]


def main():
    p = argparse.ArgumentParser(); p.add_argument('--flags', type=int, default=3); p.add_argument('--depth', type=int, default=5)
    a = p.parse_args(); rng = random.Random(3160)
    rows = []
    for fen, moves in sequences():
        b = Board(fen)
        for ply, move in enumerate(moves):
            if ply % 6 == 3:
                cold = XSearch(0).run(b, a.depth)
                extra = grandchildren(b, rng)
                for key in extra: b.count[key] += 2
                keep = Keep(); h1 = XSearch(0, None, a.flags, None, keep).run(b, a.depth)
                for key in extra:
                    b.count[key] -= 2
                    if not b.count[key]: del b.count[key]
                warm = XSearch(0, None, a.flags, None, keep).run(b, a.depth)
                rows.append(dict(cold=cold['score'], h1=h1['score'], warm=warm['score'], same=warm['score'] == cold['score'],
                                 h1_differs=h1['score'] != cold['score'], cold_move=cold['move'], warm_move=warm['move']))
            b.push({uci(m): m for m in b.legal()}[move])
    res = dict(flags=a.flags, depth=a.depth, pairs=len(rows), warm_equals_cold=sum(r['same'] for r in rows),
               h1_changes_score=sum(r['h1_differs'] for r in rows),
               h1_changes_and_warm_equals_cold=sum(r['same'] and r['h1_differs'] for r in rows),
               mismatches=[r for r in rows if not r['same']][:10])
    (HERE / f'results/n1b_history_flags{a.flags}_d{a.depth}.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
