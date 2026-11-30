"""Opening set C for longer SPRTs: 300 fresh openings, same recipe as research/distill/openings.py (A and B), one per
seeded self-play game (seeds 735000+), never a geometry from the old corpus, the eval32/distill holdouts, A or B.
python -B research/search/openings_c.py      -> research/distill/results/openings_C.json
"""
import gzip
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'research/distill'))
from dcommon import EVAL32, OUT, Board, canonical, dump, digest, forbidden_canonicals  # noqa: E402
from board import PST  # noqa: E402

COUNT, BASE = 300, 735000


def main():
    with gzip.open(ROOT / 'data/positions.jsonl.gz', 'rt', encoding='utf8') as f:
        used = {canonical(r['fen']) for r in map(json.loads, f)}
    used |= {r['canonical'] for r in json.loads((EVAL32 / 'arena_positions.json').read_text(encoding='utf8'))}
    for keys in forbidden_canonicals().values(): used |= keys
    for name in ('A', 'B'):
        used |= {r['canonical'] for r in json.loads((OUT / f'openings_{name}.json').read_text())['openings']}
    chosen = []; game = 0
    while len(chosen) < COUNT:
        seed = BASE + game; b = Board(); rng = random.Random(seed); target = 8 + game % 11
        for ply in range(target + 1):
            moves = b.legal()
            if not moves or b.draw(): break
            if ply == target:
                key = canonical(b.fen())
                if key not in used and len(moves) >= 2:
                    chosen.append(dict(fen=b.fen(), group=f'search-C-{game}', seed=seed, ply=ply, canonical=key)); used.add(key)
                break
            if rng.random() < .4: move = rng.choice(moves)
            else:
                def score(m):
                    s, t = m; p, q = b.a[s], b.a[t]
                    return b.side * (PST[p, t] - PST[p, s] - (PST[q, t] if q else 0)) + rng.uniform(0, 90)
                move = max(moves, key=score)
            b.push(move)
        game += 1
    path = OUT / 'openings_C.json'
    dump(path, dict(schema_version=1, source=f'fresh self-play seeds {chosen[0]["seed"]}..{chosen[-1]["seed"]} (recipe of openings A/B)',
                    forbidden_sources=['old corpus (all splits)', 'legacy 500 games', 'eval32 holdout/openings', 'diagnosis parents',
                                       'openings A', 'openings B'], openings=chosen))
    print(f'openings C: {len(chosen)} -> {path} sha256={digest(path)[:12]}')


if __name__ == '__main__':
    main()
