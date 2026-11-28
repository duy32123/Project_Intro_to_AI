"""Two fresh opening sets (A: fixed-depth arena, B: clock arena), 100 each, one per source game.
python -B research/distill/openings.py
"""
import gzip
import json
import random
from dcommon import ROOT, EVAL32, OUT, Board, canonical, dump, digest, forbidden_canonicals, log
from board import PST


def main():
    with gzip.open(ROOT / 'data/positions.jsonl.gz', 'rt', encoding='utf8') as f:
        used = {canonical(r['fen']) for r in map(json.loads, f)}
    used |= {r['canonical'] for r in json.loads((EVAL32 / 'arena_positions.json').read_text(encoding='utf8'))}
    for keys in forbidden_canonicals().values():
        used |= keys
    sets = {}
    for name, base in (('A', 733000), ('B', 734000)):
        chosen = []; game = 0
        while len(chosen) < 100:
            seed = base + game; b = Board(); rng = random.Random(seed); target = 8 + game % 11
            for ply in range(target + 1):
                moves = b.legal()
                if not moves or b.draw():
                    break
                if ply == target:
                    key = canonical(b.fen())
                    if key not in used and len(moves) >= 2:
                        chosen.append(dict(fen=b.fen(), group=f'distill-{name}-{game}', seed=seed, ply=ply, canonical=key))
                        used.add(key)
                    break
                if rng.random() < .4:
                    move = rng.choice(moves)
                else:
                    def score(m):
                        s, t = m; p, q = b.a[s], b.a[t]
                        return b.side * (PST[p, t] - PST[p, s] - (PST[q, t] if q else 0)) + rng.uniform(0, 90)
                    move = max(moves, key=score)
                b.push(move)
            game += 1
        sets[name] = chosen
    assert not ({r['canonical'] for r in sets['A']} & {r['canonical'] for r in sets['B']})
    for name, rows in sets.items():
        path = OUT / f'openings_{name}.json'
        dump(path, dict(schema_version=1, source=f'fresh self-play seeds {rows[0]["seed"]}..{rows[-1]["seed"]}',
                        forbidden_sources=['old corpus (all splits)', 'legacy 500 games', 'eval32 holdout/openings',
                                           'diagnosis parents'], openings=rows))
        log(f'openings {name}: {len(rows)} -> {path.name} sha256={digest(path)[:12]}')


if __name__ == '__main__':
    main()
