"""Produce a deterministic corpus from randomized depth-one self-play."""

import gzip, json, random, sys
from collections import Counter
from board import Board, PST


def write_corpus(path, target=26000, seed=3160):
    rng = random.Random(seed)
    seen = set()
    counts = Counter()
    game = 0
    with gzip.open(path, "wt", encoding="utf8") as out:
        while sum(counts.values()) < target:
            split = "val" if game % 10 == 0 else "test" if game % 10 == 1 else "train"
            b = Board()
            for ply in range(170):
                moves = b.legal()
                if not moves or b.draw():
                    break
                if ply >= 4 and ply % 3 == 1 and b.key not in seen:
                    seen.add(b.key)
                    counts[split] += 1
                    remaining = sum(bool(p) for p in b.a)
                    phase = (
                        "opening"
                        if ply <= 20
                        else "endgame"
                        if remaining <= 14
                        else "middle"
                    )
                    obj = dict(
                        fen=b.fen(), game=game, ply=ply, split=split, phase=phase
                    )
                    out.write(json.dumps(obj) + "\n")
                    if sum(counts.values()) >= target:
                        break
                if rng.random() < 0.30:
                    m = rng.choice(moves)
                else:

                    def preference(m):
                        s, t = m
                        p, q = b.a[s], b.a[t]
                        delta = PST[p, t] - PST[p, s] - (PST[q, t] if q else 0)
                        return b.side * delta + rng.uniform(0, 65)

                    m = max(moves, key=preference)
                b.push(m)
            game += 1
    return dict(counts)


def load(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        return [json.loads(line) for line in f]


def stratified(rows, n):
    pools = [
        [r for r in rows if r["phase"] == phase]
        for phase in ("opening", "middle", "endgame")
    ]
    for i, pool in enumerate(pools):
        random.Random(100 + i).shuffle(pool)
    selected = []
    while len(selected) < n and any(pools):
        for pool in pools:
            if pool and len(selected) < n:
                selected.append(pool.pop())
    return selected


if __name__ == "__main__":
    print(write_corpus(sys.argv[1]))
