"""Run independently: python verify.py [--oracle 2000] [--positions 20]."""

import argparse, random
from board import Board, uci, perft
from search import Search, INF, MATE
from dataset import load, stratified
from teacher import ROOT


def minimax(b, d, ply=0):
    if b.draw():
        return 0
    moves = b.legal(first=not d)
    if not moves:
        return -MATE + ply
    if not d:
        return b.side * b.score
    best = -INF
    for m in moves:
        q = b.push(m)
        best = max(best, -minimax(b, d - 1, ply + 1))
        b.pop(m, q)
    return best


def oracle(n):
    import re
    import pyffish

    rng = random.Random(3160)
    b = Board()
    for _ in range(n):
        own = {uci(m): m for m in b.legal()}
        # Fairy-Stockfish numbers ranks 1..10; Pikafish UCI uses 0..9.
        ref = {
            re.sub(r"\d+", lambda x: str(int(x.group()) - 1), m)
            for m in pyffish.legal_moves("xiangqi", b.fen(), [])
        }
        if set(own) != ref:
            raise AssertionError((b.fen(), set(own) ^ ref))
        if not own or b.ply >= 120 or b.draw():
            b = Board()
        else:
            b.push(rng.choice(list(own.values())))
    print("pyffish matched", n)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--oracle", type=int, default=0)
    p.add_argument("--positions", type=int, default=20)
    a = p.parse_args()
    for d, ref in enumerate([1, 44, 1920, 79666, 3290240]):
        v = perft(Board(), d)
        assert v == ref, (d, v)
        print("perft", d, v, flush=True)
    rows = stratified(
        [x for x in load(ROOT / "data/positions.jsonl.gz") if x["split"] == "test"],
        a.positions,
    )
    for r in rows:
        b = Board(r["fen"])
        before = (b.key, b.score, b.fen(), b.count.copy(), b.kings.copy(), b.ply)
        for m in b.legal():
            q = b.push(m)
            fresh = Board(b.fen())
            assert (fresh.score, fresh.key) == (b.score, b.key)
            b.pop(m, q)
        target = minimax(b, 2)
        for v in ("A", "B"):
            assert Search(v).run(b, 2)["score"] == target
        assert before == (b.key, b.score, b.fen(), b.count, b.kings, b.ply)
    # Two cycles of the horses produce three occurrences of the starting board.
    b = Board()
    for m in ["b0c2", "b9c7", "c2b0", "c7b9"] * 2:
        b.push({uci(k): k for k in b.legal()}[m])
    assert b.draw()
    for fen, illegal in [
        ("4k4/9/9/9/4p4/9/9/9/1P7/1N2K4 w", "b0c2"),
        ("4k4/9/9/9/4p4/9/9/9/3P5/2B1K4 w", "c0e2"),
        ("4k4/9/9/9/4R4/9/9/9/9/4K4 w", "e5d5"),
        ("4k4/9/9/9/4p4/9/r8/9/9/C3K4 w", "a0a3"),
    ]:
        assert illegal not in {uci(m) for m in Board(fen).legal()}
    print("minimax, make/undo, targeted rules, repetition OK:", len(rows), "positions")
    if a.oracle:
        oracle(a.oracle)


if __name__ == "__main__":
    main()
