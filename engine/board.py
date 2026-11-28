"""Xiangqi, square 0 = a9. Positive pieces are Red, at the bottom."""

from collections import Counter
from random import Random
from functools import lru_cache

START = "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1"
LETTERS = " pnbrcak"  # pawn, knight, elephant, rook, cannon, advisor, king
VALUE = [0, 100, 405, 205, 910, 440, 205, 10000]
MAX_PLIES = 240
rng = Random(3160)
Z = {(p, s): rng.getrandbits(64) for p in range(-7, 8) if p for s in range(90)}
TURN = rng.getrandbits(64)


def square(x, y):
    return y * 9 + x if 0 <= x < 9 and 0 <= y < 10 else -1


def uci(move):
    def name(s):
        return chr(97 + s % 9) + str(9 - s // 9)

    return name(move[0]) + name(move[1])


@lru_cache(None)
def geometry(p, s):
    side = 1 if p > 0 else -1
    kind = abs(p)
    x, y = s % 9, s // 9
    if kind in (4, 5):
        rays = []
        for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            ray = []
            for step in range(1, 10):
                t = square(x + dx * step, y + dy * step)
                if t < 0:
                    break
                ray.append(t)
            rays.append(ray)
        return rays
    steps = {
        1: [(0, -side)]
        + ([(1, 0), (-1, 0)] if (y <= 4 if side == 1 else y >= 5) else []),
        2: [
            (a, b)
            for a in (-2, -1, 1, 2)
            for b in (-2, -1, 1, 2)
            if abs(a) + abs(b) == 3
        ],
        3: [(a, b) for a in (-2, 2) for b in (-2, 2)],
        6: [(a, b) for a in (-1, 1) for b in (-1, 1)],
        7: [(1, 0), (-1, 0), (0, 1), (0, -1)],
    }[kind]
    targets = []
    for dx, dy in steps:
        nx, ny = x + dx, y + dy
        t = square(nx, ny)
        if t < 0:
            continue
        if kind == 3 and (ny < 5 if side == 1 else ny > 4):
            continue
        if kind in (6, 7) and not (
            3 <= nx <= 5 and (ny >= 7 if side == 1 else ny <= 2)
        ):
            continue
        block = -1
        if kind == 3:
            block = square(x + dx // 2, y + dy // 2)
        if kind == 2:
            block = square(
                x + (dx // 2 if abs(dx) == 2 else 0),
                y + (dy // 2 if abs(dy) == 2 else 0),
            )
        targets.append((t, block))
    return targets


def piece_score(p, s):
    kind = abs(p)
    side = 1 if p > 0 else -1
    advance = 9 - s // 9 if p > 0 else s // 9
    center = 4 - abs(4 - s % 9)
    bonus = {
        1: advance * 5 + (30 + center * 4 if advance >= 5 else 0),
        2: center * 5 + min(advance, 9 - advance) * 4,
        4: center * 2,
        5: center * 3,
    }.get(kind, 0)
    return side * (VALUE[kind] + bonus)


PST = {(p, s): piece_score(p, s) for p in range(-7, 8) if p for s in range(90)}
# Reverse leaper attacks allow cheap king-safety and candidate feature tests.
REVERSE = {}
for side in (-1, 1):
    for t in range(90):
        REVERSE[side, t] = []
    for k in (1, 2, 3, 6, 7):
        for s in range(90):
            for t, block in geometry(side * k, s):
                REVERSE[side, t].append((s, side * k, block))


class Board:
    def __init__(self, fen=START):
        parts = fen.split()
        if len(parts) < 2 or parts[1] not in ("w", "b", "r"):
            raise ValueError("Bad FEN side")
        self.a = []
        for row in (
            parts[0]
            .replace("h", "n")
            .replace("H", "N")
            .replace("e", "b")
            .replace("E", "B")
            .split("/")
        ):
            cells = []
            for ch in row:
                if ch in "123456789":
                    cells.extend([0] * int(ch))
                else:
                    cells.append(
                        LETTERS.index(ch.lower()) * (1 if ch.isupper() else -1)
                    )
            if len(cells) != 9:
                raise ValueError("Bad FEN rank")
            self.a.extend(cells)
        if len(self.a) != 90 or any(self.a.count(p) != 1 for p in (7, -7)):
            raise ValueError("Bad board or kings")
        self.side = 1 if parts[1] != "b" else -1
        self.kings = {i: self.a.index(7 * i) for i in (-1, 1)}
        self.key = TURN if self.side < 0 else 0
        self.score = 0
        for s, p in enumerate(self.a):
            if p:
                self.key ^= Z[p, s]
                self.score += PST[p, s]
        self.count = Counter({self.key: 1})
        self.ply = 0

    def fen(self):
        rows = []
        for y in range(10):
            r = "".join(
                (LETTERS[p].upper() if p > 0 else LETTERS[-p]) if p else "."
                for p in self.a[y * 9 : y * 9 + 9]
            )
            for n in range(9, 0, -1):
                r = r.replace("." * n, str(n))
            rows.append(r)
        return "/".join(rows) + (" w" if self.side > 0 else " b") + " - - 0 1"

    def attacked(self, t, by, king_target=False):
        a = self.a
        for s, p, block in REVERSE[by, t]:
            if a[s] == p and (block < 0 or not a[block]):
                return True
        for i, ray in enumerate(geometry(4, t)):
            screen = False
            for s in ray:
                p = a[s]
                if not p:
                    continue
                if not screen:
                    if p == 4 * by or (king_target and i < 2 and p == 7 * by):
                        return True
                    screen = True
                else:
                    if p == 5 * by:
                        return True
                    break
        return False

    def pseudo(self, s, p):
        a = self.a
        if abs(p) in (4, 5):
            for ray in geometry(p, s):
                screen = False
                for t in ray:
                    q = a[t]
                    if not q:
                        if not screen:
                            yield t
                    elif abs(p) == 5 and not screen:
                        screen = True
                    else:
                        if q * p < 0 and abs(q) != 7:
                            yield t
                        break
        else:
            for t, block in geometry(p, s):
                if (block < 0 or not a[block]) and a[t] * p <= 0 and abs(a[t]) != 7:
                    yield t

    def legal(self, first=False):
        a = self.a
        side = self.side
        king = self.kings[side]
        moves = []
        for s, p in enumerate(a):
            if p * side <= 0:
                continue
            for t in self.pseudo(s, p):
                q = a[t]
                a[s], a[t] = 0, p
                ok = not self.attacked(t if abs(p) == 7 else king, -side, True)
                a[s], a[t] = p, q
                if ok:
                    moves.append((s, t))
                    if first:
                        return moves
        return moves

    def push(self, m):
        s, t = m
        p, q = self.a[s], self.a[t]
        self.a[s], self.a[t] = 0, p
        self.score += PST[p, t] - PST[p, s]
        self.key ^= Z[p, s] ^ Z[p, t] ^ TURN
        if q:
            self.score -= PST[q, t]
            self.key ^= Z[q, t]
        if abs(p) == 7:
            self.kings[self.side] = t
        self.side = -self.side
        self.count[self.key] += 1
        self.ply += 1
        return q

    def pop(self, m, q):
        self.count[self.key] -= 1
        if not self.count[self.key]:
            del self.count[self.key]
        self.side = -self.side
        self.ply -= 1
        s, t = m
        p = self.a[t]
        self.a[s], self.a[t] = p, q
        self.key ^= Z[p, s] ^ Z[p, t] ^ TURN
        self.score -= PST[p, t] - PST[p, s]
        if q:
            self.score += PST[q, t]
            self.key ^= Z[q, t]
        if abs(p) == 7:
            self.kings[self.side] = s

    def draw(self):
        return self.count[self.key] >= 3 or self.ply >= MAX_PLIES


def perft(b, d):
    if not d:
        return 1
    moves = b.legal()
    if d == 1:
        return len(moves)
    total = 0
    for m in moves:
        q = b.push(m)
        total += perft(b, d - 1)
        b.pop(m, q)
    return total
