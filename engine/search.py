import time
from collections import defaultdict
from board import VALUE, uci
from model import candidates, scores, probabilities

MATE = 100000
INF = 200000


class Search:
    def __init__(self, variant="B", weights=None, bandit=None):
        if variant not in ("A", "B", "C1", "C2"):
            raise ValueError(variant)
        if variant.startswith("C") and weights is None:
            raise ValueError("Missing training checkpoint")
        self.variant, self.weights, self.bandit = variant, weights, bandit
        self.tt = {}
        self.killers = defaultdict(list)
        self.history = defaultdict(int)
        self.nodes = self.cuts = self.first = self.cut_rank = self.calls = 0
        self.deadline = None
        self.play_mode = False
        self.root_order = []

    def order(self, b, moves, d, ply):
        if self.variant == "A":
            return moves, None
        tt = self.tt.get(b.key)
        killers = self.killers[ply]
        captures = []
        special = []
        quiet = []
        for m in moves:
            s, t = m
            if m == tt:
                continue
            if b.a[t]:
                captures.append(m)
            elif m in killers:
                special.append(m)
            else:
                quiet.append(m)
        captures.sort(
            key=lambda m: 16 * VALUE[abs(b.a[m[1]])] - VALUE[abs(b.a[m[0]])],
            reverse=True,
        )
        special.sort(key=killers.index)
        prefix = ([tt] if tt in moves else []) + captures + special
        event = None
        if self.weights is not None and d >= 2 and len(quiet) > 1:
            rows = candidates(b, quiet)
            values = scores(self.weights, rows)
            self.calls += 1
            indices = sorted(range(len(quiet)), key=lambda i: -values[i])
            if self.bandit is not None and ply:
                probs = probabilities(values)
                chosen = int(self.bandit.rng.choice(len(quiet), p=probs))
                indices.remove(chosen)
                indices.insert(0, chosen)
                event = (len(prefix), rows, probs, chosen)
            quiet = [quiet[i] for i in indices]
        else:
            quiet.sort(key=lambda m: self.history.get((b.side, m), 0), reverse=True)
        return prefix + quiet, event

    def quiescence(self, b, alpha, beta, ply, left):
        """Play mode only. Search captures or all evasions while in check."""
        self.nodes += 1
        if self.deadline and self.nodes % 64 == 1 and time.monotonic() >= self.deadline:
            raise TimeoutError
        if b.draw():
            return 0
        legal = b.legal()
        if not legal:
            return -MATE + ply
        static = b.side * b.score
        if left == 0:
            return static
        checked = b.attacked(b.kings[b.side], -b.side, True)
        if not checked:
            if static >= beta:
                return static
            alpha = max(alpha, static)
            legal = [m for m in legal if b.a[m[1]]]
        legal.sort(key=lambda m: VALUE[abs(b.a[m[1]])], reverse=True)
        for m in legal:
            q = b.push(m)
            try:
                value = -self.quiescence(b, -beta, -alpha, ply + 1, left - 1)
            finally:
                b.pop(m, q)
            if value >= beta:
                return value
            alpha = max(alpha, value)
        return alpha

    def visit(self, b, d, alpha, beta, ply):
        self.nodes += 1
        if (
            self.deadline
            and (self.nodes % 64 == 1)
            and time.monotonic() >= self.deadline
        ):
            raise TimeoutError
        if b.draw():
            return 0, None
        if d == 0:
            if self.play_mode:
                return self.quiescence(b, alpha, beta, ply, 3), None
            return (b.side * b.score if b.legal(first=True) else -MATE + ply), None
        moves = b.legal()
        if not moves:
            return -MATE + ply, None
        moves, event = self.order(b, moves, d, ply)
        if not ply:
            self.root_order = [uci(m) for m in moves]
        best = -INF
        choice = None
        for rank, m in enumerate(moves, 1):
            q = b.push(m)
            try:
                v = -self.visit(b, d - 1, -beta, -alpha, ply + 1)[0]
            finally:
                b.pop(m, q)
            if v > best:
                best, choice = v, m
            alpha = max(alpha, v)
            cut = alpha >= beta
            if event is not None and rank == event[0] + 1:
                self.bandit.observe(*event[1:], float(cut))
            if cut:
                self.cuts += 1
                self.first += rank == 1
                self.cut_rank += rank
                if not q and self.variant != "A":
                    bucket = self.killers[ply]
                    self.killers[ply] = [m] + [x for x in bucket if x != m][:1]
                    self.history[b.side, m] += d * d
                break
        if self.variant != "A":
            self.tt[b.key] = choice
        return best, choice

    def run(self, b, depth, seconds=None):
        start = time.monotonic()
        if seconds:
            self.deadline = start + seconds
            self.play_mode = True
        move = None
        score = None
        done = 0
        order = []
        for d in range(1, depth + 1):
            try:
                value, pick = self.visit(b, d, -INF, INF, 0)
            except TimeoutError:
                break
            score, move, done, order = value, pick, d, self.root_order[:]
            if move is None:
                break
        if done == 0 and not b.draw():
            legal = b.legal(first=True)
            move = legal[0] if legal else None
        return dict(
            move=uci(move) if move else None,
            score=score,
            depth=done,
            nodes=self.nodes,
            seconds=time.monotonic() - start,
            cuts=self.cuts,
            first_cut=self.first / max(1, self.cuts),
            mean_cut_rank=self.cut_rank / max(1, self.cuts),
            model_calls=self.calls,
            root_order=order,
        )
