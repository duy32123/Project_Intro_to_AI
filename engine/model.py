"""A shared linear move scorer, with colour-normalized squares."""

import numpy as np

TABLE = 7 * 90 * 90
DIM = TABLE + 5


def features(b, m):
    s, t = m
    p = b.a[s]
    side = b.side
    # Reflect ranks for Black. Files retain their left-to-right orientation.
    src = s if side == 1 else (9 - s // 9) * 9 + s % 9
    dst = t if side == 1 else (9 - t // 9) * 9 + t % 9
    ids = [(abs(p) - 1) * 8100 + src * 90 + dst]
    threatened = b.attacked(s, -side)
    captured = b.a[t]
    b.a[s], b.a[t] = 0, p
    try:
        unsafe = b.attacked(t, -side)
        flags = (
            b.attacked(b.kings[-side], side, True),
            unsafe,
            b.attacked(t, side),
            threatened and not unsafe,
            src // 9 >= 5 and dst // 9 < 5,
        )
    finally:
        b.a[s], b.a[t] = p, captured
    ids.extend(TABLE + i for i, v in enumerate(flags) if v)
    return ids


def candidates(b, moves):
    return [features(b, m) for m in moves]


def scores(weights, rows):
    return np.array([sum(weights[i] for i in row) for row in rows])


def probabilities(logits):
    v = np.exp(logits - logits.max())
    return v / v.sum()


def gradient(rows, coeff):
    out = {}
    for row, c in zip(rows, coeff):
        for i in row:
            out[i] = out.get(i, 0.0) + float(c)
    return out


def train_ranker(train, val, epochs, seed):
    if not train or not val:
        raise ValueError("Need eligible quiet labels in train and validation")
    rng = np.random.default_rng(seed)
    best = None
    trials = []
    for reg in (0.0001, 0.001):
        w = np.zeros(DIM)
        first = np.zeros(DIM)
        second = np.zeros(DIM)
        step = 0
        for epoch in range(epochs):
            indices = rng.permutation(len(train))
            for offset in range(0, len(indices), 64):
                batch = indices[offset : offset + 64]
                g = reg * w
                for j in batch:
                    rows, target = train[j]
                    coeff = probabilities(scores(w, rows))
                    coeff[target] -= 1
                    for k, v in gradient(rows, coeff).items():
                        g[k] += v / len(batch)
                step += 1
                first = 0.9 * first + 0.1 * g
                second = 0.999 * second + 0.001 * g * g
                w -= (
                    0.02
                    * (first / (1 - 0.9**step))
                    / (np.sqrt(second / (1 - 0.999**step)) + 1e-8)
                )
            stats = evaluate(w, val)
            trials.append(dict(reg=reg, epoch=epoch + 1, **stats))
            print(
                f"reg={reg} epoch={epoch + 1}/{epochs} val_loss={stats['loss']:.4f} top3={stats['top3']:.3f}",
                flush=True,
            )
            if best is None or stats["loss"] < best[0]:
                best = stats["loss"], w.copy(), trials[-1]
    return best[1], dict(selected=best[2], trials=trials)


def evaluate(w, samples):
    ranks = []
    losses = []
    for rows, target in samples:
        logits = scores(w, rows)
        rank = list(np.argsort(-logits, kind="stable")).index(target) + 1
        ranks.append(rank)
        losses.append(-np.log(max(1e-15, probabilities(logits)[target])))
    return dict(
        n=len(ranks),
        top1=float(np.mean(np.array(ranks) == 1)),
        top3=float(np.mean(np.array(ranks) <= 3)),
        mean_rank=float(np.mean(ranks)),
        loss=float(np.mean(losses)),
    )
