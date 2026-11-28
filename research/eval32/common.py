"""Shared, explicit Red-perspective evaluation and quantized inference contract."""
import gzip
import hashlib
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'engine'))
from board import Board

PILOT = ROOT / 'research/eval_pilot'
OUT = ROOT / 'research/eval32/results'
SEEDS = [3160, 3161, 3162]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf8')
    tmp.replace(path)


def signed_round(x):
    """C llround: nearest integer, exact halves away from zero."""
    x = np.asarray(x, dtype=np.float64)
    return (np.sign(x) * np.floor(np.abs(x) + 0.5)).astype(np.int64)


def scale_score(score):
    """C integer division truncates toward zero, applied once to whole score."""
    return int(score * 5 / 8)


def feature_ids(board, mirror=False):
    ids = [[], []]
    for s, p in enumerate(board.a):
        if not p:
            continue
        for perspective in (0, 1):
            q = p if perspective == 0 else -p
            t = s if perspective == 0 else (9 - s // 9) * 9 + s % 9
            if mirror:
                t = t // 9 * 9 + 8 - t % 9
            ids[perspective].append(((abs(q) - 1) + 7 * (q < 0)) * 90 + t)
    return ids


def canonical(fen):
    """Side-normalized board plus horizontal mirror, matching training symmetries."""
    b = Board(fen)
    a = b.a if b.side > 0 else [-b.a[(9 - s // 9) * 9 + s % 9] for s in range(90)]
    mirrored = [a[s // 9 * 9 + 8 - s % 9] for s in range(90)]
    return bytes(p + 7 for p in min(a, mirrored)).hex()


def load_network(path):
    raw = Path(path).read_bytes()
    if len(raw) != 40428 or raw[:8] != b'XQLAB032':
        raise ValueError('Expected 40428-byte XQLAB032 little-endian network')
    w = np.frombuffer(raw, dtype=np.int8, count=1260 * 32, offset=8).reshape(1260, 32)
    b = np.frombuffer(raw, dtype='<i2', count=32, offset=40328)
    v = np.frombuffer(raw, dtype=np.int8, count=32, offset=40392)
    scale = struct.unpack_from('<f', raw, 40424)[0]
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('Invalid head scale')
    return w, b, v, scale


def accumulators(board, network):
    w, bias, _, _ = network
    return np.array([bias.astype(np.int32) + w[ids].sum(axis=0, dtype=np.int32)
                     for ids in feature_ids(board)], dtype=np.int32)


def residual(acc, network, integer=True):
    _, _, v, scale = network
    diff = acc[0].clip(0, 128) - acc[1].clip(0, 128)
    value = int(diff @ v.astype(np.int32)) * float(scale) * (400.0 / 128.0)
    return int(signed_round(value)) if integer else value


def evaluate(board, mode, network=None):
    if mode == 'N':
        return board.score
    base = scale_score(board.score)
    return base + residual(accumulators(board, network), network) if mode == 'N+32' else base


def old_samples():
    with gzip.open(ROOT / 'data/positions.jsonl.gz', 'rt', encoding='utf8') as f:
        corpus = {r['fen']: r for r in map(json.loads, f)}
    rows = []
    with gzip.open(ROOT / 'data/ladder_scores.jsonl.gz', 'rt', encoding='utf8') as f:
        for fen, split, cp in map(json.loads, f):
            if cp is None or abs(cp) > 1500:
                continue
            board = Board(fen)
            rows.append(dict(fen=fen, split=split, cp_red=board.side * cp,
                             score=board.score, group='old-' + str(corpus[fen]['game'])))
    return rows


def calibration(pred, teacher):
    """L1 optimal zero-intercept scale = weighted median(y/x), train only."""
    pred, teacher = np.asarray(pred), np.asarray(teacher)
    keep = pred != 0
    ratios, weights = teacher[keep] / pred[keep], np.abs(pred[keep])
    order = np.argsort(ratios)
    return float(ratios[order][np.searchsorted(np.cumsum(weights[order]), weights.sum() / 2)])


def metrics(pred, teacher, groups=None, bootstrap=1000):
    from scipy.stats import spearmanr
    p, y = np.asarray(pred, dtype=float), np.asarray(teacher, dtype=float)
    mask = (np.abs(y) >= 50) & (np.abs(y) <= 400)
    corr = float(spearmanr(p, y).statistic) if len(p) > 1 and np.ptp(p) and np.ptp(y) else None
    result = dict(n=len(y), mae=float(np.abs(p-y).mean()), spearman=corr,
                  sign_50_400_n=int(mask.sum()),
                  sign_50_400=float(np.mean(np.sign(p[mask]) == np.sign(y[mask]))) if mask.any() else None,
                  zero_rule='teacher zero excluded by band; predicted zero counts as incorrect',
                  abs_cp_histogram={f'{lo}-{hi}':int(((np.abs(y)>=lo)&(np.abs(y)<hi)).sum())
                                    for lo,hi in [(0,50),(50,401),(401,801),(801,1501)]})
    if groups is not None:
        groups = np.array(groups)
        unique = np.unique(groups)
        result['groups'] = len(unique)
        rng = np.random.default_rng(20261126)
        indices = [np.flatnonzero(groups == g) for g in unique]
        if len(indices) > 1:
            values = []
            for _ in range(bootstrap):
                take = np.concatenate([indices[i] for i in rng.integers(0,len(indices),len(indices))])
                pm,ym=p[take],y[take]
                band=(np.abs(ym)>=50)&(np.abs(ym)<=400)
                values.append([np.abs(pm-ym).mean(),float(spearmanr(pm,ym).statistic)
                               if np.ptp(pm) and np.ptp(ym) else 0,
                               np.mean(np.sign(pm[band])==np.sign(ym[band])) if band.any() else np.nan])
            arr=np.array(values)
            result['bootstrap_95']={k:np.nanquantile(arr[:,i],[.025,.975]).tolist()
                                    for i,k in enumerate(('mae','spearman','sign_50_400'))
                                    if np.isfinite(arr[:,i]).any()}
    return result
