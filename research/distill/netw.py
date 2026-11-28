"""Width-generic XQLAB residual network (same features, residual formula and rounding as XQLAB032).
Blob: b'XQLAB' + 3-digit width + int8 W[1260][H] + int16 b[H] + int8 v[H] + float32 scale.
Width 32 is byte-identical to eval32/train.quantize. Python quiescence mirrors native quiet_search exactly
(verified against diagnose.dll for width 32 by verify_netw.py)."""
import struct
import numpy as np
import torch
from dcommon import Board, uci
from common import feature_ids, scale_score, signed_round
from search import MATE, VALUE

FEATURES = 1260


def blob_size(h):
    return 8 + FEATURES * h + 2 * h + h + 4


def quantize(params):
    w, v, b = [p.detach().cpu().numpy() for p in params]; h = w.shape[1]
    wq = np.rint(w * 128).clip(-127, 127).astype('i1'); bq = np.rint(b * 128).clip(-32768, 32767).astype('<i2')
    scale = np.float32(max(float(np.max(np.abs(v))) / 127, 1e-12)); vq = np.rint(v / scale).clip(-127, 127).astype('i1')
    return f'XQLAB{h:03d}'.encode() + wq.tobytes() + bq.tobytes() + vq.tobytes() + struct.pack('<f', scale)


def load(raw):
    h = int(raw[5:8].decode()); assert raw[:5] == b'XQLAB' and len(raw) == blob_size(h)
    o = 8; w = np.frombuffer(raw, 'i1', FEATURES * h, o).reshape(FEATURES, h).astype(np.int32); o += FEATURES * h
    b = np.frombuffer(raw, '<i2', h, o).astype(np.int32); o += 2 * h
    v = np.frombuffer(raw, 'i1', h, o).astype(np.int32); o += h
    return w, b, v, float(struct.unpack_from('<f', raw, o)[0])


class Net:
    def __init__(self, raw):
        self.w, self.b, self.v, self.scale = load(raw)
        self.k = self.scale * (400.0 / 128.0)

    def acc(self, board):
        return [self.b + self.w[ids].sum(0) if ids else self.b.copy() for ids in feature_ids(board)]

    def residual(self, acc):
        dot = int((np.clip(acc[0], 0, 128) - np.clip(acc[1], 0, 128)) @ self.v)
        x = dot * self.k
        return int(np.sign(x) * np.floor(abs(x) + .5))

    def red(self, board, acc=None):
        """Deployed integer score, Red perspective: trunc(5/8 N) + llround(residual)."""
        return scale_score(board.score) + self.residual(acc if acc is not None else self.acc(board))

    def predict(self, rows_ids, bases):
        """Batch quantized prediction from padded feature ids (N,2,32) with pad=1260."""
        w = np.vstack([self.w, np.zeros((1, self.w.shape[1]), np.int32)])
        acc = np.clip(w[rows_ids].sum(2) + self.b, 0, 128)
        dot = ((acc[:, 0] - acc[:, 1]) * self.v).sum(1).astype(float)
        return np.asarray(bases) + signed_round(dot * self.k)


def _row(p, s, view):
    q = p if view == 0 else -p
    t = s if view == 0 else (9 - s // 9) * 9 + s % 9
    return ((abs(q) - 1) + 7 * (q < 0)) * 90 + t


class QSearch:
    """Full-window quiescence (ply=1, left=3) with incremental accumulators; returns parent-STM score."""
    def __init__(self, net):
        self.net = net

    def _apply(self, acc, p, s, sign):
        for view in (0, 1):
            acc[view] += sign * self.net.w[_row(p, s, view)]

    def _push(self, b, acc, m):
        s, t = m; p, q = b.a[s], b.a[t]
        self._apply(acc, p, s, -1); self._apply(acc, p, t, 1)
        if q: self._apply(acc, q, t, -1)
        return b.push(m)

    def _pop(self, b, acc, m, q):
        b.pop(m, q); s, t = m; p = b.a[s]
        self._apply(acc, p, t, -1); self._apply(acc, p, s, 1)
        if q: self._apply(acc, q, t, 1)

    def quiescence(self, b, acc, alpha, beta, ply, left):
        if b.draw():
            return 0
        legal = b.legal()
        if not legal:
            return -MATE + ply
        static = b.side * self.net.red(b, acc)
        if left == 0:
            return static
        if not b.attacked(b.kings[b.side], -b.side, True):
            if static >= beta:
                return static
            alpha = max(alpha, static)
            legal = [m for m in legal if b.a[m[1]]]
        legal.sort(key=lambda m: VALUE[abs(b.a[m[1]])], reverse=True)
        for m in legal:
            q = self._push(b, acc, m)
            try:
                value = -self.quiescence(b, acc, -beta, -alpha, ply + 1, left - 1)
            finally:
                self._pop(b, acc, m, q)
            if value >= beta:
                return value
            alpha = max(alpha, value)
        return alpha

    def child(self, b):
        """b = child board. [static, q] from the PARENT side to move (as native_eval.Evaluator.child)."""
        acc = self.net.acc(b)
        static = b.side * self.net.red(b, acc)
        q = self.quiescence(b, acc, -10 ** 9, 10 ** 9, 1, 3)
        return -static, -q
