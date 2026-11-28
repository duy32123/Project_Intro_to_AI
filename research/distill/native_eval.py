"""Static + full-window quiescence child scores for any XQLAB032 blob, via the frozen diagnostic DLL.
Reuses research/eval32/diagnosis_n32/native/diagnose.dll (identical search/q to the demo DLL)."""
import ctypes as ct
import numpy as np
from scipy.stats import kendalltau
from dcommon import ROOT, DIAG, Board, uci
import ladder_tree32 as original32
from board import PST, Z, TURN

_lib = None


def lib():
    global _lib
    if _lib is None:
        I = ct.c_int; U = ct.c_uint64; P = ct.POINTER
        _lib = ct.CDLL(str(DIAG / 'native/diagnose.dll'))
        _lib.diagnose_child.argtypes = [P(ct.c_int8), I, I, I, U, U, P(U), P(I), P(U), I, I, P(original32.Network),
                                        ct.c_double, P(I), P(U)]
        _lib.diagnose_child.restype = I
    return _lib


PST_C = (ct.c_int * 1350)(*[PST.get((p, s), 0) for p in range(-7, 8) for s in range(90)])
Z_C = (ct.c_uint64 * 1350)(*[Z.get((p, s), 0) for p in range(-7, 8) for s in range(90)])


class Evaluator:
    """mode 0 = N handwritten; mode 2 = 5/8 N + residual of blob (lambda=1)."""
    def __init__(self, blob=None):
        self.mode = 0 if blob is None else 2
        self.net = None
        if blob is not None:
            assert len(blob) == 40428 and blob[:8] == b'XQLAB032'
            self.net = original32.Network.from_buffer_copy(blob[8:])
        self._dummy = original32.Network()

    def child(self, b):
        """b is the child board (after the parent move). Returns [static, q] from PARENT side to move."""
        out = (ct.c_int * 2)(); nodes = ct.c_uint64(); prior = list(b.count.elements())
        rc = lib().diagnose_child((ct.c_int8 * 90)(*b.a), b.side, b.score, b.ply, b.key, TURN, Z_C, PST_C,
                                  (ct.c_uint64 * len(prior))(*prior), len(prior), self.mode,
                                  ct.byref(self.net if self.net is not None else self._dummy), 1.0, out, ct.byref(nodes))
        assert rc == 0, rc
        return -out[0], -out[1]


def move_metrics(y, x):
    chosen = x == x.max(); tau = kendalltau(x, y, variant='b').statistic
    return dict(top1=float(np.mean(y[chosen] == y.max())), tau=float(tau) if np.isfinite(tau) else None,
                regret=float(y.max() - np.mean(y[chosen])))


def score_parents(evaluator, parents):
    """Per-parent metrics (static and q). Parents with any mate child are skipped, as in the diagnosis."""
    rows = []
    for r in parents:
        if any(c['teacher'] is None for c in r['children']) or len(r['children']) < 2:
            continue
        b = Board(r['fen']); legal = {uci(m): m for m in b.legal()}; vals = []
        for c in r['children']:
            m = legal[c['move']]; q = b.push(m); vals.append(evaluator.child(b)); b.pop(m, q)
        y = np.array([c['teacher'] for c in r['children']]); v = np.array(vals)
        rows.append(dict(id=r['id'], group=r['group'], static=move_metrics(y, v[:, 0]), q=move_metrics(y, v[:, 1])))
    return rows


def summarize(rows):
    out = dict(parents=len(rows))
    for level in ('static', 'q'):
        for k in ('top1', 'tau', 'regret'):
            vals = [r[level][k] for r in rows if r[level][k] is not None]
            out[f'{level}_{k}'] = float(np.mean(vals))
    return out
