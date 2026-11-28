"""Native tree64 (and tree32 as control) static eval == Python netw.Net on random game lines; incremental accumulator
== rebuild at every push and pop (eval32_trace). python -B research/distill/verify_w64.py"""
import ctypes as ct
import random
from dcommon import ROOT, OUT, Board, dump, log
from netw import Net
from board import PST
import ladder_tree32 as t32

PST_C = (ct.c_int * 1350)(*[PST.get((p, s), 0) for p in range(-7, 8) for s in range(90)])


def check(dll, struct, blob, games=60, plies=120, seed=3160):
    width = int(blob[5:8]); stride = 2 * width + 2
    lib = ct.CDLL(str(ROOT / 'engine/native' / dll)); I = ct.c_int
    lib.eval32_trace.argtypes = [ct.POINTER(ct.c_int8), I, I, ct.POINTER(I), ct.POINTER(struct), ct.POINTER(I), I, ct.POINTER(I)]
    lib.eval32_trace.restype = I
    net = struct.from_buffer_copy(blob[8:]); py = Net(blob); rng = random.Random(seed); checks = 0
    for g in range(games):
        b = Board(); start = (ct.c_int8 * 90)(*b.a); side, score = b.side, b.score; moves = []; want = []
        want.append(b.side * py.red(b))
        for _ in range(plies):
            legal = list(b.legal())
            if not legal or b.draw(): break
            m = rng.choice(legal); b.push(m); moves.append(m[0] * 90 + m[1]); want.append(b.side * py.red(b))
        n = len(moves); out = (I * (stride * (2 * n + 1)))()
        errors = lib.eval32_trace(start, side, score, PST_C, ct.byref(net), (I * max(n, 1))(*moves), n, out)
        assert errors == 0, (dll, g, errors)
        got = [out[stride * k + stride - 1] for k in range(2 * n + 1)]
        assert got[:n + 1] == want, (dll, g, [(i, a, c) for i, (a, c) in enumerate(zip(got, want)) if a != c][:5])
        assert got[n:] == want[::-1], (dll, g, 'pop path')
        checks += 2 * n + 1
    return checks


def main():
    sel = OUT / 'selected'
    res = dict(tree64_cellD=check('windows-x64-tree64.dll', t32.Network64, (sel / 'cellD.bin').read_bytes()),
               tree64_cellB=check('windows-x64-tree64.dll', t32.Network64, (sel / 'cellB.bin').read_bytes(), seed=3161),
               tree32_cellE=check('windows-x64-tree32.dll', t32.Network, (sel / 'cellE.bin').read_bytes()))
    dump(OUT / 'verify_w64.json', dict(passed=True, checks=res,
         rule='native static_eval == side * netw.Net.red at every push and pop; incremental acc == rebuild'))
    log(f'verify_w64 passed: {res}')


if __name__ == '__main__':
    main()
