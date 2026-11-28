"""XNET (engine/native/xnet.h) on the Python side: blob format, quantisation, bit-exact reference eval, DLL build and
native-vs-Python verification.
Blob: b'XNET' + u16 H + u16 B + ft_w i16[1260][H] + ft_b i16[H] + out_w i16[B][2H] + out_b i32[B] (little endian).
python -B research/nnue/xnet.py build --width 128 [--buckets 1] [--out FILE] [--march native]
python -B research/nnue/xnet.py verify --width 128 [--blob FILE]     # random blob when no file is given; --out FILE checks that build
"""
import argparse
import ctypes as ct
import os
import random
import struct
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'engine'))
NATIVE = ROOT / 'engine/native'
QA, QB, SCALE = 255, 64, 400


def dll_path(width, buckets=1):
    return NATIVE / f'windows-x64-xtree-x{width}b{buckets}.dll'


def zig():
    """Zig 0.13: tools/zig-0.13 (`pip install ziglang==0.13.0 --target tools/zig-0.13`; tools/ is not in git), else the
    `ziglang` pip package of the running Python."""
    name = 'zig.exe' if os.name == 'nt' else 'zig'
    local = ROOT / 'tools/zig-0.13/ziglang' / name
    if local.exists(): return local
    try:
        import ziglang
        return Path(ziglang.__file__).resolve().parent / name
    except ImportError:
        raise SystemExit('Zig not found: python -m pip install ziglang==0.13.0')


def build(width, buckets=1, out=None, march='native'):
    """out: default engine/native/windows-x64-xtree-x{H}b{B}.dll (Windows only). -march=native binaries may not run on
    another CPU, so every machine builds its own copy (research/team_jobs builds into engine/native/local/)."""
    out = Path(out) if out else dll_path(width, buckets); out.parent.mkdir(parents=True, exist_ok=True)
    target = ['-target', 'x86_64-windows-gnu'] if os.name == 'nt' else ['-fPIC']
    cmd = [str(zig()), 'cc', '-O3', f'-march={march}', *target, '-shared',
           f'-DXNET_H={width}', f'-DXNET_B={buckets}', '-I', str(NATIVE), str(NATIVE / 'xtree.c'), '-o', str(out)]
    if os.name != 'nt': cmd.append('-lm')
    env = os.environ.copy(); cache = ROOT / 'research/search/build'
    env['ZIG_GLOBAL_CACHE_DIR'] = str(cache / 'zig-cache'); env['ZIG_LOCAL_CACHE_DIR'] = str(cache / 'zig-local')
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    print('built', out)
    return out


def struct_type(width, buckets):
    class XNet(ct.Structure):
        _fields_ = [('ft_w', ct.c_int16 * (1260 * width)), ('ft_b', ct.c_int16 * width),
                    ('out_w', ct.c_int16 * (buckets * 2 * width)), ('out_b', ct.c_int32 * buckets)]
    return XNet


def pack(ft_w, ft_b, out_w, out_b):
    """Integer arrays -> blob. ft_w (1260,H) ft_b (H,) out_w (B,2H) out_b (B,)."""
    h = ft_w.shape[1]; b = out_w.shape[0]
    for a, lo, hi in ((ft_w, -32768, 32767), (ft_b, -32768, 32767), (out_w, -32768, 32767)):
        assert a.min() >= lo and a.max() <= hi
    return (b'XNET' + struct.pack('<HH', h, b) + ft_w.astype('<i2').tobytes() + ft_b.astype('<i2').tobytes()
            + out_w.astype('<i2').tobytes() + out_b.astype('<i4').tobytes())


def unpack(blob):
    assert blob[:4] == b'XNET'; h, b = struct.unpack_from('<HH', blob, 4); o = 8
    ft_w = np.frombuffer(blob, '<i2', 1260 * h, o).reshape(1260, h).astype(np.int64); o += 2520 * h
    ft_b = np.frombuffer(blob, '<i2', h, o).astype(np.int64); o += 2 * h
    out_w = np.frombuffer(blob, '<i2', 2 * h * b, o).reshape(b, 2 * h).astype(np.int64); o += 4 * h * b
    out_b = np.frombuffer(blob, '<i4', b, o).astype(np.int64); o += 4 * b
    assert o == len(blob)
    return h, b, ft_w, ft_b, out_w, out_b


def quantize(ft_w, ft_b, out_w, out_b):
    """Float weights (net output in units of eval/SCALE, i.e. cp/400) -> blob. Weights must already be clipped
    (|ft_w|, |out_w| <= 1.98) so the int16 accumulator cannot overflow with <= 32 pieces."""
    q = lambda a, s: np.rint(np.asarray(a, np.float64) * s).astype(np.int64)
    return pack(q(ft_w, QA), q(ft_b, QA), q(out_w, QB), q(out_b, QA * QB))


def feature_ids(cells):
    """Our 90-cell board (Red positive) -> eval32_index ids for view 0 (Red) and view 1 (Black)."""
    ids = [[], []]
    for s, p in enumerate(cells):
        if not p: continue
        ids[0].append(((abs(p) - 1) + 7 * (p < 0)) * 90 + s)
        q = -p; t = (9 - s // 9) * 9 + s % 9
        ids[1].append(((abs(q) - 1) + 7 * (q < 0)) * 90 + t)
    return ids


def ctrunc_div(a, b):
    """C integer division (truncation toward zero) on Python ints."""
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b > 0) else -q


def bucket_of(cells):
    """Twin of xnet_bucket: total rooks >= 3 -> 4, plus min(knights + cannons, 7) // 2 (both sides)."""
    rooks = sum(1 for p in cells if abs(p) == 4); nc = sum(1 for p in cells if abs(p) in (2, 5))
    return (4 if rooks >= 3 else 0) + min(nc, 7) // 2


def reference_eval(model, cells, side, bucket=0):
    """Bit-exact Python twin of xnet_eval (side to move perspective)."""
    h, b, ft_w, ft_b, out_w, out_b = model
    acc = []
    for ids in feature_ids(cells):
        a = ft_b + ft_w[ids].sum(0); assert a.min() >= -32768 and a.max() <= 32767, 'int16 accumulator overflow'
        acc.append(a)
    us, them = (acc[0], acc[1]) if side > 0 else (acc[1], acc[0])
    sq = lambda a: np.clip(a, 0, QA) ** 2
    s = int((sq(us) * out_w[bucket, :h]).sum() + (sq(them) * out_w[bucket, h:]).sum())
    s = ctrunc_div(s, QA) + int(out_b[bucket])
    return ctrunc_div(s * SCALE, QA * QB)


def random_blob(width, buckets=1, seed=3160):
    rng = np.random.default_rng(seed)
    return quantize(rng.normal(0, .1, (1260, width)).clip(-1.98, 1.98), rng.normal(.3, .1, width),
                    rng.normal(0, .5, (buckets, 2 * width)).clip(-1.98, 1.98), rng.normal(0, .1, buckets))


def verify(width, blob, buckets=1, games=40, plies=120, seed=3160, dll=None):
    from board import Board
    model = unpack(blob); assert model[0] == width and model[1] == buckets
    lib = ct.CDLL(str(dll or dll_path(width, buckets))); I = ct.c_int
    lib.xnet_trace.argtypes = [ct.POINTER(ct.c_int8), I, ct.c_void_p, ct.POINTER(I), I, ct.POINTER(I)]; lib.xnet_trace.restype = I
    lib.xnet_static.argtypes = [ct.POINTER(ct.c_int8), I, ct.c_void_p, I]; lib.xnet_static.restype = I
    net = struct_type(width, buckets).from_buffer_copy(blob[8:]); ptr = ct.addressof(net)
    rng = random.Random(seed); checks = 0
    ev = lambda b: reference_eval(model, b.a, b.side, bucket_of(b.a) if buckets > 1 else 0)
    for g in range(games):
        b = Board(); start = (ct.c_int8 * 90)(*b.a); side = b.side; moves = []; want = [ev(b)]
        for _ in range(plies):
            legal = list(b.legal())
            if not legal or b.draw(): break
            m = rng.choice(legal); b.push(m); moves.append(m[0] * 90 + m[1]); want.append(ev(b))
            assert lib.xnet_static((ct.c_int8 * 90)(*b.a), b.side, ptr, -1) == want[-1]
        n = len(moves); out = (I * (2 * n + 1))()
        errors = lib.xnet_trace(start, side, ptr, (I * max(n, 1))(*moves), n, out)
        assert errors == 0, ('incremental accumulator differs from rebuild', g, errors)
        got = list(out)
        assert got[:n + 1] == want, ('native != python', g, [(i, x, y) for i, (x, y) in enumerate(zip(got, want)) if x != y][:5])
        assert got[n:] == want[::-1], ('pop path', g)
        checks += 2 * n + 1
    print(f'xnet verify width {width}: {checks} evaluations equal (push + pop), {games} random games', flush=True)
    return checks


def main():
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['build', 'verify'])
    p.add_argument('--width', type=int, default=128); p.add_argument('--buckets', type=int, default=1); p.add_argument('--blob', type=Path)
    p.add_argument('--out', type=Path); p.add_argument('--march', default='native')
    a = p.parse_args()
    if a.stage == 'build': return build(a.width, a.buckets, a.out, a.march)
    blob = a.blob.read_bytes() if a.blob else random_blob(a.width, a.buckets)
    verify(a.width, blob, a.buckets, dll=a.out)


if __name__ == '__main__':
    main()
