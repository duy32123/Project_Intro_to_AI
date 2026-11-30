"""Python front end + build for engine/native/xtree.c (experimental search; demo DLLs untouched).
python -B research/search/xtree.py build
"""
import ctypes as ct
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'engine'))
from board import PST, Z, TURN, uci  # noqa: E402
from ladder_tree import Cancel  # noqa: E402
from ladder_tree32 import Network  # noqa: E402

HERE = Path(__file__).resolve().parent
SOURCE = ROOT / 'engine/native/xtree.c'
BINARY = ROOT / 'engine/native' / ('windows-x64-xtree.dll' if os.name == 'nt' else 'linux-x64-xtree.so')
if os.environ.get('XTREE_DLL'): BINARY = Path(os.environ['XTREE_DLL']).resolve()   # dev build beside a loaded DLL
FLAGS = dict(keep_tt=1, tt_scores=2, tt_deeper=4, null=8, lmr=16, lmr_soft=32, lmr_nopv=64, checkext=128, rfp=256, asp=512, tm=1024, checkext_pv=2048, checkext_deep=4096, lmp=8192, futility=16384, qsee=32768)   # flags=0 is the locked N search. 1 = N1a (needs Keep); 2|4 = N1b
_lib = None
PST_C = (ct.c_int * 1350)(*[PST.get((p, s), 0) for p in range(-7, 8) for s in range(90)])
Z_C = (ct.c_uint64 * 1350)(*[Z.get((p, s), 0) for p in range(-7, 8) for s in range(90)])


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build():
    if os.name == 'nt':
        cmd = [str(ROOT / 'tools/zig-0.13/ziglang/zig.exe'), 'cc', '-O3', '-target', 'x86_64-windows-gnu', '-shared',
               '-I', str(ROOT / 'engine/native'), str(SOURCE), '-o', str(BINARY)]
    else:
        cmd = ['cc', '-O3', '-shared', '-fPIC', '-I', str(ROOT / 'engine/native'), str(SOURCE), '-lm', '-o', str(BINARY)]
    env = os.environ.copy(); env['ZIG_GLOBAL_CACHE_DIR'] = str(HERE / 'build/zig-cache'); env['ZIG_LOCAL_CACHE_DIR'] = str(HERE / 'build/zig-local')
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    (HERE / 'build').mkdir(exist_ok=True)
    (HERE / 'build/build.json').write_text(json.dumps(dict(command=cmd, source_sha256=digest(SOURCE), binary_sha256=digest(BINARY),
        includes={n: digest(ROOT / 'engine/native' / n) for n in ('movegen.c', 'xmovegen.h', 'eval32.h')}), indent=2))
    print('built', BINARY, digest(BINARY)[:12])


def lib():
    global _lib
    if _lib is None:
        I = ct.c_int; U = ct.c_uint64; P = ct.POINTER
        _lib = ct.CDLL(str(BINARY))
        _lib.xsearch.argtypes = [P(ct.c_int8), I, I, I, I, I, U, U, P(U), P(I), P(U), I, I, I, I, P(ct.c_double), Cancel,
                                 P(I), P(U), I, ct.c_void_p, U, I, ct.c_void_p]
        _lib.xsearch.restype = I
        _lib.xkeep_new.restype = ct.c_void_p; _lib.xkeep_new.argtypes = []
        _lib.xkeep_clear.restype = None; _lib.xkeep_clear.argtypes = [ct.c_void_p]
        _lib.xkeep_free.restype = None; _lib.xkeep_free.argtypes = [ct.c_void_p]
        if hasattr(_lib, 'xset_rfp_margin'): _lib.xset_rfp_margin.restype = None; _lib.xset_rfp_margin.argtypes = [I]
    return _lib


def set_rfp_margin(margin):
    """XF_RFP margin per depth for this process (default RFP_MARGIN = 120 in xtree.c)."""
    if not hasattr(lib(), 'xset_rfp_margin'): raise RuntimeError(f'{BINARY} predates xset_rfp_margin: rebuild it')
    lib().xset_rfp_margin(int(margin))


class Keep:
    """Transposition table owned by one player for one game (XF_KEEP_TT). clear() on every new game."""
    def __init__(self):
        self.handle = lib().xkeep_new()
        if not self.handle: raise MemoryError('xkeep_new')

    def clear(self): lib().xkeep_clear(self.handle)

    def __del__(self):
        if getattr(self, 'handle', None) and _lib is not None: _lib.xkeep_free(self.handle); self.handle = None


class XSearch:
    """evaluator: 0 = N handwritten, 2 = 5/8 N + student residual (XQLAB032 blob), 3 = XNET NNUE (XNET blob; the DLL
    must be built for the blob's width, research/nnue/xnet.py). flags: feature bitmask."""
    def __init__(self, evaluator=0, blob=None, flags=0, stop_event=None, keep=None):
        self.evaluator = evaluator; self.flags = flags; self.stop = stop_event; self.play_mode = True
        if flags & FLAGS['keep_tt'] and keep is None: keep = Keep()   # fresh table: identical to flags=0 on one search
        self.keep = keep
        if evaluator == 3:
            sys.path.insert(0, str(ROOT / 'research/nnue')); import xnet
            h, nb = xnet.unpack(blob)[:2]; self.net = xnet.struct_type(h, nb).from_buffer_copy(blob[8:])
        else:
            self.net = Network.from_buffer_copy(blob[8:]) if blob else None
        assert (evaluator >= 2) == (blob is not None)

    def run(self, b, depth=64, seconds=None, nodes=0, soft=None):
        """seconds = hard limit. soft (with flags & tm): after this many seconds no new iteration starts."""
        prior = list(b.count.elements()); history = (ct.c_uint64 * len(prior))(*prior)
        out = (ct.c_int * 3)(); count = ct.c_uint64(); start = time.monotonic()
        end = start + seconds if seconds else float('inf')
        soft_end = start + soft if soft else float('inf')
        def check():
            now = time.monotonic()
            if (self.stop is not None and self.stop.is_set()) or now >= end: return 1
            return 2 if now >= soft_end else 0
        cancel = Cancel(check)
        rc = lib().xsearch((ct.c_int8 * 90)(*b.a), b.side, b.kings[1], b.kings[-1], b.score, b.ply, b.key, TURN, Z_C, PST_C,
                           history, len(prior), min(depth, 80), int(self.play_mode), 1, None, cancel, out, ct.byref(count),
                           self.evaluator, ct.addressof(self.net) if self.net else None, nodes, self.flags,
                           self.keep.handle if self.keep and self.flags & FLAGS['keep_tt'] else None)
        if rc: raise RuntimeError('xsearch init failed ' + str(rc))
        return dict(move=uci(divmod(out[0], 90)) if out[0] >= 0 else None, score=out[1], depth=out[2],
                    nodes=count.value, seconds=time.monotonic() - start)


if __name__ == '__main__':
    if sys.argv[1:2] == ['build']: build()
