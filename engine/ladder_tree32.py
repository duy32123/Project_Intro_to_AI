"""Two new static evaluators on the unchanged native N search algorithm."""
import ctypes as ct
import os
import platform
import time
from pathlib import Path
from board import PST,Z,TURN,uci
from ladder_tree import Cancel

ENGINE=Path(__file__).resolve().parent
ROOT=ENGINE.parent
DEFAULT_STUDENT=ROOT/'research/eval32/selected/student32.bin'
lib=None
evaluator='N-scale'
student_path=DEFAULT_STUDENT
network=None
width=32   # 64 = XQLAB064 blob on the generated tree64 DLL (research/distill/build_w64.py)


class Network(ct.Structure):
    _fields_=[('embedding',ct.c_int8*(1260*32)),('bias',ct.c_int16*32),
              ('head',ct.c_int8*32),('scale',ct.c_float)]


class Network64(ct.Structure):
    _fields_=[('embedding',ct.c_int8*(1260*64)),('bias',ct.c_int16*64),
              ('head',ct.c_int8*64),('scale',ct.c_float)]


def configure(mode, path=DEFAULT_STUDENT):
    global evaluator,student_path,network,width
    if mode not in ('N','N-scale','N+32'):raise ValueError(mode)
    evaluator=mode;student_path=Path(path)
    if mode=='N+32':
        import math
        raw=student_path.read_bytes()
        if len(raw)==40428 and raw[:8]==b'XQLAB032':width=32;network=Network.from_buffer_copy(raw[8:])
        elif len(raw)==80844 and raw[:8]==b'XQLAB064':width=64;network=Network64.from_buffer_copy(raw[8:])
        else:raise ValueError('Invalid student32/64 blob')
        if not math.isfinite(network.scale) or network.scale<=0:raise ValueError('Invalid scale')
    else:network=None


def tree_lib():
    global lib
    if lib is None:
        arch=platform.machine().lower()
        if arch in ('amd64','x86_64'):arch='x64'
        suffix='-tree32-check' if os.environ.get('XQLAB_EVAL32_VERIFY')=='1' else '-tree32'
        if width==64:suffix='-tree64'
        binary=ENGINE/'native'/(platform.system().lower()+'-'+arch+suffix+('.dll' if os.name=='nt' else '.so'))
        if not binary.is_file():raise FileNotFoundError(f'Build native first: {binary}')
        lib=ct.CDLL(str(binary));I=ct.c_int;U=ct.c_uint64;ptr=ct.POINTER
        lib.bestmove_eval32.argtypes=[ptr(ct.c_int8),I,I,I,I,I,U,U,ptr(U),ptr(I),ptr(U),I,I,I,I,
                                     ptr(ct.c_double),Cancel,ptr(I),ptr(U),I,ptr(Network64 if width==64 else Network)]
        lib.bestmove_eval32.restype=I
    return lib


class NativeSearch32:
    def __init__(self,variant,weights,stop_event,lazy):
        self.stop=stop_event;self.play_mode=False

    def run(self,b,depth,seconds=None):
        I=ct.c_int;U=ct.c_uint64
        pst=(I*1350)(*[PST.get((p,s),0) for p in range(-7,8) for s in range(90)])
        z=(U*1350)(*[Z.get((p,s),0) for p in range(-7,8) for s in range(90)])
        prior=list(b.count.elements());history=(U*len(prior))(*prior)
        cells=(ct.c_int8*90)(*b.a);out=(I*3)();nodes=U()
        shared=tree_lib()
        start=time.monotonic();end=start+seconds if seconds else float('inf')
        cancel=Cancel(lambda:int(self.stop.is_set() or time.monotonic()>=end))
        rc=shared.bestmove_eval32(cells,b.side,b.kings[1],b.kings[-1],b.score,b.ply,b.key,TURN,z,pst,
             history,len(prior),min(depth,80),int(self.play_mode),1,None,cancel,out,ct.byref(nodes),
             ('N','N-scale','N+32').index(evaluator),ct.byref(network) if network else None)
        if rc:raise RuntimeError('Native eval32 initialization failed: '+str(rc))
        return dict(move=uci(divmod(out[0],90)) if out[0]>=0 else None,score=out[1],depth=out[2],
                    nodes=nodes.value,seconds=time.monotonic()-start)
