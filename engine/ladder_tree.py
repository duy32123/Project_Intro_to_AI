"""Python UCI front end for our C search. Evaluation and Zobrist keys are shared."""
import ctypes as ct
import os,platform,time,subprocess
from board import PST,Z,TURN,uci
from ladder_fast import DIR
Cancel=ct.CFUNCTYPE(ct.c_int)
lib=None
ordering_table=None

def tree_lib():
    global lib
    if lib is None:
        arch=platform.machine().lower()
        if arch in ('amd64','x86_64'): arch='x64'
        binary=DIR/(platform.system().lower()+'-'+arch+'-tree'+('.dll' if os.name=='nt' else '.so'))
        if not binary.exists():
            tmp=binary.with_name(binary.name+str(os.getpid())+'.tmp')
            subprocess.run(['cc','-O3','-shared','-fPIC',str(DIR/'tree.c'),'-o',str(tmp)],check=True);tmp.replace(binary)
        lib=ct.CDLL(str(binary)); I=ct.c_int; U=ct.c_uint64;ptr=ct.POINTER
        lib.bestmove.argtypes=[ptr(ct.c_int8),I,I,I,I,I,U,U,ptr(U),ptr(I),ptr(U),I,I,I,I,ptr(ct.c_double),Cancel,ptr(I),ptr(U)]
        lib.bestmove.restype=I
    return lib

class NativeSearch:
    def __init__(self,variant,weights,stop_event,lazy):
        self.stop=stop_event
        self.play_mode=False
    def run(self,b,depth,seconds=None):
        I=ct.c_int;U=ct.c_uint64
        pst=(I*1350)(*[PST.get((p,s),0) for p in range(-7,8) for s in range(90)])
        z=(U*1350)(*[Z.get((p,s),0) for p in range(-7,8) for s in range(90)])
        prior=list(b.count.elements());history=(U*len(prior))(*prior)
        cells=(ct.c_int8*90)(*b.a);out=(I*3)();nodes=U()
        shared=tree_lib()
        start=time.monotonic()
        end=start+seconds if seconds else float('inf')
        cancel=Cancel(lambda:int(self.stop.is_set() or time.monotonic()>=end))
        rc=shared.bestmove(cells,b.side,b.kings[1],b.kings[-1],b.score,b.ply,b.key,TURN,z,pst,
                           history,len(prior),min(depth,80),int(self.play_mode),1,ordering_table,cancel,out,ct.byref(nodes))
        if rc: raise RuntimeError('Native search could not initialize')
        move=uci(divmod(out[0],90)) if out[0]>=0 else None
        return dict(move=move,score=out[1],depth=out[2],nodes=nodes.value,seconds=time.monotonic()-start)
