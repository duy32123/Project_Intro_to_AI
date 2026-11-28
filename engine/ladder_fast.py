"""Optional native board backend. Search, evaluator and training remain project code."""
import ctypes as ct
import os, platform, subprocess
from pathlib import Path
from board import Board
DIR=Path(__file__).resolve().parent/'native'
_lib=None

def library():
    global _lib
    if _lib is not None: return _lib
    machine=platform.machine().lower()
    suffix='.dll' if os.name=='nt' else '.so'
    arch='x64' if machine in ('amd64','x86_64') else machine
    binary=DIR/(platform.system().lower()+'-'+arch+suffix)
    if not binary.exists():
        tmp=binary.with_name(binary.name+str(os.getpid())+'.tmp')
        subprocess.run(['cc','-O3','-shared','-fPIC',str(DIR/'movegen.c'),'-o',str(tmp)],check=True)
        tmp.replace(binary)
    lib=ct.CDLL(str(binary)); ptr=ct.POINTER(ct.c_int8)
    lib.attacked.argtypes=[ptr,ct.c_int,ct.c_int,ct.c_int]
    lib.legal.argtypes=[ptr,ct.c_int,ct.c_int,ct.c_int,ct.POINTER(ct.c_int16)]
    lib.attacked.restype=lib.legal.restype=ct.c_int
    _lib=lib;return lib

class FastBoard(Board):
    def __init__(self,*args):
        super().__init__(*args)
        self.a=(ct.c_int8*90)(*self.a)
        self.buffer=(ct.c_int16*8100)()
        self.lib=library()
    def attacked(self,t,by,king_target=False):
        return bool(self.lib.attacked(self.a,t,by,king_target))
    def legal(self,first=False):
        n=self.lib.legal(self.a,self.side,self.kings[self.side],first,self.buffer)
        return [divmod(encoded,90) for encoded in self.buffer[:n]]
