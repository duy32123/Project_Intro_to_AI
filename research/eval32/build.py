"""Build only the experimental DLL, preserving the shipped baseline DLL."""
import argparse
import os
import subprocess
import sys
from pathlib import Path
from common import ROOT,OUT,digest,dump


def main():
    p=argparse.ArgumentParser();p.add_argument('--zig',type=Path)
    p.add_argument('--checked',action='store_true')
    a=p.parse_args()
    if os.name=='nt':
        zig=a.zig or ROOT/'tools/zig-0.13/ziglang/zig.exe'
        if not zig.is_file():
            import importlib.util
            package=importlib.util.find_spec('ziglang')
            if package:zig=Path(package.origin).parent/'zig.exe'
        command=[str(zig.resolve()),'cc','-O3','-target','x86_64-windows-gnu','-shared',
                 str(ROOT/'engine/native/tree_eval32.c'),'-o',str(ROOT/'engine/native/windows-x64-tree32.dll')]
    else:
        command=['cc','-O3','-shared','-fPIC',str(ROOT/'engine/native/tree_eval32.c'),'-lm','-o',str(ROOT/'engine/native/linux-x64-tree32.so')]
    if a.checked:
        command.insert(2,'-DEVAL32_VERIFY_ACC')
        command[-1]=command[-1].replace('-tree32.','-tree32-check.')
    env=os.environ.copy()
    env['ZIG_GLOBAL_CACHE_DIR']=str(OUT/'zig-cache')
    env['ZIG_LOCAL_CACHE_DIR']=str(OUT/'zig-local-cache')
    subprocess.run(command,cwd=ROOT,env=env,check=True)
    dump(OUT/('build_checked.json' if a.checked else 'build.json'),dict(command=command,binary_sha256=digest(command[-1]),
         sources={name:digest(ROOT/name) for name in ('engine/native/tree.c','engine/native/tree_eval32.c','engine/native/eval32.h','engine/native/movegen.c')}))
    print(command[-1],flush=True)

if __name__=='__main__':main()
