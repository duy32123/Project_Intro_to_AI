"""Terminal entry point. All heavy work is explicit and resumable."""
import argparse
import datetime
import importlib.util
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from common import ROOT,OUT,digest,dump


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['doctor','audit','data','train','native','arena','offline','report','all'])
    p.add_argument('--engine',type=Path);p.add_argument('--net',type=Path);p.add_argument('--zig',type=Path)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--arena-out',type=Path,default=ROOT/'runs/eval32-native')
    a=p.parse_args()
    if a.workers<1:p.error('workers must be positive')
    os.chdir(ROOT);OUT.mkdir(parents=True,exist_ok=True);logs=OUT/'logs';logs.mkdir(exist_ok=True)
    session=datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    log_path=logs/(session+'-'+a.stage+'.log')
    progress_path=OUT/'progress.json'
    state=json.loads(progress_path.read_text()) if progress_path.exists() else {'completed_commands':[]}
    state.update(stage=a.stage,pid=os.getpid(),status='running',log=str(log_path),platform=platform.platform(),python=sys.version)
    dump(progress_path,state)
    with log_path.open('a',encoding='utf8',buffering=1) as log:
        def say(value):
            print(value,flush=True);log.write(str(value)+'\n')
        def command(script,*args,env=None):
            cmd=[sys.executable,'-B','-u',str(script),*map(str,args)]
            say('RUN '+subprocess.list2cmdline(cmd));state['current_command']=cmd;dump(progress_path,state)
            child_env=os.environ.copy();child_env['PYTHONUTF8']='1';child_env['OMP_NUM_THREADS']='1';child_env['MKL_NUM_THREADS']='1';child_env['OPENBLAS_NUM_THREADS']='1'
            child_env.pop('XQLAB_EVAL32_VERIFY',None)
            if env:child_env.update(env)
            # Child inherits this console: Ctrl+C reaches it too; its cache/epoch/
            # game checkpoint survives. Output is streamed and appended to disk.
            proc=subprocess.Popen(cmd,cwd=ROOT,env=child_env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                  text=True,encoding='utf8',errors='replace',bufsize=1)
            try:
                for line in proc.stdout:say(line.rstrip('\n'))
                rc=proc.wait()
            except KeyboardInterrupt:
                try:proc.wait(timeout=4)
                except subprocess.TimeoutExpired:proc.terminate();proc.wait()
                raise
            if rc:raise RuntimeError(f'Command exited with {rc}; see {log_path}')
            state['completed_commands'].append(dict(command=cmd,time=datetime.datetime.now().isoformat()))
            dump(progress_path,state)
        def script(name,*args,**kwargs):command(ROOT/'research/eval32'/name,*args,**kwargs)
        def doctor():
            packages={name:bool(importlib.util.find_spec(name)) for name in ('numpy','torch','scipy')}
            say(dict(workspace=str(ROOT),platform=platform.platform(),packages=packages))
            if not all(packages.values()):raise RuntimeError('Install: python -m pip install -r research/requirements.txt')
            if platform.system()!='Windows':say('This local build/run was validated on Windows x64; other platforms need their own verification.')
            if platform.machine().lower() not in ('amd64','x86_64'):raise RuntimeError('This package targets x64')
            dump(OUT/'source_version.json',dict(git=False,baseline_manifest=str(ROOT/'research/eval32/baseline_manifest.json'),
                 sources={str(path.relative_to(ROOT)):digest(path) for path in list(ROOT.glob('*.py'))+
                          list((ROOT/'engine/native').glob('*.c'))+list((ROOT/'engine/native').glob('*.h'))+
                          list((ROOT/'research/eval32').glob('*.py'))},
                 platform=platform.platform(),python=sys.version,seeds=[3160,3161,3162]))
        def audit():
            if not (OUT/'arena_positions.json').exists() or not (OUT/'pilot_reproduction.json').exists():script('audit.py')
            else:say('Using saved pilot reproduction and legacy arena audit')
            script('data.py','manifests')
        def data():
            engine=a.engine or ROOT/'tools/pikafish-eval32/Pikafish-Windows-x86-64-universal.exe'
            net=a.net or ROOT/'tools/pikafish-eval32/pikafish.nnue'
            if not engine.exists() or not net.exists():
                if a.engine or a.net:raise FileNotFoundError('Custom teacher executable or NNUE missing')
                script('download_teacher.py')
            for group in ('old-training','old-test','arena','holdout'):
                script('data.py','label','--set',group,'--engine',engine,'--net',net,'--workers',a.workers)
        def train():
            script('train_legacy_clean.py')
            script('train_matched.py')
        def native():
            for checked in (False,True):
                spec=OUT/('build_checked.json' if checked else 'build.json')
                valid=False
                if spec.exists():
                    saved=json.loads(spec.read_text())
                    binary=Path(saved['command'][-1])
                    valid=binary.exists() and digest(binary)==saved['binary_sha256'] and all(digest(ROOT/f)==sha for f,sha in saved['sources'].items())
                if not valid:script('build.py',*(['--zig',a.zig] if a.zig else []),*(['--checked'] if checked else []))
            script('test_contracts.py')
            script('verify32.py')
            script('verify32.py',env={'XQLAB_EVAL32_VERIFY':'1'})
            script('clock_smoke.py')
            script('verify32.py','--bench')
        def arena():
            metadata=ROOT/'research/eval32/selected/metadata.json'
            if not metadata.exists() or 'selection_validation' not in json.loads(metadata.read_text()):
                raise RuntimeError('Final model not frozen; run train stage first')
            smoke=OUT/'clock_smoke.json';valid=False
            if smoke.exists():
                saved=json.loads(smoke.read_text())
                valid=saved.get('network_sha256')==digest(ROOT/'research/eval32/selected/student32.bin') and all(
                    digest(ROOT/name)==sha for name,sha in saved.get('sources',{}).items()) and bool(saved.get('sources'))
            if not valid:script('clock_smoke.py')
            command(ROOT/'engine/ladder_match.py','--bots','N','N-scale','N+32','--skills',
                    '--matchups','N:N-scale','N:N+32','--pairs','50','--base','10','--inc','0.1',
                    '--jobs','1','--limit','160','--openings',OUT/'new_openings.json','--out',a.arena_out)
        def offline():script('offline.py')
        def report():script('report.py','--arena-out',a.arena_out)
        handlers=dict(doctor=doctor,audit=audit,data=data,train=train,native=native,arena=arena,offline=offline,report=report)
        try:
            doctor()
            order=['audit','data','train','native','offline','arena','report'] if a.stage=='all' else ([] if a.stage=='doctor' else [a.stage])
            for stage in order:
                state['stage']=stage;dump(progress_path,state);say('STAGE '+stage);handlers[stage]()
                if stage!='report':report()
            if not order:report()
            state.update(status='complete',current_command=None);dump(progress_path,state)
            say('DONE. Report: '+str(OUT/'report.html'))
        except KeyboardInterrupt:
            state['status']='interrupted';dump(progress_path,state)
            say('Interrupted. Repeat the same command to resume cached labels, epochs and completed games.');raise SystemExit(130)
        except BaseException as error:
            state.update(status='failed',error=str(error));dump(progress_path,state);say('FAILED: '+str(error));raise

if __name__=='__main__':main()
