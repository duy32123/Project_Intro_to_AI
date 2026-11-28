"""Two jobs for a teammate's (faster) machine. Read research/team_jobs/README.md first.
    python -B research/team_jobs/run.py check                 # environment, cores, disk; nothing is changed
    python -B research/team_jobs/run.py setup                 # Zig, build engine/native/local/, bit-exact + bench checks
    python -B research/team_jobs/run.py sprt --jobs N         # job 1: SPRT LMR-no-PV (flags 88) vs null+LMR (flags 24), net E
    python -B research/team_jobs/run.py download              # px0 data.bin from Kaggle (11.1 GB, resumable)
    python -B research/team_jobs/run.py convert [--workers N] # job 2: px0 -> training shards (needs the download)
    python -B research/team_jobs/run.py all --jobs N          # setup, sprt (download runs beside it), then convert
Every step can be re-run: the SPRT continues from saved games, the download from the partial file.
Results to send back go to research/team_jobs/results/ and runs/sprt-E-nopv-vs-nullLMR/ (both small, for git).
"""
import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PY = sys.executable
RESULTS = HERE / 'results'; LOGS = HERE / 'logs'
NET_E = ROOT / 'research/distill/results/selected/cellE_v2.bin'
NET_E_SHA = 'a07bd8c1ad5f01b259c06dc60406045edce1a0e63ad362b0913e47127d304bc3'
LOCAL = ROOT / 'engine/native/local' / ('xtree-x128b1.dll' if os.name == 'nt' else 'xtree-x128b1.so')
SPRT_OUT = 'runs/sprt-E-nopv-vs-nullLMR'
PX0 = ROOT / 'research/nnue/data/px0'
REFERENCE = json.loads((HERE / 'reference.json').read_text(encoding='utf8'))


def say(msg): print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def run(cmd, log, env=None, check=True):
    """Run a command, echo its output and keep a copy in logs/<log>."""
    LOGS.mkdir(exist_ok=True)
    say('$ ' + ' '.join(str(c) for c in cmd))
    with open(LOGS / log, 'a', encoding='utf8') as f:
        f.write(f'\n=== {time.strftime("%Y-%m-%d %H:%M:%S")} {" ".join(map(str, cmd))}\n')
        p = subprocess.Popen([str(c) for c in cmd], cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding='utf8', errors='replace', bufsize=1)
        for line in p.stdout:
            sys.stdout.write(line); f.write(line); f.flush()
        p.wait()
    if check and p.returncode: sys.exit(f'FAILED (exit {p.returncode}): see research/team_jobs/logs/{log}')
    return p.returncode


def sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''): h.update(chunk)
    return h.hexdigest()


def check(args=None):
    ok = True
    say(f'Python {platform.python_version()} on {platform.platform()}, {os.cpu_count()} logical CPUs')
    if sys.version_info < (3, 10): say('!! Python 3.10+ needed (tested on 3.11)'); ok = False
    for mod, why in (('numpy', 'everything'), ('torch', 'job 2 (convert) only; the CPU build is enough')):
        try: __import__(mod); say(f'ok   {mod}')
        except ImportError: say(f'!!   {mod} missing ({why}): see README step 1'); ok = ok and mod != 'numpy'
    if not NET_E.exists() or sha256(NET_E) != NET_E_SHA: say(f'!! {NET_E.relative_to(ROOT)} missing or changed'); ok = False
    else: say('ok   net E (cellE_v2.bin) matches')
    free = shutil.disk_usage(ROOT).free / 1e9
    have = (PX0 / 'data.bin').stat().st_size / 1e9 if (PX0 / 'data.bin').exists() else 0
    need = 11.2 - have + 5.5
    say(f'{"ok  " if free > need else "!!  "} disk free {free:.0f} GB (job 2 needs ~{need:.0f} GB more: data.bin 11.1 GB + shards ~5.1 GB)')
    say(f'     clock jobs: use the number of PHYSICAL performance cores (xmatch allows at most {(os.cpu_count() or 2) // 2} here)')
    say('     Intel 12th-14th gen / Core Ultra: count only P-cores (e.g. i7-13700H = 6, i9-13900HX = 8)')
    return ok


def setup(args=None):
    if not check(): sys.exit('fix the items marked !! first')
    sys.path.insert(0, str(ROOT / 'research/nnue'))
    import xnet
    try: z = xnet.zig()
    except SystemExit: z = None
    if not z or not Path(z).exists():
        run([PY, '-m', 'pip', 'install', 'ziglang==0.13.0', '--target', str(ROOT / 'tools/zig-0.13')], 'setup.log')
    run([PY, '-B', 'research/nnue/xnet.py', 'build', '--width', '128', '--out', LOCAL], 'setup.log')
    run([PY, '-B', 'research/nnue/xnet.py', 'verify', '--width', '128', '--out', LOCAL], 'setup.log')
    env = dict(os.environ, XTREE_DLL=str(LOCAL)); got = {}
    for flags in (24, 88):
        out = subprocess.run([PY, '-B', 'research/search/bench.py', 'run', '--flags', str(flags), '--depth', '7', '--student', str(NET_E)],
                             cwd=ROOT, env=env, capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1]
        say(out); f = dict(kv.split('=') for kv in out.split() if '=' in kv); got[str(flags)] = f
        want = REFERENCE['bench'][str(flags)]
        if (f['signature'], int(f['nodes'])) != (want['signature'], want['nodes']):
            sys.exit(f'!! bench flags={flags}: signature {f["signature"]} nodes {f["nodes"]}, expected {want["signature"]} '
                     f'{want["nodes"]}. The build searches differently from the reference machine; do not run the SPRT, report this.')
    say('bench signatures match the reference machine (same search, node for node)')
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / 'setup.json').write_text(json.dumps(dict(
        platform=platform.platform(), processor=platform.processor(), logical_cpus=os.cpu_count(), python=platform.python_version(),
        binary=str(LOCAL.relative_to(ROOT)), binary_sha256=sha256(LOCAL), bench=got,
        bench_nps={k: round(REFERENCE['bench'][k]['nodes'] / float(v['seconds'])) for k, v in got.items()},
        finished=time.strftime('%Y-%m-%d %H:%M:%S')), indent=2))
    say('setup done -> research/team_jobs/results/setup.json')


def sprt(args):
    if not LOCAL.exists(): sys.exit('run `setup` first')
    env = dict(os.environ, XTREE_DLL=str(LOCAL))
    run([PY, '-B', 'research/search/xmatch.py', '--cand', f'NOPV=88:{NET_E}', '--base', f'NL=24:{NET_E}',
         '--clock', '10', '0.1', '--openings', 'AB', '--jobs', str(args.jobs), '--sprt', '0', '10', '--out', SPRT_OUT], 'sprt.log', env)
    RESULTS.mkdir(exist_ok=True); shutil.copy(ROOT / SPRT_OUT / 'summary.json', RESULTS / 'sprt_summary.json')
    s = json.loads((RESULTS / 'sprt_summary.json').read_text())
    say(f"SPRT: {s['W']}/{s['D']}/{s['L']}, {s['delta_elo']:+.0f} Elo {[round(x) for x in s['delta_elo_bootstrap_95']]}, {s['sprt']['verdict']}")


def download(args=None):
    run([PY, '-B', 'research/nnue/download_px0.py'], 'download.log')


def convert(args):
    if not (PX0 / 'data.bin').exists(): sys.exit('run `download` first')
    cmd = [PY, '-B', 'research/nnue/convert_px0.py'] + (['--workers', str(args.workers)] if args.workers else [])
    if getattr(args, 'force', False): cmd.append('--force')
    run(cmd, 'convert.log')
    RESULTS.mkdir(exist_ok=True); shutil.copy(PX0 / 'manifest.json', RESULTS / 'px0_manifest.json')
    m = json.loads((PX0 / 'manifest.json').read_text())
    say(f"convert: {m['games']} games -> train {m['train_positions']} ({m['train_shards']} shards), val {m['val_positions']}, "
        f"{m['seconds'] / 60:.0f} min -> research/team_jobs/results/px0_manifest.json")


def all_jobs(args):
    setup()
    dl = None
    if not args.sequential:   # the download is network-bound; it barely touches the CPU the clock games need
        dl = threading.Thread(target=lambda: run([PY, '-B', 'research/nnue/download_px0.py'], 'download.log', check=False), daemon=True)
        dl.start()
    sprt(args)
    if dl: say('waiting for the download to finish'); dl.join()
    download()   # no-op when complete; resumes otherwise
    convert(args)
    say('ALL DONE. Send back: research/team_jobs/results/, research/team_jobs/logs/, ' + SPRT_OUT + '/ (see README step 6)')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='stage', required=True)
    sub.add_parser('check'); sub.add_parser('setup'); sub.add_parser('download')
    s = sub.add_parser('sprt'); s.add_argument('--jobs', type=int, required=True)
    c = sub.add_parser('convert'); c.add_argument('--workers', type=int); c.add_argument('--force', action='store_true')
    a = sub.add_parser('all'); a.add_argument('--jobs', type=int, required=True); a.add_argument('--workers', type=int)
    a.add_argument('--sequential', action='store_true', help='download only after the SPRT')
    args = p.parse_args()
    {'check': lambda a: check() or sys.exit(1), 'setup': setup, 'sprt': sprt, 'download': download, 'convert': convert,
     'all': all_jobs}[args.stage](args)


if __name__ == '__main__':
    main()
