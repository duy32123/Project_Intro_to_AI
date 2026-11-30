"""Two jobs for a teammate's (faster) machine. Read research/team_jobs/README.md first.
    python -B research/team_jobs/run.py check                 # environment, cores, disk; nothing is changed
    python -B research/team_jobs/run.py setup                 # Zig, build engine/native/local/, bit-exact + bench checks
    python -B research/team_jobs/run.py sprt --jobs N         # job 1: SPRT LMR-no-PV (flags 88) vs null+LMR (flags 24), net E
    python -B research/team_jobs/run.py download              # px0 data.bin from Kaggle (11.1 GB, resumable)
    python -B research/team_jobs/run.py convert [--workers N] # job 2: px0 -> training shards (needs the download)
    python -B research/team_jobs/run.py all --jobs N          # setup, sprt (download runs beside it), then convert
    python -B research/team_jobs/run.py big --jobs N          # job 3 (second teammate): px0 -> 4 nets -> screen -> SPRT
    python -B research/team_jobs/run.py dagger --jobs N       # job 4: play + Pikafish labels -> fine-tune -> SPRT vs best net
    python -B research/team_jobs/run.py search --jobs N       # job 5: SPRT check extension, RFP, aspiration, time management
    python -B research/team_jobs/run.py flagtest --jobs N     # job 6: one SPRT between two flag sets (default RFP on 1048); --cand-margin M tunes RFP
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


def elo(x):
    return f'{x:+.0f}' if abs(x) != float('inf') else ('+inf' if x > 0 else '-inf')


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
    try:
        import torch
        if torch.cuda.is_available():
            say(f'ok   GPU {torch.cuda.get_device_name(0)}, {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB (job 3 trains on it)')
        else: say('--   no CUDA GPU visible to PyTorch: job 3 would train on the CPU (many hours). See README, job 3')
    except ImportError: pass
    if not NET_E.exists() or sha256(NET_E) != NET_E_SHA: say(f'!! {NET_E.relative_to(ROOT)} missing or changed'); ok = False
    else: say('ok   net E (cellE_v2.bin) matches')
    free = shutil.disk_usage(ROOT).free / 1e9
    have = (PX0 / 'data.bin').stat().st_size / 1e9 if (PX0 / 'data.bin').exists() else 0
    need = 11.2 - have + 5.5
    say(f'{"ok  " if free > need else "!!  "} disk free {free:.0f} GB (job 2 needs ~{need:.0f} GB more: data.bin 11.1 GB + shards ~5.1 GB)')
    say(f'     clock jobs: use the number of PHYSICAL performance cores (xmatch allows at most {(os.cpu_count() or 2) // 2} here)')
    say('     Intel 12th-14th gen / Core Ultra: count only P-cores (e.g. i7-13700H = 6, i9-13900HX = 8)')
    return ok


BUILD_INPUTS = ('engine/native/xtree.c', 'engine/native/movegen.c', 'engine/native/xmovegen.h', 'engine/native/eval32.h', 'engine/native/xnet.h',
                'research/nnue/xnet.py')


def build_local(log):
    """Build LOCAL unless it already exists from the same sources. Zig output is not byte-reproducible, so a needless
    rebuild changes the DLL hash and an interrupted SPRT (xmatch config check) could no longer continue."""
    stamp = LOCAL.parent / (LOCAL.name + '.stamp.json')
    want = dict(sources={s: sha256(ROOT / s) for s in BUILD_INPUTS}, platform=platform.platform(), machine=platform.machine())
    if LOCAL.exists() and stamp.exists():
        have = json.loads(stamp.read_text())
        if {k: have.get(k) for k in want} == want and have.get('binary_sha256') == sha256(LOCAL):
            say(f'{LOCAL.relative_to(ROOT)} is up to date (same sources): not rebuilt'); return
    run([PY, '-B', 'research/nnue/xnet.py', 'build', '--width', '128', '--out', LOCAL], log)
    stamp.write_text(json.dumps(dict(want, binary_sha256=sha256(LOCAL)), indent=2))


def setup(args=None, dest=None, log='setup.log'):
    """dest: folder for this machine's setup.json (default results/). Job stages pass their own results folder so the
    shared results/setup.json from another teammate is never overwritten."""
    dest = Path(dest) if dest else RESULTS
    if not check(): sys.exit('fix the items marked !! first')
    sys.path.insert(0, str(ROOT / 'research/nnue'))
    import xnet
    try: z = xnet.zig()
    except SystemExit: z = None
    if not z or not Path(z).exists():
        run([PY, '-m', 'pip', 'install', 'ziglang==0.13.0', '--target', str(ROOT / 'tools/zig-0.13')], log)
    build_local(log)
    run([PY, '-B', 'research/nnue/xnet.py', 'verify', '--width', '128', '--out', LOCAL], log)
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
    dest.mkdir(parents=True, exist_ok=True)
    (dest / 'setup.json').write_text(json.dumps(dict(
        platform=platform.platform(), processor=platform.processor(), logical_cpus=os.cpu_count(), python=platform.python_version(),
        binary=str(LOCAL.relative_to(ROOT)), binary_sha256=sha256(LOCAL), bench=got,
        bench_nps={k: round(REFERENCE['bench'][k]['nodes'] / float(v['seconds'])) for k, v in got.items()},
        finished=time.strftime('%Y-%m-%d %H:%M:%S')), indent=2))
    say(f'setup done -> {os.path.relpath(dest / "setup.json", ROOT)}')


def sprt(args):
    if not LOCAL.exists(): sys.exit('run `setup` first')
    env = dict(os.environ, XTREE_DLL=str(LOCAL))
    run([PY, '-B', 'research/search/xmatch.py', '--cand', f'NOPV=88:{NET_E}', '--base', f'NL=24:{NET_E}',
         '--clock', '10', '0.1', '--openings', 'AB', '--jobs', str(args.jobs), '--sprt', '0', '10', '--out', SPRT_OUT], 'sprt.log', env)
    RESULTS.mkdir(exist_ok=True); shutil.copy(ROOT / SPRT_OUT / 'summary.json', RESULTS / 'sprt_summary.json')
    s = json.loads((RESULTS / 'sprt_summary.json').read_text())
    say(f"SPRT: {s['W']}/{s['D']}/{s['L']}, {elo(s['delta_elo'])} Elo [{', '.join(map(elo, s['delta_elo_bootstrap_95']))}], {s['sprt']['verdict']}")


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


# ---------------------------------------------------------------- job 3: big px0 experiment (second teammate)
# Four nets on all px0 shards, one seed each, last epoch exported. Screening: each vs E + flags 24 at 10+0.1 on the first
# SCREEN_PAIRS opening pairs; the best screening score goes to a full SPRT [0, 10] against E + flags 24.
CANDIDATES = [   # name, width, buckets, lambda (weight of the game result in the target)
    ('x128b1_l50', 128, 1, 0.5),
    ('x128b8_l50', 128, 8, 0.5),
    ('x128b8_l25', 128, 8, 0.25),
    ('x256b8_l50', 256, 8, 0.5),
]
EPOCHS = 10
SCREEN_PAIRS = 30


def dll_for(width, buckets):
    return ROOT / 'engine/native/local' / (f'xtree-x{width}b{buckets}' + ('.dll' if os.name == 'nt' else '.so'))


def big(args):
    import torch
    if not torch.cuda.is_available() and not args.allow_cpu:
        sys.exit('No CUDA GPU visible to PyTorch. Install the CUDA build (README, job 3) or pass --allow-cpu (very slow).')
    dry = args.dry_run is not None   # pipeline test: given shard dir, 50k positions, 1 epoch, 1-2 pairs at 2000 nodes
    px0 = Path(args.dry_run).resolve() if dry else PX0; tag = 'dry-' if dry else ''; big_dir = RESULTS / ('big-dry' if dry else 'big')
    limit = (['--nodes', '2000'] if dry else ['--clock', '10', '0.1'])
    if not dry: setup(dest=big_dir, log='big.log')
    if not sorted(px0.glob('train_*.pt')):
        download(); convert(args)
    big_dir.mkdir(parents=True, exist_ok=True); summary = dict(candidates={}, epochs=EPOCHS, screen_pairs=SCREEN_PAIRS, dry_run=dry)
    for name, width, buckets, lam in CANDIDATES:
        dll = dll_for(width, buckets)
        if not dll.exists():
            run([PY, '-B', 'research/nnue/xnet.py', 'build', '--width', str(width), '--buckets', str(buckets), '--out', dll], 'big.log')
        res = ROOT / 'research/nnue/runs' / (tag + name) / 'result.json'
        if not res.exists():
            run([PY, '-B', 'research/nnue/train_px0.py', '--name', tag + name, '--source', 'px0', '--px0', px0, '--lam', str(lam),
                 '--width', str(width), '--buckets', str(buckets), '--epochs', '1' if dry else str(EPOCHS), '--verify-dll', dll]
                + (['--positions', '50000'] if dry else []), f'{tag}train_{name}.log')
        r = json.loads(res.read_text()); shutil.copy(res, big_dir / f'train_{name}.json')
        shutil.copy(res.parent / 'net.bin', big_dir / f'{name}.bin')
        summary['candidates'][name] = dict(width=width, buckets=buckets, lam=lam, train=r['final'], quantisation=r['quantisation'])
    say('all nets trained; screening against E + flags 24')
    for name, width, buckets, lam in CANDIDATES:
        out = f'runs/{tag}big-screen-{name}'
        run([PY, '-B', 'research/search/xmatch.py', '--cand', f'{name}=24:{big_dir / (name + ".bin")}', '--base', f'E24=24:{NET_E}',
             *limit, '--openings', 'AB', '--pairs', str(1 if dry else SCREEN_PAIRS), '--jobs', str(args.jobs), '--out', out],
            f'{tag}big.log', dict(os.environ, XTREE_DLL=str(dll_for(width, buckets))))
        sm = json.loads((ROOT / out / 'summary.json').read_text())
        summary['candidates'][name]['screen'] = {k: sm[k] for k in ('W', 'D', 'L', 'score', 'delta_elo', 'delta_elo_bootstrap_95', 'search')}
        say(f"screen {name}: {sm['W']}/{sm['D']}/{sm['L']} score {sm['score']:.3f} ({elo(sm['delta_elo'])} Elo)")
        (big_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
    best = max(CANDIDATES, key=lambda c: summary['candidates'][c[0]]['screen']['score'])
    name, width, buckets, lam = best; summary['selected'] = name
    say(f'best screening score: {name}; full SPRT against E + flags 24')
    out = f'runs/{tag}sprt-{name}-vs-E24'
    run([PY, '-B', 'research/search/xmatch.py', '--cand', f'{name}=24:{big_dir / (name + ".bin")}', '--base', f'E24=24:{NET_E}',
         *limit, '--openings', 'AB', '--jobs', str(args.jobs), '--sprt', '0', '10', '--out', out] + (['--pairs', '2', '--min-pairs', '1'] if dry else []),
        f'{tag}big.log', dict(os.environ, XTREE_DLL=str(dll_for(width, buckets))))
    sm = json.loads((ROOT / out / 'summary.json').read_text()); summary['sprt'] = sm
    (big_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
    say(f"SPRT {name} vs E24: {sm['W']}/{sm['D']}/{sm['L']}, {elo(sm['delta_elo'])} Elo "
        f"[{', '.join(map(elo, sm['delta_elo_bootstrap_95']))}], {sm['sprt']['verdict']}")
    say(f'JOB 3 DONE. Send back: {big_dir.relative_to(ROOT)}/, research/team_jobs/logs/, runs/{tag}big-screen-*/, {out}/')


# ---------------------------------------------------------------- job 4: learn from our own games (DAgger-style)
# Base = the best net so far. Play it against Fairy 20 and itself, label every reached position with Pikafish
# (WDL at depth 12), then fine-tune the base on px0 + those positions. A control net gets the same fine-tune without the
# new positions, so a gain can be attributed. Both are SPRT-tested against the base at 10+0.1.
BASE_NET = ROOT / 'research/team_jobs/results/big/x128b1_l50.bin'


def dagger(args):
    import torch
    dry = args.dry_run is not None
    if not torch.cuda.is_available() and not args.allow_cpu:
        sys.exit('No CUDA GPU visible to PyTorch. Install the CUDA build (README, job 3) or pass --allow-cpu (slow).')
    if not BASE_NET.exists(): sys.exit(f'{BASE_NET.relative_to(ROOT)} missing: git pull (job 3 results)')
    px0 = Path(args.dry_run).resolve() if dry else PX0; tag = 'dry-' if dry else ''; rnd = args.round
    work = ROOT / 'research/nnue/data/dagger' / f'{tag}r{rnd}'; res_dir = RESULTS / f'{tag}dagger-r{rnd}'
    res_dir.mkdir(parents=True, exist_ok=True)
    if not dry: setup(dest=res_dir, log='dagger.log')
    dll = dll_for(128, 1)
    if not dll.exists(): run([PY, '-B', 'research/nnue/xnet.py', 'build', '--width', '128', '--out', dll], 'dagger.log')
    env = dict(os.environ, XTREE_DLL=str(dll))
    if not sorted(px0.glob('train_*.pt')):
        download(); convert(args)
    games, nodes, depth = (6, 2000, 6) if dry else (args.games, args.nodes, args.depth)
    run([PY, '-B', 'research/nnue/dagger.py', 'all', '--dir', work, '--blob', BASE_NET, '--games', str(games), '--nodes', str(nodes),
         '--depth', str(depth)] + (['--workers', str(args.workers)] if args.workers else []), f'{tag}dagger.log', env)
    summary = dict(base=str(BASE_NET.relative_to(ROOT)), round=rnd, data=json.loads((work / 'summary.json').read_text()))
    nets = [(f'{tag}dg{rnd}', ['--extra', str(work / 'extra'), '--extra-frac', str(args.extra_frac)])]
    if not args.no_control: nets.append((f'{tag}dg{rnd}_ctrl', []))
    common = ['--source', 'px0', '--px0', str(px0), '--init-blob', str(BASE_NET), '--width', '128', '--buckets', '1',
              '--lam', '0.5', '--lr', str(args.lr), '--positions', '50000' if dry else str(args.positions),
              '--epochs', '1' if dry else str(args.epochs), '--verify-dll', str(dll)]
    for name, extra in nets:
        res = ROOT / 'research/nnue/runs' / name / 'result.json'
        if not res.exists(): run([PY, '-B', 'research/nnue/train_px0.py', '--name', name] + common + extra, f'{tag}dagger.log')
        r = json.loads(res.read_text()); shutil.copy(res.parent / 'net.bin', res_dir / f'{name}.bin'); shutil.copy(res, res_dir / f'train_{name}.json')
        summary[name] = dict(train=r['final'], quantisation=r['quantisation'])
    limit = ['--nodes', '2000', '--pairs', '2', '--min-pairs', '1'] if dry else ['--clock', '10', '0.1']
    for name, _ in nets:
        out = f'runs/{tag}sprt-{name}-vs-x128b1'
        run([PY, '-B', 'research/search/xmatch.py', '--cand', f'{name}=24:{res_dir / (name + ".bin")}', '--base', f'X128=24:{BASE_NET}',
             *limit, '--openings', 'AB', '--jobs', str(args.jobs), '--sprt', '0', '10', '--out', out], f'{tag}dagger.log', env)
        sm = json.loads((ROOT / out / 'summary.json').read_text()); summary[name]['sprt'] = sm
        (res_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
        say(f"SPRT {name} vs x128b1_l50: {sm['W']}/{sm['D']}/{sm['L']}, {elo(sm['delta_elo'])} Elo "
            f"[{', '.join(map(elo, sm['delta_elo_bootstrap_95']))}], {sm['sprt']['verdict']}")
    (res_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
    say(f'JOB 4 DONE. Results: {res_dir.relative_to(ROOT)}/ and runs/{tag}sprt-{tag}dg{rnd}*-vs-x128b1/')


# ---------------------------------------------------------------- job 5: search package (one flag at a time)
# Every candidate = flags 24 (null + LMR) plus one new flag, same net (x128b1_l50), SPRT [0, 10] against flags 24.
# Flags that pass are then combined and the combination gets its own SPRT against flags 24.
SEARCH_CANDIDATES = [('checkext', 128), ('rfp', 256), ('asp', 512), ('tm', 1024)]


def search_pkg(args):
    dry = args.dry_run; tag = 'dry-' if dry else ''; res_dir = RESULTS / f'{tag}search'; res_dir.mkdir(parents=True, exist_ok=True)
    if not BASE_NET.exists(): sys.exit(f'{BASE_NET.relative_to(ROOT)} missing: git pull')
    if not dry: setup(dest=res_dir, log='search.log')
    dll = dll_for(128, 1)
    if dry and not dll.exists(): run([PY, '-B', 'research/nnue/xnet.py', 'build', '--width', '128', '--out', dll], 'search.log')
    env = dict(os.environ, XTREE_DLL=str(dll))
    limit = ['--nodes', '3000', '--pairs', '2', '--min-pairs', '1'] if dry else ['--clock', '10', '0.1']
    only = set(args.only.split(',')) if args.only else None
    summary = json.loads((res_dir / 'summary.json').read_text()) if (res_dir / 'summary.json').exists() else {}

    def sprt(name, flags):
        out = f'runs/{tag}sprt-{name}-vs-f24'
        run([PY, '-B', 'research/search/xmatch.py', '--cand', f'{name}={flags}:{BASE_NET}', '--base', f'F24=24:{BASE_NET}',
             *limit, '--openings', 'AB', '--jobs', str(args.jobs), '--sprt', '0', '10', '--out', out], f'{tag}search.log', env)
        sm = json.loads((ROOT / out / 'summary.json').read_text())
        summary[name] = dict(flags=flags, W=sm['W'], D=sm['D'], L=sm['L'], score=sm['score'], delta_elo=sm['delta_elo'],
                             delta_elo_95=sm['delta_elo_bootstrap_95'], sprt=sm['sprt']['verdict'], search=sm['search'])
        (res_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
        say(f"SPRT {name} (flags {flags}) vs flags 24: {sm['W']}/{sm['D']}/{sm['L']}, {elo(sm['delta_elo'])} Elo "
            f"[{', '.join(map(elo, sm['delta_elo_bootstrap_95']))}], {sm['sprt']['verdict']}")
        return sm['sprt']['verdict'].startswith('H1')
    passed = []
    for name, bit in SEARCH_CANDIDATES:
        if only and name not in only: continue
        if sprt(name, 24 | bit): passed.append(bit)
    if len(passed) >= 2 and not args.no_combo:
        combo = 24
        for bit in passed: combo |= bit
        sprt('combo', combo)
    say(f'JOB 5 DONE. Results: {res_dir.relative_to(ROOT)}/summary.json and runs/{tag}sprt-*-vs-f24/')


# ---------------------------------------------------------------- one SPRT between two flag sets (same best net)
# Default use (job 6): RFP on top of the new baseline, flags 1304 (= 1048 + 256) vs 1048 (null + LMR + time management),
# openings A + B + C (up to 500 pairs = 1000 games) so a gain of ~10-15 Elo can still reach a verdict.
def flagtest(args):
    dry = args.dry_run; tag = 'dry-' if dry else ''; res_dir = RESULTS / f'{tag}flagtest'; res_dir.mkdir(parents=True, exist_ok=True)
    if not BASE_NET.exists(): sys.exit(f'{BASE_NET.relative_to(ROOT)} missing: git pull')
    if not dry: setup(dest=res_dir, log='flagtest.log')
    dll = dll_for(128, 1)
    if not dll.exists(): run([PY, '-B', 'research/nnue/xnet.py', 'build', '--width', '128', '--out', dll], 'flagtest.log')
    env = dict(os.environ, XTREE_DLL=str(dll))
    cm = f'@{args.cand_margin}' if args.cand_margin is not None else ''; bm = f'@{args.base_margin}' if args.base_margin is not None else ''
    label = lambda f, m: f'f{f}' + (f'm{m[1:]}' if m else '')
    name = args.name or f'{label(args.cand, cm)}-vs-{label(args.base, bm)}'; out = f'runs/{tag}sprt-{name}'
    limit = ['--nodes', '3000', '--pairs', '2', '--min-pairs', '1'] if dry else ['--clock', '10', '0.1', '--pairs', str(args.pairs)]
    run([PY, '-B', 'research/search/xmatch.py', '--cand', f'C{label(args.cand, cm)[1:]}={args.cand}{cm}:{BASE_NET}',
         '--base', f'B{label(args.base, bm)[1:]}={args.base}{bm}:{BASE_NET}',
         *limit, '--openings', args.openings, '--jobs', str(args.jobs), '--sprt', '0', '10', '--out', out], f'{tag}flagtest.log', env)
    sm = json.loads((ROOT / out / 'summary.json').read_text()); shutil.copy(ROOT / out / 'summary.json', res_dir / f'{name}.json')
    say(f"SPRT flags {args.cand}{cm} vs {args.base}{bm}: {sm['W']}/{sm['D']}/{sm['L']} over {sm['pairs']} pairs, {elo(sm['delta_elo'])} Elo "
        f"[{', '.join(map(elo, sm['delta_elo_bootstrap_95']))}], {sm['sprt']['verdict']}")
    say(f'DONE. Results: {out}/summary.json and {res_dir.relative_to(ROOT)}/{name}.json')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='stage', required=True)
    sub.add_parser('check'); sub.add_parser('setup'); sub.add_parser('download')
    s = sub.add_parser('sprt'); s.add_argument('--jobs', type=int, required=True)
    c = sub.add_parser('convert'); c.add_argument('--workers', type=int); c.add_argument('--force', action='store_true')
    a = sub.add_parser('all'); a.add_argument('--jobs', type=int, required=True); a.add_argument('--workers', type=int)
    a.add_argument('--sequential', action='store_true', help='download only after the SPRT')
    t = sub.add_parser('flagtest'); t.add_argument('--jobs', type=int, required=True)
    t.add_argument('--cand', type=int, default=1304, help='candidate flags (default 1304 = 24 + RFP 256 + TM 1024)')
    t.add_argument('--base', type=int, default=1048, help='baseline flags (default 1048 = 24 + TM 1024)')
    t.add_argument('--cand-margin', type=int, help='candidate RFP margin per depth (default 120 compiled in)')
    t.add_argument('--base-margin', type=int, help='baseline RFP margin per depth (default 120 compiled in)')
    t.add_argument('--name', help='output name (default f<cand>[m<margin>]-vs-f<base>[m<margin>])'); t.add_argument('--openings', default='ABC', choices=['AB', 'ABC'])
    t.add_argument('--pairs', type=int, default=500); t.add_argument('--dry-run', action='store_true')
    q = sub.add_parser('search'); q.add_argument('--jobs', type=int, required=True)
    q.add_argument('--only', help='comma list of candidates to test (checkext,rfp,asp,tm); default all')
    q.add_argument('--no-combo', action='store_true', help='skip the combined SPRT'); q.add_argument('--dry-run', action='store_true')
    g = sub.add_parser('dagger'); g.add_argument('--jobs', type=int, required=True); g.add_argument('--workers', type=int)
    g.add_argument('--round', type=int, default=1); g.add_argument('--games', type=int, default=3000)
    g.add_argument('--nodes', type=int, default=20000); g.add_argument('--depth', type=int, default=12)
    g.add_argument('--positions', type=int, default=4_000_000, help='px0 positions in the fine-tune')
    g.add_argument('--epochs', type=int, default=2); g.add_argument('--lr', type=float, default=2e-4)
    g.add_argument('--extra-frac', type=float, default=0.1); g.add_argument('--no-control', action='store_true')
    g.add_argument('--dry-run', metavar='SHARD_DIR'); g.add_argument('--allow-cpu', action='store_true')
    b = sub.add_parser('big'); b.add_argument('--jobs', type=int, required=True); b.add_argument('--workers', type=int)
    b.add_argument('--dry-run', metavar='SHARD_DIR', help='pipeline test on a small shard directory (no clock games)')
    b.add_argument('--allow-cpu', action='store_true', help='train on the CPU when no CUDA GPU is visible (many hours)')
    args = p.parse_args()
    {'check': lambda a: check() or sys.exit(1), 'setup': setup, 'sprt': sprt, 'download': download, 'convert': convert,
     'all': all_jobs, 'big': big, 'dagger': dagger, 'search': search_pkg, 'flagtest': flagtest}[args.stage](args)


if __name__ == '__main__':
    main()
