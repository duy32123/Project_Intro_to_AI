"""Learn from our own games (DAgger-style): play -> Pikafish labels -> shards for train_px0.py --extra.
  play   our bot (XNET blob + flags 24) vs Fairy-Stockfish skill 20 and vs itself, `go nodes N` for both sides.
         Openings: research/distill openings A + B, each followed by 0-4 random legal plies (seeded) for variety.
  label  every position reached (side to move not in check, game not over), deduplicated, searched by Pikafish
         (1 thread, `go depth D`, UCI_ShowWDL) -> score, W/D/L per mille, best move. Resumable (labels.jsonl).
  build  drop positions whose Pikafish best move is a capture (same rule as px0), encode like px0 shards:
         q = (W + D/2) / 1000 (side to move, same scale as px0 q), result = our game's result for the side to move.
         Game id % 10 == 0 -> validation. Output: DIR/extra/{train,val}_000.pt + DIR/extra/manifest.json
python -B research/nnue/dagger.py all --dir research/nnue/data/dagger/r1 --blob NET.bin [--games 3000 --nodes 20000 --depth 12]
The DLL for the blob's width must be in XTREE_DLL (research/team_jobs/run.py dagger does all of this).
"""
import argparse
import json
import os
import random
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT / 'engine', ROOT / 'research/search', HERE): sys.path.insert(0, str(p))
from board import Board, uci  # noqa: E402

PIKAFISH = ROOT / 'tools/pikafish-eval32' / ('Pikafish-Windows-x86-64-universal.exe' if os.name == 'nt' else
                                             'Pikafish-MacOS-universal' if sys.platform == 'darwin' else 'Pikafish-Linux-x86-64-universal')
RESULT = {'1-0': 1., '0-1': 0., '1/2-1/2': .5}


def openings():
    out = []
    for name in ('openings_A.json', 'openings_B.json'):
        out += [r['fen'] for r in json.loads((ROOT / 'research/distill/results' / name).read_text())['openings']]
    return out


def randomise(fen, rng):
    """Opening + 0-4 random legal plies; falls back to fewer plies if the result is already over."""
    for plies in range(rng.randint(0, 4), -1, -1):
        b = Board(fen)
        for _ in range(plies):
            legal = list(b.legal())
            if not legal: break
            b.push(rng.choice(legal))
        if len(list(b.legal())) >= 2 and not b.draw(): return b.fen()
    return fen


def play(d, blob, games, nodes, fairy_frac, jobs, seed=3160):
    from xmatch import game_go, side
    out = d / 'games'; out.mkdir(parents=True, exist_ok=True)
    _, ours, _ = side(f'X=24:{blob}'); _, fairy, _ = side('F20=fairy:20')
    commands = {'X': ours, 'X2': ours, 'F20': fairy}
    opens = openings(); lock = threading.Lock(); done = [0]; t0 = time.time()

    def one(i):
        path = out / f'game-{i:05d}.json'
        if path.exists(): return
        rng = random.Random(seed * 1_000_003 + i)
        fen = randomise(opens[i % len(opens)], rng)
        opp = 'F20' if rng.random() < fairy_frac else 'X2'
        red, black = ('X', opp) if i % 2 == 0 else (opp, 'X')
        r = game_go(commands, fen, red, black, f'go nodes {nodes}', 160); r['opponent'] = opp; r['id'] = i
        tmp = path.with_suffix('.tmp'); tmp.write_text(json.dumps(r)); tmp.replace(path)
        with lock:
            done[0] += 1
            if done[0] % 50 == 0: print(f'  played {done[0]} new games, {time.time() - t0:.0f}s', flush=True)
    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(one, range(games)))
    rows = [json.loads(p.read_text()) for p in sorted(out.glob('game-*.json'))[:games]]
    vs = [r for r in rows if r['opponent'] == 'F20']
    score = [RESULT[r['result']] if r['red'] == 'X' else 1 - RESULT[r['result']] for r in vs]
    info = dict(games=len(rows), vs_fairy20=len(vs), score_vs_fairy20=float(np.mean(score)) if score else None,
                selfplay=len(rows) - len(vs), mean_plies=float(np.mean([len(r['moves']) for r in rows])), nodes=nodes)
    print('play', json.dumps(info), flush=True)
    return info


def positions(d):
    seen = set(); out = []
    for p in sorted((d / 'games').glob('game-*.json')):
        r = json.loads(p.read_text()); b = Board(r['fen']); res = RESULT[r['result']]
        for k in range(len(r['moves']) + 1):
            if k: b.push({uci(m): m for m in b.legal()}[r['moves'][k - 1]])
            if b.draw() or not list(b.legal()) or b.attacked(b.kings[b.side], -b.side, True): continue
            fen = b.fen(); key = ' '.join(fen.split()[:2])
            if key in seen: continue
            seen.add(key); out.append(dict(fen=fen, game=r['id'], result=res if b.side > 0 else 1 - res))
    return out


class Pikafish:
    def __init__(self):
        self.p = subprocess.Popen([str(PIKAFISH)], cwd=PIKAFISH.parent, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, bufsize=1)
        for c in ('uci', 'setoption name Threads value 1', 'setoption name Hash value 16', 'setoption name UCI_ShowWDL value true'):
            self.send(c)
        self.wait('uciok'); self.send('isready'); self.wait('readyok')

    def send(self, s): self.p.stdin.write(s + '\n'); self.p.stdin.flush()

    def wait(self, prefix):
        lines = []
        while True:
            line = self.p.stdout.readline()
            if not line: raise RuntimeError('Pikafish exited: ' + ' | '.join(lines[-3:]))
            line = line.strip(); lines.append(line)
            if line.split(' ', 1)[0] == prefix: return lines

    def label(self, fen, depth):
        self.send('ucinewgame'); self.send('position fen ' + fen); self.send(f'go depth {depth}')
        lines = self.wait('bestmove'); info = [l for l in lines if l.startswith('info depth') and ' wdl ' in l][-1].split()
        w, dr, l = (int(x) for x in info[info.index('wdl') + 1:info.index('wdl') + 4])
        kind, val = info[info.index('score') + 1], int(info[info.index('score') + 2])
        return dict(best=lines[-1].split()[1], w=w, d=dr, l=l, cp=val if kind == 'cp' else None, mate=val if kind == 'mate' else None)

    def close(self):
        try: self.send('quit'); self.p.wait(2)
        except Exception: self.p.kill()


def label(d, depth, workers):
    rows = positions(d); path = d / 'labels.jsonl'
    done = {json.loads(l)['fen'] for l in path.read_text().splitlines()} if path.exists() else set()
    todo = [r for r in rows if r['fen'] not in done]
    print(f'label: {len(rows)} positions, {len(done)} already labelled, {len(todo)} to go, depth {depth}, {workers} workers', flush=True)
    local = threading.local(); engines = []; lock = threading.Lock(); t0 = time.time(); count = [0]

    def one(r):
        if not hasattr(local, 'e'): local.e = Pikafish(); engines.append(local.e)
        lab = local.e.label(r['fen'], depth)
        b = Board(r['fen'])
        if lab['best'] not in {uci(m) for m in b.legal()}: raise ValueError(f'illegal Pikafish move {lab["best"]} in {r["fen"]}')
        with lock:
            with open(path, 'a', encoding='utf8') as f: f.write(json.dumps(dict(r, **lab)) + '\n')
            count[0] += 1
            if count[0] % 5000 == 0: print(f'  labelled {count[0]}/{len(todo)}, {time.time() - t0:.0f}s', flush=True)
    try:
        with ThreadPoolExecutor(workers) as pool: list(pool.map(one, todo))
    finally:
        for e in engines: e.close()
    return len(rows)


def build(d):
    from encode import encode_board
    rows = [json.loads(l) for l in (d / 'labels.jsonl').read_text().splitlines()]
    keep = {'train': [], 'val': []}; captures = 0
    for r in rows:
        b = Board(r['fen']); to = r['best'][2:]; f, rank = ord(to[0]) - 97, int(to[1])
        if b.a[(9 - rank) * 9 + f]: captures += 1; continue
        ids, side, score, bucket = encode_board(b)
        cnt = lambda code: sum(1 for p in b.a if p == code)
        mat = (cnt(4 * side), cnt(-4 * side), cnt(2 * side) + cnt(5 * side), cnt(-2 * side) + cnt(-5 * side))
        keep['val' if r['game'] % 10 == 0 else 'train'].append((ids, side, bucket, mat, score, (r['w'] + r['d'] / 2) / 1000, r['result']))
    out = d / 'extra'; out.mkdir(exist_ok=True)
    for split, rs in keep.items():
        if not rs: continue
        torch.save(dict(ids=torch.from_numpy(np.stack([x[0] for x in rs])), side=torch.tensor([x[1] for x in rs], dtype=torch.int8),
                        bucket=torch.tensor([x[2] for x in rs], dtype=torch.int8), mat=torch.tensor([x[3] for x in rs], dtype=torch.int8),
                        score=torch.tensor([x[4] for x in rs], dtype=torch.int32), q=torch.tensor([x[5] for x in rs], dtype=torch.float32),
                        result=torch.tensor([x[6] for x in rs], dtype=torch.float32)), out / f'{split}_000.pt')
    q = np.array([x[5] for x in keep['train']]) if keep['train'] else np.zeros(1)
    m = dict(labelled=len(rows), dropped_capture_best=captures, train=len(keep['train']), val=len(keep['val']),
             q_mean=float(q.mean()), q_decisive_share=float(np.mean((q < .1) | (q > .9))))
    (out / 'manifest.json').write_text(json.dumps(m, indent=2)); print('build', json.dumps(m), flush=True)
    return m


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('stage', choices=['play', 'label', 'build', 'all']); p.add_argument('--dir', type=Path, required=True)
    p.add_argument('--blob', type=Path); p.add_argument('--games', type=int, default=3000); p.add_argument('--nodes', type=int, default=20000)
    p.add_argument('--fairy-frac', type=float, default=0.6); p.add_argument('--depth', type=int, default=12)
    p.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 4) - 2))
    a = p.parse_args(); a.dir.mkdir(parents=True, exist_ok=True); info = {}
    if a.stage in ('play', 'all'):
        assert a.blob, '--blob needed to play'; info['play'] = play(a.dir, a.blob.resolve(), a.games, a.nodes, a.fairy_frac, a.workers)
    if a.stage in ('label', 'all'): info['positions'] = label(a.dir, a.depth, a.workers)
    if a.stage in ('build', 'all'): info['build'] = build(a.dir)
    if info:
        old = json.loads((a.dir / 'summary.json').read_text()) if (a.dir / 'summary.json').exists() else {}
        old.update(info, depth=a.depth); (a.dir / 'summary.json').write_text(json.dumps(old, indent=2))


if __name__ == '__main__':
    main()
