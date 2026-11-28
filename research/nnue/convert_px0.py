"""Convert px0 data.bin (tar of per-game gzip chunks) into training shards for research/nnue.
Filters (bullet's example filter, adapted): record index >= 16 in the game, side to move not in check,
px0's best move is not a capture. Every 50th game (by chunk number) goes to validation.
Per kept position:
  ids     int16 [2, 32]  palace-king features (encode.encode_board), pad 11340
  side    int8           +1 Red to move, -1 Black
  bucket  int8           3*advisors + elephants of the side to move (kept for comparison)
  mat     int8 [4]       side-to-move rooks, opponent rooks, stm knights+cannons, opp knights+cannons
  score   int32          handwritten N score (Red), for residual variants
  q       float32        px0 search expectation for the side to move, (best_q + 1) / 2 in [0, 1]
  result  float32        game result for the side to move, (result_q + 1) / 2
python -B research/nnue/convert_px0.py [--data FILE] [--out DIR] [--workers N] [--limit-games N] [--force]
Writes DIR/{train,val}_NNN.pt and DIR/manifest.json (counts, filters, timing). Refuses to mix with existing shards.
"""
import argparse
import gzip
import hashlib
import json
import os
import platform
import sys
import tarfile
import time
import zlib
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
DATA = HERE / 'data/px0'
SHARD = 2_000_000                  # positions per shard (exact; the last shard of each split is smaller)
EXPECTED_BYTES = 11_115_786_240   # data.bin as downloaded from Kaggle pikacat/px0data on 2026-11-28


FIELDS = (('ids', np.int16), ('side', np.int8), ('bucket', np.int8), ('mat', np.int8), ('score', np.int32),
          ('q', np.float32), ('result', np.float32))


def game(args):
    """One game chunk -> (name, dict of numpy arrays or None). Arrays, not row tuples: cheap to send back to the parent."""
    name, blob = args
    import px0
    from encode import encode_board
    from board import Board
    try: raw = gzip.decompress(blob)
    except (OSError, EOFError, zlib.error): return name, None
    out = []
    for i, rec in enumerate(px0.records(raw)):
        if i < 16: continue
        d = px0.decode(rec); b = Board(d['fen'])
        if b.attacked(b.kings[b.side], -b.side, True): continue
        to = d['best'][2:]; f, r = ord(to[0]) - 97, int(to[1])
        if b.a[(9 - r) * 9 + f]: continue                    # best move captures
        ids, side, score, bucket = encode_board(b)
        cnt = lambda code: sum(1 for p in b.a if p == code)
        mat = (cnt(4 * side), cnt(-4 * side), cnt(2 * side) + cnt(5 * side), cnt(-2 * side) + cnt(-5 * side))
        out.append((ids, side, bucket, mat, score, (d['best_q'] + 1) / 2, (d['result_q'] + 1) / 2))
    if not out: return name, None
    return name, {k: np.array([x[j] for x in out], dtype=t) for j, (k, t) in enumerate(FIELDS)}


class Sink:
    """Collects per-game arrays and writes shards of exactly SHARD positions (the last one smaller)."""
    def __init__(self, tag, out):
        self.tag, self.out, self.parts, self.size, self.n, self.total = tag, out, [], 0, 0, 0

    def add(self, arrays):
        if arrays is None: return
        k = len(arrays['side']); self.total += k
        while k:
            take = min(k, SHARD - self.size)
            self.parts.append({f: v[:take] for f, v in arrays.items()}); self.size += take
            arrays = {f: v[take:] for f, v in arrays.items()}; k -= take
            if self.size == SHARD: self.flush()

    def flush(self):
        if not self.parts: return
        torch.save({f: torch.from_numpy(np.concatenate([p[f] for p in self.parts])) for f, _ in FIELDS},
                   self.out / f'{self.tag}_{self.n:03d}.pt')
        self.n += 1; self.parts = []; self.size = 0


def main():
    p = argparse.ArgumentParser(); p.add_argument('--limit-games', type=int, default=0)
    p.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 4) - 2))
    p.add_argument('--data', type=Path, default=DATA / 'data.bin'); p.add_argument('--out', type=Path, default=DATA)
    p.add_argument('--force', action='store_true', help='delete existing train_/val_ shards in --out first')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    old = sorted(a.out.glob('train_*.pt')) + sorted(a.out.glob('val_*.pt'))
    if old and not a.force: p.error(f'{len(old)} shards already in {a.out}; use --force to replace them or another --out')
    for f in old: f.unlink()
    size = a.data.stat().st_size
    if not a.limit_games and size != EXPECTED_BYTES:
        p.error(f'{a.data} has {size} bytes, expected {EXPECTED_BYTES} (incomplete download?)')
    train, val = Sink('train', a.out), Sink('val', a.out); games = 0; broken = []; t0 = time.perf_counter()
    def batches():
        nonlocal games
        with open(a.data, 'rb') as f:
            t = tarfile.open(fileobj=f, mode='r|'); batch = []
            try:
                for m in t:
                    if not m.isfile() or not m.name.endswith('.gz'): continue
                    batch.append((m.name, t.extractfile(m).read())); games += 1
                    if len(batch) == 256: yield batch; batch = []
                    if a.limit_games and games >= a.limit_games: break
            except (tarfile.ReadError, EOFError) as e:
                print('tar stream ended early:', e, flush=True); broken.append(str(e))
            if batch: yield batch
    empty = 0; window = deque(); done = 0
    def collect(fut):
        nonlocal empty, done
        name, arrays = fut.result()
        gid = int(name.rsplit('.', 2)[-2]) if name.count('.') >= 2 else 0
        (val if gid % 50 == 0 else train).add(arrays); empty += arrays is None; done += 1
        if done % 5000 == 0:
            el = time.perf_counter() - t0
            print(f'{done} games, train {train.total}, val {val.total}, {el:.0f}s, {done / el:.0f} games/s', flush=True)
    with ProcessPoolExecutor(a.workers) as pool:     # bounded FIFO window: workers stay busy, output order stays fixed
        for batch in batches():
            for item in batch:
                window.append(pool.submit(game, item))
                if len(window) >= 32 * a.workers: collect(window.popleft())
        while window: collect(window.popleft())
    train.flush(); val.flush()
    src = lambda n: hashlib.sha256((HERE / n).read_bytes()).hexdigest()
    manifest = dict(games=games, games_without_rows=empty, train_positions=train.total, train_shards=train.n,
                    val_positions=val.total, val_shards=val.n, shard_size=SHARD, data_bytes=size, limit_games=a.limit_games,
                    tar_error=broken[0] if broken else None, workers=a.workers, seconds=round(time.perf_counter() - t0),
                    filters='record index >= 16, side to move not in check, best move not a capture; val = game id % 50 == 0',
                    sources={n: src(n) for n in ('convert_px0.py', 'px0.py', 'encode.py', 'policy_index.txt')},
                    platform=platform.platform(), finished=time.strftime('%Y-%m-%d %H:%M:%S'))
    (a.out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(f'DONE {games} games, train {train.total} positions in {train.n} shards, val {val.total}', flush=True)
    return manifest


if __name__ == '__main__':
    main()
