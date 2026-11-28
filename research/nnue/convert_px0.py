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
python -B research/nnue/convert_px0.py [--limit-games N]
"""
import argparse
import gzip
import sys
import tarfile
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
DATA = HERE / 'data/px0'
SHARD = 2_000_000


def game(args):
    name, blob = args
    import px0
    from encode import encode_board
    from board import Board
    try: raw = gzip.decompress(blob)
    except (OSError, EOFError, zlib.error): return name, []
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
    return name, out


class Sink:
    def __init__(self, tag):
        self.tag, self.rows, self.n, self.total = tag, [], 0, 0

    def add(self, rows):
        self.rows.extend(rows); self.total += len(rows)
        if len(self.rows) >= SHARD: self.flush()

    def flush(self):
        if not self.rows: return
        r = self.rows
        torch.save(dict(ids=torch.from_numpy(np.stack([x[0] for x in r])), side=torch.tensor([x[1] for x in r], dtype=torch.int8),
                        bucket=torch.tensor([x[2] for x in r], dtype=torch.int8), mat=torch.tensor([x[3] for x in r], dtype=torch.int8),
                        score=torch.tensor([x[4] for x in r], dtype=torch.int32), q=torch.tensor([x[5] for x in r], dtype=torch.float32),
                        result=torch.tensor([x[6] for x in r], dtype=torch.float32)),
                   DATA / f'{self.tag}_{self.n:03d}.pt')
        self.n += 1; self.rows = []


def main():
    p = argparse.ArgumentParser(); p.add_argument('--limit-games', type=int, default=0); p.add_argument('--workers', type=int, default=14)
    a = p.parse_args()
    train, val = Sink('train'), Sink('val'); games = 0; t0 = time.perf_counter()
    def batches():
        nonlocal games
        with open(DATA / 'data.bin', 'rb') as f:
            t = tarfile.open(fileobj=f, mode='r|'); batch = []
            try:
                for m in t:
                    if not m.isfile() or not m.name.endswith('.gz'): continue
                    batch.append((m.name, t.extractfile(m).read())); games += 1
                    if len(batch) == 256: yield batch; batch = []
                    if a.limit_games and games >= a.limit_games: break
            except (tarfile.ReadError, EOFError) as e:
                print('tar stream ended early:', e, flush=True)
            if batch: yield batch
    with ProcessPoolExecutor(a.workers) as pool:
        for k, batch in enumerate(batches()):
            for name, rows in pool.map(game, batch, chunksize=8):
                gid = int(name.rsplit('.', 2)[-2]) if name.count('.') >= 2 else 0
                (val if gid % 50 == 0 else train).add(rows)
            if k % 20 == 0:
                print(f'{games} games, train {train.total}, val {val.total}, {time.perf_counter() - t0:.0f}s', flush=True)
    train.flush(); val.flush()
    print(f'DONE {games} games, train {train.total} positions in {train.n} shards, val {val.total}', flush=True)


if __name__ == '__main__':
    main()
