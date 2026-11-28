"""Encode the cell-E value rows (+ validation rows and validation-parent children) once for the XQ-NNUE study.
Feature (per perspective view v; view 0 = Red at the bottom, view 1 = board flipped so Black is at the bottom):
  id = k * 1260 + ((|q|-1) + 7*(q<0)) * 90 + t      (11,340 ids; pad = 11340)
  q, t = piece and square as seen from view v (own pieces positive), k = own king's palace cell 0..8
  (row 7..9, col 3..5 in the view). id % 1260 is exactly the eval32 / cell-E feature, so one encoding serves both.
Also stored: side to move, N handwritten score (Red), bucket = 3*advisors + elephants of the side to move, cp_red.
python -B research/nnue/encode.py
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / 'engine', ROOT / 'research/eval32', ROOT / 'research/distill'): sys.path.insert(0, str(p))
OUT = Path(__file__).resolve().parent / 'data'
PAD = 11340


def encode_board(b):
    ids = np.full((2, 32), PAD, np.int16)
    for v in (0, 1):
        cells = []; king = None
        for s, p in enumerate(b.a):
            if not p: continue
            q = p if v == 0 else -p
            t = s if v == 0 else (9 - s // 9) * 9 + s % 9
            cells.append(((abs(q) - 1) + 7 * (q < 0)) * 90 + t)
            if q == 7: king = t
        r, c = divmod(king, 9); assert 7 <= r <= 9 and 3 <= c <= 5, (b.fen(), v, king)
        k = (r - 7) * 3 + (c - 3)
        ids[v, :len(cells)] = [k * 1260 + x for x in cells]
    side = b.side
    adv = sum(1 for p in b.a if p == 6 * side); ele = sum(1 for p in b.a if p == 3 * side)
    return ids, side, b.score, 3 * min(adv, 2) + min(ele, 2)


def encode_rows(chunk):
    from board import Board
    from train_rank import quiet
    out = []
    for r in chunk:
        if r.get('_need_quiet') and not quiet(r): continue
        b = Board(r['fen']); ids, side, score, bucket = encode_board(b)
        out.append((ids, side, score, bucket, r.get('cp_red', 0)))
    return out


def pack(rows, workers=14, quiet_filter=False):
    if quiet_filter: rows = [dict(r, _need_quiet=True) for r in rows]
    chunks = [rows[i:i + 5000] for i in range(0, len(rows), 5000)]
    res = []
    with ProcessPoolExecutor(workers) as pool:
        for i, part in enumerate(pool.map(encode_rows, chunks), 1):
            res.extend(part)
            if i % 20 == 0: print(f'  {i}/{len(chunks)} chunks', flush=True)
    return dict(ids=torch.from_numpy(np.stack([r[0] for r in res])), side=torch.tensor([r[1] for r in res], dtype=torch.int8),
                score=torch.tensor([r[2] for r in res], dtype=torch.int32), bucket=torch.tensor([r[3] for r in res], dtype=torch.int8),
                cp=torch.tensor([r[4] for r in res], dtype=torch.float32))


def main():
    from train_rank import value_rows, load_parents
    dist = ROOT / 'research/distill/results'
    train, val = value_rows()
    for name in ('expanded_rows.json', 'expanded2_rows.json'):
        train = train + json.loads((dist / name).read_text(encoding='utf8'))
    OUT.mkdir(parents=True, exist_ok=True)
    print(f'train candidates {len(train)}', flush=True)
    torch.save(pack(train, quiet_filter=True), OUT / 'train.pt')
    torch.save(pack(val), OUT / 'val.pt')
    _, parents = load_parents(); kids = []; meta = []
    for r in parents:
        if len(r['children']) < 2 or any(c['teacher'] is None for c in r['children']): continue
        for c in r['children']:
            kids.append(dict(fen=c['fen'])); meta.append((r['id'], c['teacher']))
    v = pack(kids); v['parent'] = torch.tensor([m[0] for m in meta]); v['teacher'] = torch.tensor([m[1] for m in meta], dtype=torch.float32)
    torch.save(v, OUT / 'val_children.pt')
    print('encoded', {n: len(torch.load(OUT / n)['side']) for n in ('train.pt', 'val.pt', 'val_children.pt')}, flush=True)


if __name__ == '__main__':
    main()
