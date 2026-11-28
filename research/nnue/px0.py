"""Reader for Pika Xiangqi Zero (px0) self-play training data (Kaggle dataset pikacat/px0data, file data.bin = tar of
per-game gzip chunks). Record layout from px0 src/trainingdata/trainingdata_v6.h (10256 bytes, little endian):
  0 version u32 (=6) | 4 input_format u32 | 8 probabilities f32[2062] | 8256 planes u128[120] |
  10176 side_to_move u8 (1 = black) | rule50 u8 | invariance u8 | dummy u8 |
  10180 root_q best_q root_d best_d root_m best_m plies_left result_q result_d played_q played_d played_m orig_q orig_d orig_m f32 |
  10240 visits u32 | 10244 played_idx u16 | 10246 best_idx u16 | 10248 policy_kld f32 | 10252 q_st f32
Planes: 8 history positions x 15 (ours R A C P N B K, theirs R A C P N B K, repetition); bit k = square k = rank*9+file,
in the side-to-move frame (for black to move the rank is flipped: absolute rank = 9 - rank). Policy moves use the same frame.
result_q / best_q are from the side to move: +1 win, -1 loss.
Only the dataset's data is used; this reader is written from the published layout.
python -B research/nnue/px0.py check FILE.gz     # replay check on one game chunk
"""
import gzip
import struct
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'engine'))
REC = 10256
NPOL = 2062
# px0 piece order R A C P N B K -> our codes (P=1 N=2 B=3 R=4 C=5 A=6 K=7)
PX_TO_OURS = [4, 6, 5, 1, 2, 3, 7]
LETTER = {1: 'p', 2: 'n', 3: 'b', 4: 'r', 5: 'c', 6: 'a', 7: 'k'}
_POLICY = None


def policy_index():
    """2062 move strings in the side-to-move frame, in px0's policy order. policy_index.txt holds the list extracted
    from https://raw.githubusercontent.com/official-pikafish/pxzero-training/master/tf/policy_index.py (data table)."""
    global _POLICY
    if _POLICY is None:
        _POLICY = (Path(__file__).with_name('policy_index.txt')).read_text().split()
        assert len(_POLICY) == NPOL, len(_POLICY)
    return _POLICY


def board_cells(planes, black):
    """Current position (history group 0) -> our 90-cell list (index 0 = rank 9 file a), Red positive."""
    cells = [0] * 90
    for k in range(14):
        bits = planes[k]
        if not bits: continue
        ours = k < 7; code = PX_TO_OURS[k % 7]
        red_piece = ours != black          # ours = side to move
        for sq in range(90):
            if bits >> sq & 1:
                f, r = sq % 9, sq // 9
                if black: r = 9 - r
                cells[(9 - r) * 9 + f] = code if red_piece else -code
    return cells


def cells_fen(cells, black, rule50):
    rows = []
    for row in range(10):
        s = ''; empty = 0
        for f in range(9):
            p = cells[row * 9 + f]
            if not p: empty += 1; continue
            if empty: s += str(empty); empty = 0
            ch = LETTER[abs(p)]; s += ch.upper() if p > 0 else ch
        if empty: s += str(empty)
        rows.append(s)
    return '/'.join(rows) + (' b' if black else ' w') + f' - - {rule50} 1'


def abs_move(m, black):
    if not black: return m
    return m[0] + str(9 - int(m[1])) + m[2] + str(9 - int(m[3]))


def decode(rec):
    version, fmt = struct.unpack_from('<II', rec, 0)
    assert version == 6, version
    planes = [int.from_bytes(rec[8256 + 16 * i: 8272 + 16 * i], 'little') for i in range(15)]
    black, rule50 = rec[10176], rec[10177]
    q = struct.unpack_from('<15f', rec, 10180)
    played, best = struct.unpack_from('<HH', rec, 10244)
    pol = policy_index()
    return dict(fen=cells_fen(board_cells(planes, black), black, rule50), black=bool(black),
                root_q=q[0], best_q=q[1], best_d=q[3], result_q=q[7], result_d=q[8],
                played=abs_move(pol[played], black), best=abs_move(pol[best], black))


def records(raw):
    assert len(raw) % REC == 0, len(raw)
    for i in range(0, len(raw), REC): yield raw[i:i + REC]


def check(path):
    """Replay: the played move applied with our rules must give the next record's position."""
    from board import Board, uci
    raw = gzip.decompress(Path(path).read_bytes()) if str(path).endswith('.gz') else Path(path).read_bytes()
    rows = [decode(r) for r in records(raw)]
    ok = 0
    for a, b in zip(rows, rows[1:]):
        board = Board(a['fen']); legal = {uci(m): m for m in board.legal()}
        assert a['played'] in legal, (a['fen'], a['played'])
        board.push(legal[a['played']])
        assert board.fen().split()[:2] == b['fen'].split()[:2], (a['fen'], a['played'], board.fen(), b['fen'])
        ok += 1
    print(f'{path}: {len(rows)} records, {ok} transitions replayed exactly; first {rows[0]["fen"]}; '
          f'result_q first/last {rows[0]["result_q"]:+.0f}/{rows[-1]["result_q"]:+.0f}')
    return rows


if __name__ == '__main__':
    if sys.argv[1] == 'check':
        for p in sys.argv[2:]: check(p)
