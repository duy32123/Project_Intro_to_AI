"""Positions from finished SPRT games -> research/search/build/geometry_positions.bin for geometry_stats.c.
Record: 90 int8 board (engine order, Red positive), int8 side to move, int16 move played (s*90+t, -1 = none).
python -B research/search/geometry_dump.py [RUN_DIR ...]     (default: every runs/sprt-* folder with x128b1 games)
"""
import json
import struct
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'engine'))
from board import Board, uci  # noqa: E402


def main():
    dirs = [Path(d) for d in sys.argv[1:]] or sorted(p for p in (ROOT / 'runs').glob('sprt-*') if p.is_dir())
    out = HERE / 'build/geometry_positions.bin'; out.parent.mkdir(exist_ok=True)
    games = positions = 0
    with open(out, 'wb') as f:
        for d in dirs:
            for g in sorted(d.glob('game-*.json')):
                r = json.loads(g.read_text()); b = Board(r['fen'])
                for name in r['moves']:
                    m = {uci(x): x for x in b.legal()}.get(name)
                    if m is None: break
                    f.write(struct.pack('<90bbh', *b.a, b.side, m[0] * 90 + m[1])); positions += 1
                    b.push(m)
                games += 1
    print(f'{games} games, {positions} positions from {len(dirs)} runs -> {out.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
