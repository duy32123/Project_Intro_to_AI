"""Pikafish as a weaker sparring partner for xmatch.py: every `go ...` becomes `go depth D` (or `go nodes N`).
Translates Fairy-style ranks 1..10 (our UCI wire format) to Pikafish ranks 0..9 and back, and announces the xiangqi
UCI_Variant option that ladder_match.Engine expects. Strength-limited Pikafish is what many web "computer" levels use.
python -B research/search/pikafish_proxy.py --depth 4        (xmatch side: NAME=pikafish:depth:4 or NAME=pikafish:nodes:20000)
"""
import argparse
import os
import re
import subprocess
import sys
import threading
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / 'tools/pikafish-eval32'
EXE = DIR / ('Pikafish-Windows-x86-64-universal.exe' if os.name == 'nt' else
             'Pikafish-MacOS-universal' if sys.platform == 'darwin' else 'Pikafish-Linux-x86-64-universal')
SQ = re.compile(r'\b([a-i])(10|[1-9])([a-i])(10|[1-9])\b')
PF = re.compile(r'\b([a-i])([0-9])([a-i])([0-9])\b')


def to_pika(text):
    """Only the move list: a FEN row such as c3c4 must stay untouched."""
    head, sep, tail = text.partition(' moves ')
    return head + sep + SQ.sub(lambda m: f'{m[1]}{int(m[2]) - 1}{m[3]}{int(m[4]) - 1}', tail)
def from_pika(text): return PF.sub(lambda m: f'{m[1]}{int(m[2]) + 1}{m[3]}{int(m[4]) + 1}', text)


def main():
    p = argparse.ArgumentParser(); g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--depth', type=int); g.add_argument('--nodes', type=int)
    a = p.parse_args(); go = f'go depth {a.depth}' if a.depth else f'go nodes {a.nodes}'
    eng = subprocess.Popen([str(EXE)], cwd=DIR, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    def send(s): eng.stdin.write(s + '\n'); eng.stdin.flush()
    def out(s): sys.stdout.write(s + '\n'); sys.stdout.flush()
    def pump():
        for line in eng.stdout:
            line = line.strip()
            if line.startswith('info'): line = line.split(' pv ')[0]   # drop the PV (we only need depth / nodes)
            elif line.startswith('bestmove'): line = from_pika(line)
            elif line == 'uciok': out('option name UCI_Variant type combo default xiangqi var xiangqi')
            out(line)
    threading.Thread(target=pump, daemon=True).start()
    send('setoption name Threads value 1'); send('setoption name Hash value 16')
    for line in sys.stdin:
        s = line.strip()
        if not s: continue
        if s.startswith('setoption name UCI_Variant') or s.startswith('setoption name Skill Level'): continue
        if s.startswith('go'): s = go
        elif s.startswith('position'): s = to_pika(s)
        send(s)
        if s == 'quit': break
    else: send('quit')   # stdin closed without quit
    eng.wait(5)


if __name__ == '__main__':
    main()
