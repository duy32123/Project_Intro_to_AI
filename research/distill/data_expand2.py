"""Cell E data (option b: more AND more diverse). ~1.3M new FENs from three equal sources + the unused legacy-arena
train pool, labelled by the same Pikafish depth 8, filtered by the same rule as data_expand.expand (mates and |cp|>1500
dropped; quiet() applied at training time).
  S1 selfplay_policy   : exact dataset.py move policy (30% random, else PST-greedy + U(0,65)), sample ply>=4, ply%3==1
  S2 selfplay_random   : randomized policy of the 254-diagnosis / holdout generators (40% random, else PST-greedy + U(0,90))
  S3 bot_games         : in-process xtree games between N, N+C, N+V3 at random node budgets (2k-16k), random 0-8 ply
                         policy prefix, 5% random moves; sample ply>=4 on alternating parity
Geometry is disjoint from every existing set (data_expand.used_geometry incl. sealed holdout + children) and from the
cell-C expanded rows. Seeds: S1 6_100_000+g, S2 7_100_000+g, S3 8_100_000+g (no overlap with 731000/736000/5160).
python -B research/distill/data_expand2.py gen --source selfplay_policy     (then selfplay_random, bot_games, legacy_arena)
python -B research/distill/data_expand2.py label --sources selfplay_policy selfplay_random --workers 8   (resume-safe cache)
python -B research/distill/data_expand2.py finalize
"""
import argparse
import json
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from dcommon import ROOT, OUT, Board, uci, canonical, dump, digest, label_fens, log
from board import PST

PER_SOURCE = 430000
ROWS = OUT / 'expanded2_rows.json'
BLOBS = dict(C=OUT / 'selected/cellC.bin', V3=OUT / 'selected/quiet.bin')
_engines = {}


def greedy(b, rng, noise):
    return max(b.legal(), key=lambda m: b.side * (PST[b.a[m[0]], m[1]] - PST[b.a[m[0]], m[0]] - (PST[b.a[m[1]], m[1]] if b.a[m[1]] else 0)) + rng.uniform(0, noise))


def usable(b):
    return not b.attacked(b.kings[b.side], -b.side, True)   # in-check parents can never pass quiet(); skip labelling them


def selfplay(game, source):
    seed, p_random, noise = (6_100_000, .30, 65) if source == 'selfplay_policy' else (7_100_000, .40, 90)
    rng = random.Random(seed + game); b = Board(); out = []
    for ply in range(170):
        moves = b.legal()
        if not moves or b.draw(): break
        if ply >= 4 and ply % 3 == 1 and usable(b): out.append(b.fen())
        b.push(rng.choice(moves) if rng.random() < p_random else greedy(b, rng, noise))
    return [dict(fen=f, group=f'{source}-{game}', source=source) for f in out]


def engine(name):
    if name not in _engines:
        sys.path.insert(0, str(ROOT / 'research/search'))
        from xtree import XSearch
        _engines[name] = XSearch(0) if name == 'N' else XSearch(2, BLOBS[name].read_bytes())
    return _engines[name]


def botgame(game):
    rng = random.Random(8_100_000 + game); b = Board(); out = []
    players = {1: rng.choice(['N', 'C', 'V3']), -1: rng.choice(['N', 'C', 'V3'])}
    budget = {1: rng.choice([2000, 4000, 8000, 16000]), -1: rng.choice([2000, 4000, 8000, 16000])}
    prefix = rng.randint(0, 8); parity = game % 2
    for ply in range(200):
        moves = b.legal()
        if not moves or b.draw(): break
        if ply >= 4 and ply % 2 == parity and usable(b): out.append(b.fen())
        if ply < prefix: m = rng.choice(moves) if rng.random() < .3 else greedy(b, rng, 65)
        elif rng.random() < .05: m = rng.choice(moves)
        else:
            r = engine(players[b.side]).run(b, 64, None, budget[b.side])
            m = {uci(x): x for x in moves}[r['move']]
        b.push(m)
    tag = f'{players[1]}{budget[1]}-{players[-1]}{budget[-1]}'
    return [dict(fen=f, group=f'bot_games-{game}', source='bot_games', players=tag) for f in out]


def blocked_geometry():
    from data_expand import used_geometry
    keys = used_geometry()   # corpus, legacy arena, forbidden sets, openings A/B, pair parents+children, sealed holdout+children
    keys |= {canonical(r['fen']) for r in json.loads((OUT / 'expanded_rows.json').read_text(encoding='utf8'))}
    return keys


SOURCES = ('selfplay_policy', 'selfplay_random', 'bot_games', 'legacy_arena')


def cand_path(source): return OUT / f'expanded2_candidates_{source}.jsonl'


def load(sources):
    return [json.loads(s) for src in sources if cand_path(src).exists() for s in cand_path(src).read_text(encoding='utf8').splitlines()]


def gen(source, procs):
    """Sources are generated in SOURCES order; each one also avoids the geometry of the ones before it."""
    assert not cand_path(source).exists(), 'already generated: ' + source
    before = SOURCES[:SOURCES.index(source)]
    assert all(cand_path(x).exists() for x in before), 'generate earlier sources first'
    blocked = blocked_geometry() | {canonical(r['fen']) for r in load(before)}
    log(f'expand2 gen {source}: {len(blocked)} blocked geometries')
    rows = []; start = time.perf_counter(); game = 0
    if source == 'legacy_arena':   # unused legacy-arena train-root positions (same rule as data_expand.expand)
        from dcommon import EVAL32
        manifest = json.loads((EVAL32 / 'arena_manifest.json').read_text(encoding='utf8'))
        train_groups = {r['group'] for r in manifest if r['split'] == 'train'}
        positions = json.loads((EVAL32 / 'arena_positions.json').read_text(encoding='utf8'))
        val_root = {r['canonical'] for r in manifest} | {r['canonical'] for r in positions if r['group'] not in train_groups}
        for r in positions:
            if r['group'] in train_groups and r['canonical'] not in blocked and r['canonical'] not in val_root and usable(Board(r['fen'])):
                blocked.add(r['canonical']); rows.append(dict(fen=r['fen'], group=r['group'], source='legacy_arena'))
    else:
        chunk = procs * 8 if source == 'bot_games' else 2000; last = 0
        with ProcessPoolExecutor(procs) as pool:
            while len(rows) < PER_SOURCE:
                ids = range(game, game + chunk); game += chunk
                results = pool.map(botgame, ids) if source == 'bot_games' else pool.map(selfplay, ids, [source] * chunk)
                for res in results:
                    for r in res:
                        if len(rows) >= PER_SOURCE: break
                        k = canonical(r['fen'])
                        if k in blocked: continue
                        blocked.add(k); rows.append(r)
                if time.perf_counter() - last > 300:
                    last = time.perf_counter(); log(f'  {source}: {game} games, {len(rows)} positions, {last - start:.0f}s')
    tmp = cand_path(source).with_suffix('.tmp'); tmp.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf8')
    tmp.replace(cand_path(source))
    log(f'expand2 {source}: {len(rows)} positions from {game} games ({time.perf_counter() - start:.0f}s)')


def label(sources, workers):
    rows = load(sources)
    labels, timing = label_fens([r['fen'] for r in rows], OUT / 'expanded2_teacher.sqlite', workers, 20000)
    return rows, labels, timing


def finalize(workers):
    assert all(cand_path(x).exists() for x in SOURCES)
    rows, labels, timing = label(SOURCES, workers)   # everything cached by now; this only re-reads the database
    out = []
    for r in rows:
        v = labels[r['fen']]; b = Board(r['fen'])
        if v['kind'] != 'cp' or abs(v['score_stm']) > 1500: continue
        out.append(dict(r, split='train', cp_red=b.side * v['score_stm'], score=b.score, bestmove=v['bestmove']))
    dump(ROWS, out)
    by = {}
    for r in out: by[r['source']] = by.get(r['source'], 0) + 1
    dump(OUT / 'expanded2_manifest.json', dict(candidates={x: len(load([x])) for x in SOURCES}, kept=len(out), kept_by_source=by,
         sha256=digest(ROWS), candidate_sha256={x: digest(cand_path(x)) for x in SOURCES},
         rule='see data_expand2.py docstring; geometry disjoint from all existing sets, sealed holdout and cell-C rows'))
    log(f'expand2 rows: {len(out)} kept of {len(rows)} {by}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['gen', 'label', 'finalize'])
    p.add_argument('--source', choices=SOURCES); p.add_argument('--sources', nargs='+', choices=SOURCES)
    p.add_argument('--procs', type=int, default=8); p.add_argument('--workers', type=int, default=12)
    a = p.parse_args()
    if a.stage == 'gen': gen(a.source, a.procs)
    elif a.stage == 'label': label(a.sources, a.workers)
    else: finalize(a.workers)
