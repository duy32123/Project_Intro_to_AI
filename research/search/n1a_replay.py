"""N1a divergence replay. For every move N1a made in a stored xmatch run, rebuild N1a's carried table by replaying its own
searches along the real game, then search the same position + history with N (stateless; identical to N1a with a cleared
table). Where the two choose differently, record the table's hint, both completed depths, the nodes each would have needed
to finish its next iteration, and Pikafish depth-8 values of both moves.
python -B research/search/n1a_replay.py runs/search-n1a-nodes50k [--workers 6]
"""
import argparse
import ctypes as ct
import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'distill'))
from xtree import XSearch, Keep, lib  # noqa: E402
from board import Board, uci  # noqa: E402

TT_SIZE = 65536


class Entry(ct.Structure):   # mirrors engine/native/xtree.c
    _fields_ = [('key', ct.c_uint64), ('context', ct.c_uint64), ('score', ct.c_int), ('depth', ct.c_int), ('ply', ct.c_int),
                ('move', ct.c_int), ('flag', ct.c_int), ('gen', ct.c_uint32)]


class KeepC(ct.Structure):
    _fields_ = [('tt', ct.POINTER(Entry)), ('gen', ct.c_uint32)]


assert ct.sizeof(Entry) == 40


def view(keep): return KeepC.from_address(keep.handle)


def snapshot(keep):
    new = Keep(); src, dst = view(keep), view(new)
    ct.memmove(dst.tt, src.tt, TT_SIZE * ct.sizeof(Entry)); dst.gen = src.gen
    return new


def probe(keep, key):
    e = view(keep).tt[key & (TT_SIZE - 1)]
    return dict(move=uci(divmod(e.move, 90)), depth=e.depth, ply=e.ply, gen=e.gen) if e.flag and e.key == key else None


def replay(game, cand, nodes):
    side = 1 if game['red'] == cand else -1
    b = Board(game['fen']); keep = Keep(); out = []; checks = dict(cand=0, base=0, cand_mismatch=0, base_mismatch=0)
    for ply, move in enumerate(game['moves']):
        legal = {uci(m): m for m in b.legal()}
        if b.side == side:
            hint = probe(keep, b.key); before = snapshot(keep)
            r1 = XSearch(0, None, 1, None, keep).run(b, 64, None, nodes)
            r0 = XSearch(0, None, 0).run(b, 64, None, nodes)
            checks['cand'] += 1; checks['cand_mismatch'] += r1['move'] != move
            if r1['move'] != r0['move']:
                need1 = XSearch(0, None, 1, None, snapshot(before)).run(b, r1['depth'] + 1)['nodes']
                need0 = XSearch(0, None, 0).run(b, r0['depth'] + 1)['nodes']
                kids = {}
                for m in (r1['move'], r0['move']):
                    q = b.push(legal[m]); kids[m] = b.fen(); b.pop(legal[m], q)
                out.append(dict(ply=ply, fen=b.fen(), hint=hint, cand=dict(move=r1['move'], depth=r1['depth'], score=r1['score'],
                                nodes_next=need1), base=dict(move=r0['move'], depth=r0['depth'], score=r0['score'], nodes_next=need0),
                                hint_is_cand=bool(hint and hint['move'] == r1['move']), hint_is_base=bool(hint and hint['move'] == r0['move']),
                                children=kids))
        else:
            r0 = XSearch(0, None, 0).run(b, 64, None, nodes)
            checks['base'] += 1; checks['base_mismatch'] += r0['move'] != move
        b.push(legal[move])
    return out, checks


def value(label):   # Pikafish value of a child FEN, from the mover's point of view (child is scored for the opponent)
    s = label['score_stm']
    cp = (30000 - abs(s)) * (1 if s > 0 else -1) if label['kind'] == 'mate' else s
    return -cp


def main():
    p = argparse.ArgumentParser(); p.add_argument('run', type=Path); p.add_argument('--cand', default='N1a')
    p.add_argument('--nodes', type=int, default=50000); p.add_argument('--workers', type=int, default=6)
    a = p.parse_args()
    run = a.run.resolve(); games = [json.loads(q.read_text()) for q in sorted(run.glob('game-*.json'))]
    assert 'nodes 50000' in json.loads((run / 'config.json').read_text())['mode'] or a.nodes != 50000
    import concurrent.futures as cf
    rows = []; checks = dict(cand=0, base=0, cand_mismatch=0, base_mismatch=0)
    with cf.ProcessPoolExecutor(a.workers) as pool:
        futs = {pool.submit(replay, g, a.cand, a.nodes): i for i, g in enumerate(games)}
        for n, f in enumerate(cf.as_completed(futs), 1):
            i = futs[f]; out, c = f.result()
            g = games[i]; v = {'1-0': 1., '0-1': 0., '1/2-1/2': .5}[g['result']]
            for r in out: r.update(game=i, cand_game_score=v if g['red'] == a.cand else 1 - v)
            rows += out
            for k in checks: checks[k] += c[k]
            if n % 20 == 0: print(f'{n}/{len(games)} games, {len(rows)} divergences, checks {checks}', flush=True)
    from dcommon import label_fens
    fens = [f for r in rows for f in r['children'].values()]
    labels, _ = label_fens(fens, HERE / 'results/n1a_replay_teacher.sqlite', a.workers, 200)
    for r in rows:
        r['cand']['pikafish'] = value(labels[r['children'][r['cand']['move']]])
        r['base']['pikafish'] = value(labels[r['children'][r['base']['move']]])
        r['delta'] = r['cand']['pikafish'] - r['base']['pikafish']   # >0: N1a's move is better
    rows.sort(key=lambda r: (r['game'], r['ply']))
    d = np.array([r['delta'] for r in rows], float); clip = np.clip(d, -1000, 1000)
    games_ = np.array([r['game'] for r in rows]); ug = np.unique(games_); rng = np.random.default_rng(3160)
    by = {g: clip[games_ == g] for g in ug}; boot = []
    for _ in range(10000):
        pick = rng.choice(ug, len(ug)); x = np.concatenate([by[g] for g in pick]); boot.append(x.mean())
    first = {}
    for r in rows: first.setdefault(r['game'], r)
    deeper = lambda r: (r['cand']['depth'] > r['base']['depth']) - (r['cand']['depth'] < r['base']['depth'])
    def group(sel):
        x = clip[[i for i, r in enumerate(rows) if sel(r)]]
        return dict(n=int(len(x)), mean_delta_clipped=float(x.mean()) if len(x) else None,
                    cand_better_100=int((x > 100).sum()), base_better_100=int((x < -100).sum()))
    summary = dict(run=str(run), checks=checks, cand_moves=checks['cand'], divergences=len(rows),
                   divergence_rate=len(rows) / max(1, checks['cand']),
                   mean_delta_clipped=float(clip.mean()), mean_delta_clipped_95=[float(q) for q in np.quantile(boot, [.025, .975])],
                   median_delta=float(np.median(d)), cand_better_100=int((clip > 100).sum()), base_better_100=int((clip < -100).sum()),
                   cand_better_300=int((clip > 300).sum()), base_better_300=int((clip < -300).sum()),
                   by_depth=dict(cand_deeper=group(lambda r: deeper(r) > 0), same_depth=group(lambda r: deeper(r) == 0),
                                 base_deeper=group(lambda r: deeper(r) < 0)),
                   by_hint=dict(hint_is_cand=group(lambda r: r['hint_is_cand']), hint_is_base=group(lambda r: r['hint_is_base']),
                                hint_other_or_none=group(lambda r: not r['hint_is_cand'] and not r['hint_is_base'])),
                   first_divergence=dict(n=len(first), mean_delta_clipped=float(np.mean([np.clip(r['delta'], -1000, 1000) for r in first.values()])),
                                         cand_better_100=sum(r['delta'] > 100 for r in first.values()),
                                         base_better_100=sum(r['delta'] < -100 for r in first.values())),
                   note='delta = Pikafish d8 value of N1a move minus N move, mover POV, cp, clipped to +-1000; FEN-only labels ignore repetition history; bootstrap over games')
    name = run.name
    (HERE / f'results/n1a_replay_{name}.json').write_text(json.dumps(dict(summary=summary, rows=rows), indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
