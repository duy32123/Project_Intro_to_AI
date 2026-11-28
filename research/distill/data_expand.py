"""Sealed final holdout + expanded value data for the 2x2 study.
python -B research/distill/data_expand.py holdout        # select + label children; metrics NOT computed
python -B research/distill/data_expand.py expand --workers 6
Holdout: 150 parents from fresh randomized self-play + 150 from distill arena games (one per source game/opening).
Expanded: self-play with the exact dataset.py policy (new seed) + legacy-arena train-group positions at the
current arena share (741/16911), all labelled by the same Pikafish depth 8; mates and |cp|>1500 dropped.
"""
import argparse
import gzip
import json
import random
from collections import defaultdict
from dcommon import ROOT, EVAL32, OUT, Board, uci, canonical, dump, digest, forbidden_canonicals, label_fens, log
from board import PST
from pairs import children, sign_controls

HOLD = OUT / 'holdout_final.jsonl'
ARENA_SHARE = 741 / 16911
NEW_SELFPLAY = 122000


def used_geometry(include_holdout=True, include_arena=True):
    with gzip.open(ROOT / 'data/positions.jsonl.gz', 'rt', encoding='utf8') as f:
        keys = {canonical(r['fen']) for r in map(json.loads, f)}
    if include_arena:
        keys |= {r['canonical'] for r in json.loads((EVAL32 / 'arena_positions.json').read_text(encoding='utf8'))}
    for k in forbidden_canonicals().values(): keys |= k
    for name in ('A', 'B'):
        keys |= {r['canonical'] for r in json.loads((OUT / f'openings_{name}.json').read_text())['openings']}
    for s in (OUT / 'parents.jsonl').read_text(encoding='utf8').splitlines():
        r = json.loads(s); keys.add(r['canonical']); keys |= {canonical(c['fen']) for c in r['children']}
    if include_holdout and HOLD.exists():
        for s in HOLD.read_text(encoding='utf8').splitlines():
            r = json.loads(s); keys.add(r['canonical']); keys |= {canonical(c['fen']) for c in r['children']}
    return keys


def holdout():
    used = used_geometry(include_holdout=False); chosen = []; rng = random.Random(735000)
    def take(fen, group, source):
        b = Board(fen); key = canonical(fen); kids = children(b)
        if len(kids) < 2 or key in used or any(canonical(c['fen']) in used for c in kids): return False
        used.add(key); used.update(canonical(c['fen']) for c in kids)
        chosen.append(dict(fen=fen, group=group, source=source, canonical=key, side=b.side, children=kids)); return True
    game = 0; selfplay = 0
    while selfplay < 150:   # same randomized policy as the 254-diagnosis holdout (data.py), new seeds
        b = Board(); r = random.Random(736000 + game); target = 8 + game % 40
        for ply in range(target + 1):
            moves = b.legal()
            if not moves or b.draw(): break
            if ply == target:
                selfplay += take(b.fen(), f'hold-self-{game}', 'fresh_randomized_selfplay'); break
            if r.random() < .4: m = r.choice(moves)
            else:
                m = max(moves, key=lambda m: b.side * (PST[b.a[m[0]], m[1]] - PST[b.a[m[0]], m[0]] - (PST[b.a[m[1]], m[1]] if b.a[m[1]] else 0)) + r.uniform(0, 90))
            b.push(m)
        game += 1
    games = defaultdict(list)   # group by opening: both colours of a pair share one source
    for run in ('distill-depth5', 'distill-clock'):
        for p in sorted((ROOT / 'runs' / run).glob('game-*.json')):
            g = json.loads(p.read_text()); games[(run, g['fen'])].append(g)
    keys = sorted(games); rng.shuffle(keys); bot = 0
    for k in keys:
        if bot == 150: break
        g = rng.choice(games[k]); b = Board(g['fen']); moves = g['moves']
        if len(moves) < 16: continue
        stop = rng.randrange(10, len(moves) - 4)
        for mv in moves[:stop]:
            b.push({uci(m): m for m in b.legal()}[mv])
        bot += take(b.fen(), f'hold-bot-{k[0]}-{keys.index(k)}', 'distill_arena_games')
    assert bot == 150, bot
    HOLD.write_text(''.join(json.dumps(dict(r, id=i), ensure_ascii=False) + '\n' for i, r in enumerate(chosen)), encoding='utf8')
    controls = sign_controls()
    labels, timing = label_fens([c['fen'] for r in chosen for c in r['children']] + [c['child_fen'] for c in controls],
                                OUT / 'holdout_teacher.sqlite', 6)
    for c in controls: assert labels[c['child_fen']]['kind'] == 'cp' and -labels[c['child_fen']]['score_stm'] > 300
    dump(OUT / 'holdout_final_receipt.json', dict(parents=len(chosen), sha256=digest(HOLD), teacher_db_sha256=digest(OUT / 'holdout_teacher.sqlite'),
         sealed=True, rule='No metric on this set until the final candidate list is frozen; never used for selection or direction',
         sources={s: sum(r['source'] == s for r in chosen) for s in ('fresh_randomized_selfplay', 'distill_arena_games')}, timing=timing))
    log(f'Sealed final holdout: {len(chosen)} parents, children labelled; no metrics computed')


def expand(workers):
    used = used_geometry(); rng = random.Random(5160); seen = set(); fens = []; game = 0
    while len(fens) < NEW_SELFPLAY:   # exact dataset.write_corpus policy and sampling rule
        b = Board()
        for ply in range(170):
            moves = b.legal()
            if not moves or b.draw(): break
            if ply >= 4 and ply % 3 == 1 and b.key not in seen:
                seen.add(b.key); key = canonical(b.fen())
                if key not in used:
                    used.add(key); fens.append(dict(fen=b.fen(), group=f'exp-{game}', source='expanded_selfplay'))
                    if len(fens) >= NEW_SELFPLAY: break
            if rng.random() < 0.30: m = rng.choice(moves)
            else:
                m = max(moves, key=lambda m: b.side * (PST[b.a[m[0]], m[1]] - PST[b.a[m[0]], m[0]] - (PST[b.a[m[1]], m[1]] if b.a[m[1]] else 0)) + rng.uniform(0, 65))
            b.push(m)
        game += 1
    manifest = json.loads((EVAL32 / 'arena_manifest.json').read_text(encoding='utf8'))
    train_groups = {r['group'] for r in manifest if r['split'] == 'train'}
    positions = json.loads((EVAL32 / 'arena_positions.json').read_text(encoding='utf8'))
    # Arena geometry may be reused only from train roots; block already-selected and any val-root geometry.
    blocked = used_geometry(include_arena=False) | {r['canonical'] for r in manifest} | {canonical(r['fen']) for r in fens}
    blocked |= {r['canonical'] for r in positions if r['group'] not in train_groups}
    pool = [r for r in positions if r['group'] in train_groups and r['canonical'] not in blocked]
    rng.shuffle(pool); n_arena = round(NEW_SELFPLAY * ARENA_SHARE); arena = []
    for r in pool:
        if len(arena) == n_arena: break
        if r['canonical'] in blocked: continue
        blocked.add(r['canonical'])
        arena.append(dict(fen=r['fen'], group=r['group'], source='expanded_legacy_arena'))
    rows = fens + arena
    labels, timing = label_fens([r['fen'] for r in rows], OUT / 'expanded_teacher.sqlite', workers, 5000)
    out = []
    for r in rows:
        v = labels[r['fen']]; b = Board(r['fen'])
        if v['kind'] != 'cp' or abs(v['score_stm']) > 1500: continue
        out.append(dict(r, split='train', cp_red=b.side * v['score_stm'], score=b.score, bestmove=v['bestmove']))
    dump(OUT / 'expanded_rows.json', out)
    dump(OUT / 'expanded_manifest.json', dict(selfplay=len(fens), arena=len(arena), arena_available=len(pool), kept=len(out),
         sha256=digest(OUT / 'expanded_rows.json'), selfplay_games=game, timing=timing,
         rule='dataset.py policy seed 5160; geometry disjoint from every existing set, pair parents/children and final holdout'))
    log(f'Expanded rows: {len(out)} kept of {len(rows)} ({len(fens)} self-play, {len(arena)} arena)')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['holdout', 'expand']); p.add_argument('--workers', type=int, default=6)
    a = p.parse_args()
    holdout() if a.stage == 'holdout' else expand(a.workers)
