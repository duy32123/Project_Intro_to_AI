"""Select parent positions and label EVERY legal child with Pikafish depth 8.
python -B research/distill/pairs.py select
python -B research/distill/pairs.py label --limit 50 --workers 6     # pilot + timing
python -B research/distill/pairs.py label --workers 6                # all parents
python -B research/distill/pairs.py export
"""
import argparse
import gzip
import json
import random
from dcommon import ROOT, EVAL32, OUT, Board, uci, canonical, dump, digest, forbidden_canonicals, label_fens, log

SEED = 20261127
TAKE = dict(old_train=3400, arena_train=600, old_val=500, arena_val=100)
PARENTS = OUT / 'parents.jsonl'
DB = OUT / 'teacher.sqlite'


def children(b):
    rows = []
    for m in b.legal():
        q = b.push(m)
        rows.append(dict(move=uci(m), fen=b.fen(), capture=bool(q)))
        b.pop(m, q)
    return rows


def select():
    with gzip.open(ROOT / 'data/positions.jsonl.gz', 'rt', encoding='utf8') as f:
        corpus = list(map(json.loads, f))
    split_keys = {s: {canonical(r['fen']) for r in corpus if r['split'] == s} for s in ('train', 'val', 'test')}
    forbidden = set().union(*forbidden_canonicals().values())
    for name in ('A', 'B'):
        forbidden |= {r['canonical'] for r in json.loads((OUT / f'openings_{name}.json').read_text())['openings']}
    arena = json.loads((EVAL32 / 'arena_manifest.json').read_text(encoding='utf8'))
    pools = dict(old_train=[dict(fen=r['fen'], group='old-' + str(r['game']), split='train') for r in corpus if r['split'] == 'train'],
                 old_val=[dict(fen=r['fen'], group='old-' + str(r['game']), split='val') for r in corpus if r['split'] == 'val'],
                 arena_train=[dict(fen=r['fen'], group=r['group'], split='train') for r in arena if r['split'] == 'train'],
                 arena_val=[dict(fen=r['fen'], group=r['group'], split='val') for r in arena if r['split'] == 'val'])
    rng = random.Random(SEED); chosen = []; seen = set(); reasons = {}
    for name in ('old_val', 'arena_val', 'old_train', 'arena_train'):   # val first: it wins geometry collisions
        pool = pools[name][:]; rng.shuffle(pool); taken = 0
        for r in pool:
            if taken == TAKE[name]:
                break
            b = Board(r['fen']); key = canonical(r['fen'])
            kids = children(b)
            # Child geometries must not leak sealed/validation geometry into training parents.
            blocked = forbidden | split_keys['test'] | (split_keys['val'] if r['split'] == 'train' else set())
            reason = None
            if len(kids) < 2: reason = 'fewer_than_2_legal'
            elif key in seen: reason = 'duplicate_parent'
            elif key in forbidden or key in split_keys['test']: reason = 'parent_forbidden_geometry'
            elif any(canonical(c['fen']) in blocked for c in kids): reason = 'child_forbidden_geometry'
            if reason:
                reasons[reason] = reasons.get(reason, 0) + 1; continue
            seen.add(key); taken += 1
            chosen.append(dict(r, id=len(chosen), source=name, canonical=key, side=b.side, children=kids))
        if taken < TAKE[name]:
            raise RuntimeError(f'{name}: only {taken} parents available')
    train_groups = {r['group'] for r in chosen if r['split'] == 'train'}
    val_groups = {r['group'] for r in chosen if r['split'] == 'val'}
    assert not train_groups & val_groups, 'source game in both splits'
    text = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in chosen)
    if PARENTS.exists():
        assert PARENTS.read_text(encoding='utf8') == text, 'Parent list changed; refuse to overwrite'
    else:
        PARENTS.parent.mkdir(parents=True, exist_ok=True); PARENTS.write_text(text, encoding='utf8')
    dump(OUT / 'parents_manifest.json', dict(seed=SEED, take=TAKE, parents=len(chosen), sha256=digest(PARENTS),
         children=sum(len(r['children']) for r in chosen), excluded=reasons,
         splits={s: sum(r['split'] == s for r in chosen) for s in ('train', 'val')},
         groups=dict(train=len(train_groups), val=len(val_groups)),
         rule='val selected first; parents and all children avoid test/holdout/diagnosis/opening geometry; '
              'train-parent children also avoid old-val geometry; source games disjoint between splits'))
    log(f'Selected {len(chosen)} parents, {sum(len(r["children"]) for r in chosen)} children; excluded {reasons}')


def parents():
    return [json.loads(s) for s in PARENTS.read_text(encoding='utf8').splitlines()]


def sign_controls():
    """Obvious rook capture for Red and Black: parent-side teacher score must be clearly positive."""
    control = Board(); control.a[0] = 0; control.a[54] = -4; control = Board(control.fen())
    flipped = Board(control.fen()); flipped.a = [-control.a[(9 - s // 9) * 9 + s % 9] for s in range(90)]
    flipped.side = -control.side
    out = []
    for b, name in ((control, 'red_rook_capture'), (Board(flipped.fen()), 'black_rook_capture')):
        m = next(m for m in b.legal() if abs(b.a[m[1]]) == 4); b.push(m)
        out.append(dict(name=name, child_fen=b.fen()))
    return out


def label(limit, workers):
    rows = parents()
    if limit:   # pilot: spread over both splits
        rows = [r for r in rows if r['split'] == 'train'][:limit - limit // 5] + [r for r in rows if r['split'] == 'val'][:limit // 5]
    controls = sign_controls()
    fens = [c['fen'] for r in rows for c in r['children']] + [c['child_fen'] for c in controls]
    labels, timing = label_fens(fens, DB, workers)
    for c in controls:
        v = labels[c['child_fen']]
        assert v['kind'] == 'cp' and -v['score_stm'] > 300, (c, v)
    log(f'Sign controls passed; timing {timing}')
    if limit:
        dump(OUT / 'pilot.json', dict(parents=len(rows), children=len(fens) - 2, workers=workers, **timing))
        total = sum(len(r['children']) for r in parents())
        if timing['per_second']:
            log(f'Estimated full labelling: {total} children ~ {total / timing["per_second"] / 60:.0f} min with {workers} workers')


def export():
    import sqlite3
    with sqlite3.connect(DB) as db:
        labels = {r[0]: json.loads(r[1]) for r in db.execute('SELECT fen,payload FROM labels')}
    out = []; mates = 0
    for r in parents():
        kids = []
        for c in r['children']:
            v = labels[c['fen']]   # KeyError = labelling incomplete
            cp = -v['score_stm'] if v['kind'] == 'cp' else None   # child STM -> parent STM, once
            mates += cp is None
            kids.append(dict(c, teacher=cp, teacher_kind=v['kind'], teacher_raw=v['score_stm']))
        out.append(dict(r, children=kids))
    path = OUT / 'pairs_dataset.json'
    dump(path, out)
    dump(OUT / 'pairs_dataset_manifest.json', dict(parents=len(out), children=sum(len(r['children']) for r in out),
         mate_children_excluded_from_pairs=mates, sha256=digest(path), teacher_db_sha256=digest(DB),
         perspective='teacher = Pikafish cp from PARENT side to move (negated once); mate -> None'))
    log(f'Exported {len(out)} parents; {mates} mate children kept as None')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['select', 'label', 'export'])
    p.add_argument('--limit', type=int); p.add_argument('--workers', type=int, default=6)
    a = p.parse_args()
    if a.stage == 'select': select()
    elif a.stage == 'label': label(a.limit, a.workers)
    else: export()
