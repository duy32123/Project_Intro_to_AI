"""Value (Huber) + alpha * pairwise sibling ranking, same 32-wide architecture and export as eval32/train.py.
python -B research/distill/train_rank.py --config rank --alpha 1 --seeds 3160 3161 3162
python -B research/distill/train_rank.py --config quiet --seeds 3160 3161 3162     # V3: value only, quiet rows
python -B research/distill/train_rank.py --select rank                              # best over all rank runs
Selection (fixed before any arena): lowest validation-parent q-regret, then higher q-top1,
then lower old-validation MAE, then earlier epoch. 254 diagnosis parents are never read here.
"""
import argparse
import gzip
import hashlib
import json
import time
import numpy as np
import torch
from dcommon import ROOT, EVAL32, OUT, Board, canonical, dump, digest, log
from common import scale_score, calibration, metrics
from train import inputs, quantize, quant_predict
from native_eval import Evaluator, score_parents, summarize

PAIR_MIN, PAIR_CAP, T = 30, 300, 100.0


def clean(rows):
    """Same rule as eval32/splits.clean_samples (test > val > train), without writing eval32 audit files."""
    with gzip.open(ROOT / 'data/positions.jsonl.gz', 'rt', encoding='utf8') as f:
        corpus = list(map(json.loads, f))
    test = {canonical(r['fen']) for r in corpus if r['split'] == 'test'}
    val = {canonical(r['fen']) for r in corpus if r['split'] == 'val'}
    seen = {'train': set(), 'val': set()}; out = []
    for r in rows:
        k = canonical(r['fen']); s = r['split']
        if s not in seen or k in test or (s == 'train' and k in val) or k in seen[s]:
            continue
        seen[s].add(k); out.append(r)
    return out


def value_rows():
    """Exactly the augmented_matched_scaled data that produced the deployed N+32 (V1)."""
    rows = json.loads((EVAL32 / 'labels/old-training/labels.json').read_text(encoding='utf8'))
    data = clean([dict(r, score=Board(r['fen']).score) for r in rows if r['cp_red'] is not None and abs(r['cp_red']) <= 1500])
    arena = json.loads((EVAL32 / 'arena_training.json').read_text(encoding='utf8'))
    train = [r for r in data if r['split'] == 'train'] + [r for r in arena if r['split'] == 'train']
    return train, [r for r in data if r['split'] == 'val']


def quiet(r):
    b = Board(r['fen'])
    if b.attacked(b.kings[b.side], -b.side, True):
        return False
    m = r.get('bestmove')
    if not m or m == '(none)':
        return False
    legal = {}
    from board import uci
    for mv in b.legal():
        legal[uci(mv)] = mv
    return m in legal and not b.a[legal[m][1]]


def pair_data(parents):
    """Flat child arrays + (i, j, weight) with teacher_i - teacher_j >= PAIR_MIN (i better, parent STM)."""
    fens, base, side, pi, pj, pw = [], [], [], [], [], []
    for r in parents:
        idx = []
        for c in r['children']:
            if c['teacher'] is None:
                continue
            b = Board(c['fen']); idx.append((len(fens), c['teacher']))
            fens.append(dict(fen=c['fen'])); base.append(scale_score(b.score)); side.append(r['side'])
        for a in range(len(idx)):
            for b2 in range(len(idx)):
                d = idx[a][1] - idx[b2][1]
                if d >= PAIR_MIN:
                    pi.append(idx[a][0]); pj.append(idx[b2][0]); pw.append(min(d, PAIR_CAP) / PAIR_CAP)
    return (inputs(fens), torch.tensor(base, dtype=torch.float32), torch.tensor(side, dtype=torch.float32),
            torch.tensor(pi), torch.tensor(pj), torch.tensor(pw, dtype=torch.float32))


def mirror(ids):
    ids = ids.clone(); valid = ids != 1260
    ids[valid] = ids[valid] // 90 * 90 + ids[valid] % 90 // 9 * 9 + 8 - ids[valid] % 9
    return ids


def fit(tag, seed, alpha, rows, validation, train_parents, val_parents, epochs=32):
    torch.set_num_threads(1); torch.manual_seed(seed); rng = np.random.default_rng(seed)
    out = OUT / 'training' / tag / str(seed); out.mkdir(parents=True, exist_ok=True)
    xx = inputs(rows); vx = inputs(validation)
    yy = torch.tensor([(r['cp_red'] - r['score'] * .625) / 400 for r in rows], dtype=torch.float32)
    base_train = [scale_score(r['score']) for r in rows]; base_val = [scale_score(r['score']) for r in validation]
    target = np.array([r['cp_red'] for r in validation]); train_y = np.array([r['cp_red'] for r in rows])
    cx, cbase, cside, pi, pj, pw = pair_data(train_parents) if alpha > 0 else (None,) * 6
    contract = dict(tag=tag, seed=seed, alpha=alpha, epochs=epochs, n_value=len(rows),
                    n_pairs=int(len(pi)) if alpha > 0 else 0, pair_rule=dict(min_cp=PAIR_MIN, cap_cp=PAIR_CAP, T_cp=T),
                    value_sha256=hashlib.sha256(json.dumps([r['fen'] for r in rows]).encode()).hexdigest(),
                    selection='min val-parent q_regret; max q_top1; min old-val calibrated MAE; earliest epoch',
                    code_sha256=digest(__file__))
    dump(out / 'config.json', contract)
    w = torch.nn.Parameter(torch.randn(1260, 32) * .055); v = torch.nn.Parameter(torch.randn(32) * .1)
    bias = torch.nn.Parameter(torch.full((32,), .35)); params = [w, v, bias]
    opt = torch.optim.Adam(params, lr=.0012); history = []; best = None
    steps = (len(rows) + 191) // 192
    pair_batch = (len(pi) + steps - 1) // steps if alpha > 0 else 0
    evaluator_cache = {}
    for epoch in range(epochs):
        begin = time.perf_counter(); order = rng.permutation(len(rows))
        porder = torch.from_numpy(rng.permutation(len(pi))) if alpha > 0 else None
        for k, offset in enumerate(range(0, len(order), 192)):
            batch = order[offset:offset + 192]; ids = xx[batch]
            flip = rng.random() < .5
            if flip:
                ids = mirror(ids)
            padded = torch.cat([w, torch.zeros(1, 32)], 0)
            z = (padded[ids].sum(2) + bias).clamp(0, 1)
            loss = torch.nn.functional.huber_loss((z[:, 0] - z[:, 1]) @ v, yy[batch], delta=1) + .00005 * (w * w).sum()
            if alpha > 0:
                sel = porder[k * pair_batch:(k + 1) * pair_batch]
                if len(sel):
                    a, b = pi[sel], pj[sel]
                    kids = torch.unique(torch.cat([a, b])); pos = torch.empty(len(cx), dtype=torch.long); pos[kids] = torch.arange(len(kids))
                    cid = mirror(cx[kids]) if flip else cx[kids]
                    zc = (padded[cid].sum(2) + bias).clamp(0, 1)
                    s = cside[kids] * (cbase[kids] + 400 * ((zc[:, 0] - zc[:, 1]) @ v))   # parent-STM cp
                    margin = (s[pos[a]] - s[pos[b]]) / T
                    loss = loss + alpha * (pw[sel] * torch.nn.functional.softplus(-margin)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        raw = quantize(params)
        pred = quant_predict(raw, vx, base_val); cal = calibration(quant_predict(raw, xx, base_train), train_y)
        stats = metrics(pred, target)
        rank = summarize(score_parents(Evaluator(raw), val_parents))
        stats.update(rank, epoch=epoch + 1, calibrated_mae=float(np.abs(pred * cal - target).mean()),
                     elapsed_seconds=time.perf_counter() - begin)
        key = [stats['q_regret'], -stats['q_top1'], stats['calibrated_mae'], epoch + 1]
        if best is None or key < best['key']:
            best = dict(key=key, metrics=stats, epoch=epoch + 1)
            (out / 'best.bin').write_bytes(raw)
            dump(out / 'best.json', dict(contract, **best, weight_sha256=digest(out / 'best.bin')))
        history.append(stats); dump(out / 'history.json', history)
        log(f'{tag} seed={seed} ep={epoch+1} q_regret={stats["q_regret"]:.2f} q_top1={stats["q_top1"]:.4f} '
            f'static_top1={stats["static_top1"]:.4f} MAE={stats["mae"]:.1f} ({stats["elapsed_seconds"]:.1f}s)')
    return best


def load_parents():
    data = json.loads((OUT / 'pairs_dataset.json').read_text(encoding='utf8'))
    return [r for r in data if r['split'] == 'train'], [r for r in data if r['split'] == 'val']


def select(prefix):
    cands = []
    for p in (OUT / 'training').glob(f'{prefix}*/*/best.json'):
        m = json.loads(p.read_text()); cands.append((m['key'], m['tag'], m['seed'], p.with_name('best.bin'), m))
    key, tag, seed, path, meta = min(cands)
    dest = OUT / 'selected' / f'{prefix}.bin'; dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(path.read_bytes())
    dump(dest.with_suffix('.json'), dict(meta, selected_from=[dict(tag=c[1], seed=c[2], key=c[0]) for c in cands],
                                         network_sha256=digest(dest)))
    log(f'SELECTED {prefix}: {tag} seed={seed} epoch={meta["epoch"]} key={key}')


def main():
    p = argparse.ArgumentParser(); p.add_argument('--config', choices=['rank', 'quiet', 'value'])
    p.add_argument('--alpha', type=float, default=1.0); p.add_argument('--seeds', type=int, nargs='+', default=[3160, 3161, 3162])
    p.add_argument('--epochs', type=int, default=32); p.add_argument('--select'); a = p.parse_args()
    if a.select:
        return select(a.select)
    rows, validation = value_rows(); train_parents, val_parents = load_parents()
    if a.config == 'quiet':
        before = len(rows); rows = [r for r in rows if quiet(r)]; alpha = 0.0; tag = 'quiet'
        log(f'quiet filter kept {len(rows)}/{before} value rows')
    elif a.config == 'value':
        alpha = 0.0; tag = 'value'
    else:
        alpha = a.alpha; tag = f'rank_a{a.alpha:g}'
    for seed in a.seeds:
        fit(tag, seed, alpha, rows, validation, train_parents, val_parents, a.epochs)


if __name__ == '__main__':
    main()
