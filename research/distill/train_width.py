"""2x2 capacity/data study. Fixed: piece-square features, residual on 5/8 N, Huber cp loss, quiet filter,
teacher depth 8, seeds, selection rule (min val-parent q-regret; max q-top1; min old-val MAE; earliest epoch).
Cells: A=32/current  B=64/current  C=32/expanded  D=64/expanded  E=32/expanded+expanded2 (~1M, diverse sources)
E encodes features once (python -B research/distill/train_width.py --prepare E) so seeds can run as separate processes.
python -B research/distill/train_width.py --cell A
python -B research/distill/train_width.py --select
v2 (window selection): --cell D --tag v2 saves every epoch blob under width_v2/; --select2 applies
WINDOW_RULE to the v2 histories (warm-up epochs excluded, q metrics smoothed over a centred window).
"""
import argparse
import json
import time
import numpy as np
import torch
from dcommon import OUT, dump, digest, log
from common import scale_score, calibration, metrics
from train import inputs
from train_rank import value_rows, quiet, mirror, load_parents
from native_eval import score_parents, summarize
from netw import Net, QSearch, quantize

CELLS = dict(A=(32, 'current'), B=(64, 'current'), C=(32, 'expanded'), D=(64, 'expanded'), E=(32, 'expanded2'))


def rows_for(data):
    train, val = value_rows()
    if data in ('expanded', 'expanded2'):
        extra = json.loads((OUT / 'expanded_rows.json').read_text(encoding='utf8'))
        train = train + extra
    if data == 'expanded2':
        train = train + json.loads((OUT / 'expanded2_rows.json').read_text(encoding='utf8'))
    return [r for r in train if quiet(r)], val


def predict_train(net, xx, base):
    if xx.dtype == torch.int64: return net.predict(xx.numpy(), base)
    out = []   # chunked for the int16 prepared matrix (memory); same values
    for i in range(0, len(xx), 20000):
        out.append(np.asarray(net.predict(xx[i:i + 20000].long().numpy(), base[i:i + 20000])))
    return np.concatenate(out)


def prepare(cell):
    width, data = CELLS[cell]; rows, _ = rows_for(data)
    xx = inputs(rows).to(torch.int16)
    yy = torch.tensor([(r['cp_red'] - r['score'] * .625) / 400 for r in rows], dtype=torch.float32)
    base = np.array([scale_score(r['score']) for r in rows], dtype=np.float64); train_y = np.array([r['cp_red'] for r in rows])
    path = OUT / f'width_{cell}_prepared.pt'
    torch.save(dict(xx=xx, yy=yy, base_train=base, train_y=train_y), path)
    log(f'prepared cell {cell}: {len(rows)} quiet value rows -> {path.name}')


def fit(cell, seed, rows, validation, val_parents, width, epochs=32, tag=''):
    torch.set_num_threads(1); torch.manual_seed(seed); rng = np.random.default_rng(seed)
    out = OUT / ('width_' + tag if tag else 'width') / cell / str(seed); out.mkdir(parents=True, exist_ok=True)
    if isinstance(rows, dict):   # prepared arrays (cell E): identical values, int16 storage
        xx = rows['xx']; yy = rows['yy']; base_train = rows['base_train']; train_y = rows['train_y']; n_value = len(train_y)
    else:
        xx = inputs(rows); n_value = len(rows)
        yy = torch.tensor([(r['cp_red'] - r['score'] * .625) / 400 for r in rows], dtype=torch.float32)
        base_train = [scale_score(r['score']) for r in rows]; train_y = np.array([r['cp_red'] for r in rows])
    vx = inputs(validation); base_val = [scale_score(r['score']) for r in validation]
    target = np.array([r['cp_red'] for r in validation])
    contract = dict(cell=cell, width=width, seed=seed, epochs=epochs, n_value=n_value, code_sha256=digest(__file__),
                    selection='min val-parent q_regret; max q_top1; min old-val calibrated MAE; earliest epoch')
    dump(out / 'config.json', contract)
    w = torch.nn.Parameter(torch.randn(1260, width) * .055); v = torch.nn.Parameter(torch.randn(width) * .1)
    bias = torch.nn.Parameter(torch.full((width,), .35)); params = [w, v, bias]
    opt = torch.optim.Adam(params, lr=.0012); history = []; best = None
    for epoch in range(epochs):
        begin = time.perf_counter(); order = rng.permutation(n_value)
        for offset in range(0, len(order), 192):
            batch = order[offset:offset + 192]; ids = xx[batch].long()
            if rng.random() < .5:
                ids = mirror(ids)
            padded = torch.cat([w, torch.zeros(1, width)], 0)
            z = (padded[ids].sum(2) + bias).clamp(0, 1)
            loss = torch.nn.functional.huber_loss((z[:, 0] - z[:, 1]) @ v, yy[batch], delta=1) + .00005 * (w * w).sum()
            opt.zero_grad(); loss.backward(); opt.step()
        raw = quantize(params); net = Net(raw)
        pred = net.predict(vx.numpy(), base_val); cal = calibration(predict_train(net, xx, base_train), train_y)
        stats = metrics(pred, target)
        stats.update(summarize(score_parents(QSearch(net), val_parents)), epoch=epoch + 1,
                     calibrated_mae=float(np.abs(pred * cal - target).mean()), elapsed_seconds=time.perf_counter() - begin)
        if tag:
            (out / 'epochs').mkdir(exist_ok=True); (out / 'epochs' / f'ep{epoch + 1:02d}.bin').write_bytes(raw)
        key = [stats['q_regret'], -stats['q_top1'], stats['calibrated_mae'], epoch + 1]
        if best is None or key < best['key']:
            best = dict(key=key, metrics=stats, epoch=epoch + 1)
            (out / 'best.bin').write_bytes(raw)
            dump(out / 'best.json', dict(contract, **best, weight_sha256=digest(out / 'best.bin')))
        history.append(stats); dump(out / 'history.json', history)
        log(f'{cell} w={width} seed={seed} ep={epoch+1} q_regret={stats["q_regret"]:.2f} q_top1={stats["q_top1"]:.4f} '
            f'MAE={stats["mae"]:.1f} ({stats["elapsed_seconds"]:.1f}s)')
    return best


def select():
    for cell in CELLS:
        cands = []
        for p in (OUT / 'width' / cell).glob('*/best.json'):
            m = json.loads(p.read_text()); cands.append((m['key'], m['seed'], p.with_name('best.bin'), m))
        if not cands: continue
        key, seed, path, meta = min(cands, key=lambda c: (c[0], c[1]))
        dest = OUT / 'selected' / f'cell{cell}.bin'; dest.write_bytes(path.read_bytes())
        dump(dest.with_suffix('.json'), dict(meta, selected_from=[dict(seed=c[1], key=c[0]) for c in cands], network_sha256=digest(dest)))
        log(f'SELECTED cell {cell}: seed={seed} epoch={meta["epoch"]} key={key}')


WARMUP = 8    # epochs 1..WARMUP are never selectable
HALF = 2      # centred window: epoch e uses epochs e-2..e+2 (truncated at the end)
WINDOW_RULE = (f'exclude epochs <= {WARMUP}; per epoch take mean q_regret and mean q_top1 over epochs e-{HALF}..e+{HALF}; '
               'min mean q_regret; max mean q_top1; min calibrated MAE of epoch e; earliest epoch; lowest seed')


def select2(tag='v2'):
    for cell in CELLS:
        cands = []
        for p in sorted((OUT / f'width_{tag}' / cell).glob('*/history.json')):
            h = json.loads(p.read_text()); seed = int(p.parent.name)
            for i, st in enumerate(h):
                e = st['epoch']
                if e <= WARMUP: continue
                win = [x for x in h if abs(x['epoch'] - e) <= HALF]
                key = [float(np.mean([x['q_regret'] for x in win])), -float(np.mean([x['q_top1'] for x in win])),
                       st['calibrated_mae'], e, seed]
                cands.append((key, seed, e, st, len(win)))
        if not cands: continue
        key, seed, e, st, n = min(cands, key=lambda c: c[0])
        src = OUT / f'width_{tag}' / cell / str(seed) / 'epochs' / f'ep{e:02d}.bin'
        dest = OUT / 'selected' / f'cell{cell}_{tag}.bin'; dest.write_bytes(src.read_bytes())
        cfg = json.loads((src.parent.parent / 'config.json').read_text())
        per_seed = {}
        for c in cands:
            if c[1] not in per_seed or c[0] < per_seed[c[1]][0]: per_seed[c[1]] = (c[0], c[2])
        dump(dest.with_suffix('.json'), dict(cfg, selection=WINDOW_RULE, seed=seed, epoch=e, window_epochs=n,
             window_q_regret=key[0], window_q_top1=-key[1], metrics=st, source=str(src.relative_to(OUT)),
             best_per_seed={s: dict(epoch=v[1], window_q_regret=v[0][0], window_q_top1=-v[0][1]) for s, v in per_seed.items()},
             network_sha256=digest(dest)))
        log(f'SELECTED2 cell {cell}: seed={seed} epoch={e} window q_regret={key[0]:.2f} q_top1={-key[1]:.4f} '
            f'(epoch q_regret={st["q_regret"]:.2f} MAE={st["mae"]:.1f})')


def main():
    p = argparse.ArgumentParser(); p.add_argument('--cell', choices=list(CELLS)); p.add_argument('--select', action='store_true')
    p.add_argument('--select2', action='store_true'); p.add_argument('--tag', default='')
    p.add_argument('--prepare', choices=['E'])
    p.add_argument('--seeds', type=int, nargs='+', default=[3160, 3161, 3162]); a = p.parse_args()
    if a.select:
        return select()
    if a.select2:
        return select2()
    if a.prepare:
        return prepare(a.prepare)
    width, data = CELLS[a.cell]; _, val_parents = load_parents()
    if a.cell == 'E':
        rows = torch.load(OUT / 'width_E_prepared.pt', weights_only=False); validation = value_rows()[1]
        log(f'cell E: width {width}, data {data}, {len(rows["train_y"])} quiet value rows (prepared)')
    else:
        rows, validation = rows_for(data)
        log(f'cell {a.cell}: width {width}, data {data}, {len(rows)} quiet value rows')
    for seed in a.seeds:
        fit(a.cell, seed, rows, validation, val_parents, width, tag=a.tag)


if __name__ == '__main__':
    main()
