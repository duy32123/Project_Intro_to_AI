"""Pilot for a xiangqi-specific NNUE input: piece-square features relative to the own king's palace cell.

The king never leaves its 3x3 palace, so "piece p on square s, own king on cell k" has only 9 x 1260 = 11,340 ids
(6 x 1260 if left-right mirror pairs are folded), versus 64 x 640 = 40,960 for chess HalfKP. The px0 shards already
store these ids (encode.py: id = k * 1260 + eval32 id, pad 11340); the current XNET keeps only id % 1260.

Two nets are trained with the same data, seed, schedule and loss as research/nnue/train_px0.py (lam 0.5, power 2.5,
OneCycle lr 1e-3, batch 16384, left-right mirror augmentation, width 128, 1 output bucket):
  plain  : W[f]                    (1260 ids, the current XNET)
  palace : W[f] + V[k, f]          (factorised: V starts at 0, so step 0 equals plain; V learns the king-dependent part)
Only offline metrics (px0 val MSE vs q / result, our val MSE, static move choice). Offline metrics did not predict Elo
in job 3, so this is evidence for the idea, not a verdict. No engine support yet (needs xnet.h: per-view king cell,
full accumulator refresh of that view when its king moves).
python -B research/nnue/train_palace.py --features palace --name palace_x128 [--positions N] [--epochs 10]
Output: research/nnue/runs/<name>/{result.json, float.pt}; result.json is also copied to research/team_jobs/results/palace/
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train_px0 import DATA, EVAL_SETS, NPS, PAD_KING, CLIP, mirror_table, move_choice  # noqa: E402


def load_raw(split, limit, src, store):
    """px0 shards -> raw palace ids (int16 [N, 2, 32], pad 11340), side, q, result."""
    files = sorted(Path(src).glob(f'{split}_*.pt'))
    if not files: return None
    sizes = [len(torch.load(f, mmap=True)['side']) for f in files]
    n = min(sum(sizes), limit) if limit else sum(sizes)
    out = dict(ids=torch.empty((n, 2, 32), dtype=torch.int16, device=store), side=torch.empty(n, dtype=torch.int8, device=store),
               q=torch.empty(n, device=store), result=torch.empty(n, device=store))
    at = 0
    for f, k in zip(files, sizes):
        if at >= n: break
        d = torch.load(f, mmap=True); k = min(k, n - at)
        for key in ('ids', 'side', 'q', 'result'): out[key][at:at + k] = d[key][:k].to(store)
        at += k; del d
    return out


def load_ours_raw(name):
    path = DATA / name if (DATA / name).exists() else EVAL_SETS / name
    d = torch.load(path); out = dict(ids=d['ids'].to(torch.int16), side=d['side'])
    for k in ('cp', 'parent', 'teacher'):
        if k in d: out[k] = d[k]
    return out


def palace_mirror_table():
    """Raw id k*1260+f -> mirrored id: palace cell column flipped (k -> 3*(k//3) + 2 - k%3), f mirrored as eval32."""
    t = torch.arange(PAD_KING + 1); m = mirror_table()
    k, f = t[:PAD_KING] // NPS, t[:PAD_KING] % NPS
    t[:PAD_KING] = (3 * (k // 3) + 2 - k % 3) * NPS + m[f]
    return t


class Net(torch.nn.Module):
    def __init__(self, width, palace):
        super().__init__(); self.palace = palace
        self.base = torch.nn.Parameter(torch.randn(NPS + 1, width) * .05)
        with torch.no_grad(): self.base[NPS].zero_()
        if palace: self.king = torch.nn.Parameter(torch.zeros(PAD_KING + 1, width))
        self.ft_b = torch.nn.Parameter(torch.full((width,), .25))
        self.out_w = torch.nn.Parameter(torch.randn(2 * width) / math.sqrt(2 * width)); self.out_b = torch.nn.Parameter(torch.zeros(()))

    def forward(self, ids, side):
        """ids int64 raw palace ids [N, 2, 32] (view 0 Red, view 1 Black); side +-1 -> output for the side to move."""
        n = len(ids); flat = ids.view(2 * n, -1)
        f = torch.where(flat == PAD_KING, torch.full_like(flat, NPS), flat % NPS)
        acc = F.embedding_bag(f, self.base, mode='sum', padding_idx=NPS)
        if self.palace: acc = acc + F.embedding_bag(flat, self.king, mode='sum', padding_idx=PAD_KING)
        act = (acc.view(n, 2, -1) + self.ft_b).clamp(0, 1) ** 2
        red = (side > 0).unsqueeze(1)
        x = torch.cat([torch.where(red, act[:, 0], act[:, 1]), torch.where(red, act[:, 1], act[:, 0])], 1)
        return x @ self.out_w + self.out_b

    @torch.no_grad()
    def clip(self):
        self.base.clamp_(-CLIP, CLIP); self.base[NPS].zero_(); self.ft_b.clamp_(-CLIP, CLIP); self.out_w.clamp_(-CLIP, CLIP)
        if self.palace: self.king.clamp_(-CLIP, CLIP); self.king[PAD_KING].zero_()


@torch.no_grad()
def predict(model, ids, side, dev, bs=65536):
    return torch.cat([model(ids[i:i + bs].to(dev).long(), side[i:i + bs].to(dev)).float().cpu() for i in range(0, len(side), bs)])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--name', required=True); p.add_argument('--features', choices=['plain', 'palace'], required=True)
    p.add_argument('--px0', type=Path, default=DATA / 'px0'); p.add_argument('--positions', type=int, default=0)
    p.add_argument('--lam', type=float, default=0.5); p.add_argument('--width', type=int, default=128)
    p.add_argument('--epochs', type=int, default=10); p.add_argument('--batch', type=int, default=16384)
    p.add_argument('--lr', type=float, default=1e-3); p.add_argument('--power', type=float, default=2.5)
    p.add_argument('--seed', type=int, default=3160); p.add_argument('--store', choices=['cpu', 'cuda'])
    a = p.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed); dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    t_start = time.perf_counter()
    store = a.store or ('cuda' if dev == 'cuda' else 'cpu')
    tr = load_raw('train', a.positions, a.px0, store); assert tr is not None, f'no shards in {a.px0}'
    y = (a.lam * tr['result'] + (1 - a.lam) * tr['q']).float(); ids, side = tr['ids'], tr['side']; n = len(side)
    del tr['q'], tr['result']
    pv = load_raw('val', 200_000, a.px0, 'cpu')
    ov = load_ours_raw('val.pt'); ch = load_ours_raw('val_children.pt')
    mir = palace_mirror_table().to(dev)
    model = Net(a.width, a.features == 'palace').to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    steps = a.epochs * math.ceil(n / a.batch); sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=.05)
    out = HERE / 'runs' / a.name; out.mkdir(parents=True, exist_ok=True); hist = []
    print(f'{a.name}: features {a.features}, {n} px0 positions, width {a.width}, compute {dev}, data in {store}', flush=True)
    for ep in range(1, a.epochs + 1):
        t0 = time.perf_counter(); model.train(); order = torch.randperm(n, device=store); total = 0.
        for i in range(0, n, a.batch):
            bi = order[i:i + a.batch]; x = ids[bi].to(dev, non_blocking=True).long()
            if torch.rand(()) < .5: x = mir[x]
            o = model(x, side[bi].to(dev))
            loss = (torch.sigmoid(o) - y[bi].to(dev)).abs().pow(a.power).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); model.clip(); total += float(loss.detach()) * len(bi)
        model.eval(); st = dict(epoch=ep, train_loss=total / n)
        pp = torch.sigmoid(predict(model, pv['ids'], pv['side'], dev))
        st.update(px0_val_mse_q=float(((pp - pv['q']) ** 2).mean()), px0_val_mse_result=float(((pp - pv['result']) ** 2).mean()))
        po = torch.sigmoid(predict(model, ov['ids'], ov['side'], dev))
        st['ours_val_mse'] = float(((po - torch.sigmoid(ov['cp'] * ov['side'].float() / 400)) ** 2).mean())
        st['static_regret'], st['static_top1'], st['parents'] = move_choice(predict(model, ch['ids'], ch['side'], dev), ch)
        st['seconds'] = round(time.perf_counter() - t0, 1); hist.append(st); print(json.dumps(st), flush=True)
    res = dict(config={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}, train_positions=n, final=hist[-1],
               history=hist, parameters=sum(x.numel() for x in model.parameters()), seconds=round(time.perf_counter() - t_start))
    torch.save(model.state_dict(), out / 'float.pt'); (out / 'result.json').write_text(json.dumps(res, indent=1))
    send = HERE.parents[1] / 'research/team_jobs/results/palace'; send.mkdir(parents=True, exist_ok=True)   # small copy for git
    (send / f'{a.name}.json').write_text(json.dumps(res, indent=1))
    print('DONE', a.name, json.dumps(hist[-1]), flush=True)


if __name__ == '__main__':
    main()
