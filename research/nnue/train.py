"""XQ-NNUE offline study (float, GPU). Same data for every variant; compare on validation MAE and static move choice
on the validation parents (regret / top1 vs Pikafish depth 8).
  --features ps     eval32 features (id % 1260)         --features king  palace-king features (11,340)
  --head diff       E-like: (clip(acc_red) - clip(acc_black)) . v, Red perspective
  --head stm        cat(clip(acc_stm), clip(acc_nstm)) -> [hidden ClippedReLU] -> 1, side-to-move perspective
  --buckets 9       output layer chosen by 3*advisors + elephants of the side to move (stm head only)
  --residual 1      prediction = 5/8 N + 400 * out (as cell E);  0 = 400 * out alone
  --factor 1        king features only: weight(k, f) = shared(f) + delta(k, f), so every king cell learns from all data
python -B research/nnue/train.py --name kingH128 --features king --width 128 --head stm --hidden 16 --buckets 9
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'
PAD = 11340


def mirror_table():
    t = torch.arange(PAD + 1)
    ids = t[:PAD]; k, rest = ids // 1260, ids % 1260; piece, sq = rest // 90, rest % 90
    kr, kc = k // 3, k % 3; r, c = sq // 9, sq % 9
    t[:PAD] = (kr * 3 + 2 - kc) * 1260 + piece * 90 + r * 9 + 8 - c
    return t


class Net(torch.nn.Module):
    def __init__(self, a):
        super().__init__(); self.a = a
        n = PAD if a.features == 'king' else 1260
        self.emb = torch.nn.Parameter(torch.randn(n + 1, a.width) * .055)
        with torch.no_grad(): self.emb[n].zero_()
        if a.factor:
            assert a.features == 'king'
            self.shared = torch.nn.Parameter(torch.randn(1261, a.width) * .055)
            with torch.no_grad(): self.emb.mul_(0.1); self.shared[1260].zero_()
        self.bias = torch.nn.Parameter(torch.full((a.width,), .35))
        if a.head == 'diff':
            self.v = torch.nn.Parameter(torch.randn(a.width) * .1)
        else:
            inp = 2 * a.width
            if a.hidden:
                self.l1 = torch.nn.Linear(inp, a.hidden * a.buckets); inp = a.hidden
            self.out = torch.nn.Linear(inp, a.buckets)

    def forward(self, ids, side, bucket):
        n = self.emb.shape[0] - 1
        if self.a.features == 'ps': ids = torch.where(ids == PAD, torch.full_like(ids, n), ids % 1260)
        e = self.emb[ids]
        if self.a.factor: e = e + self.shared[torch.where(ids == PAD, torch.full_like(ids, 1260), ids % 1260)]
        acc = (e.sum(2) + self.bias).clamp(0, 1)           # (B, 2, W): view 0 Red, view 1 Black
        if self.a.head == 'diff':
            return (acc[:, 0] - acc[:, 1]) @ self.v                      # Red perspective
        red = (side > 0).unsqueeze(1)
        stm = torch.where(red, acc[:, 0], acc[:, 1]); nstm = torch.where(red, acc[:, 1], acc[:, 0])
        x = torch.cat([stm, nstm], 1); b = bucket.long() if self.a.buckets > 1 else torch.zeros_like(bucket, dtype=torch.long)
        if self.a.hidden:
            h = self.l1(x).view(len(x), self.a.buckets, self.a.hidden)
            x = h[torch.arange(len(x)), b].clamp(0, 1)
            # one shared output per bucket on top of the bucket's hidden layer
        out = self.out(x)[torch.arange(len(x)), b]
        return out * side.float()                                       # side to move -> Red perspective


def predict(net, d, a, dev, bs=65536):
    out = []
    with torch.no_grad():
        for i in range(0, len(d['side']), bs):
            ids = d['ids'][i:i + bs].to(dev).long(); side = d['side'][i:i + bs].to(dev); bucket = d['bucket'][i:i + bs].to(dev)
            o = net(ids, side, bucket) * 400
            if a.residual: o = o + torch.trunc(d['score'][i:i + bs].to(dev).float() * 5 / 8)
            out.append(o.cpu())
    return torch.cat(out).numpy()


def move_choice(pred_red, ch):
    """Child predictions (Red) -> parent-side choice per parent; regret/top1 vs teacher (parent side)."""
    side_child = ch['side'].numpy(); val = -side_child * pred_red          # parent side = -child side
    parents = ch['parent'].numpy(); teacher = ch['teacher'].numpy(); reg = []; top = []
    for p in np.unique(parents):
        m = parents == p; y = teacher[m]; x = val[m]
        chosen = x == x.max(); reg.append(y.max() - y[chosen].mean()); top.append(float(np.mean(y[chosen] == y.max())))
    return float(np.mean(reg)), float(np.mean(top)), len(reg)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True); p.add_argument('--features', choices=['ps', 'king'], default='king')
    p.add_argument('--width', type=int, default=32); p.add_argument('--head', choices=['diff', 'stm'], default='stm')
    p.add_argument('--hidden', type=int, default=0); p.add_argument('--buckets', type=int, default=1)
    p.add_argument('--residual', type=int, default=1); p.add_argument('--factor', type=int, default=0); p.add_argument('--epochs', type=int, default=24)
    p.add_argument('--batch', type=int, default=1024); p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--l2', type=float, default=5e-5); p.add_argument('--seed', type=int, default=3160)
    a = p.parse_args(); assert a.head == 'stm' or a.buckets == 1
    torch.manual_seed(a.seed); np.random.seed(a.seed); dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    tr = torch.load(DATA / 'train.pt'); va = torch.load(DATA / 'val.pt'); ch = torch.load(DATA / 'val_children.pt')
    n = len(tr['side']); ids = tr['ids'].to(dev); side = tr['side'].to(dev); bucket = tr['bucket'].to(dev)
    base = torch.trunc(tr['score'].float() * 5 / 8).to(dev) if a.residual else torch.zeros(n, device=dev)
    y = ((tr['cp'].to(dev) - base) / 400)
    mir = mirror_table().to(dev)
    net = Net(a).to(dev); opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    out = HERE / 'runs' / a.name; out.mkdir(parents=True, exist_ok=True); hist = []; best = None
    for ep in range(1, a.epochs + 1):
        t0 = time.perf_counter(); net.train(); order = torch.randperm(n, device=dev)
        for i in range(0, n, a.batch):
            bi = order[i:i + a.batch]; x = ids[bi].long()
            if torch.rand(()) < .5: x = mir[x]
            loss = torch.nn.functional.huber_loss(net(x, side[bi], bucket[bi]), y[bi], delta=1) + a.l2 * (net.emb ** 2).sum()
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step(); net.eval()
        pv = predict(net, va, a, dev); mae = float(np.abs(pv - va['cp'].numpy()).mean())
        reg, top, npar = move_choice(predict(net, ch, a, dev), ch)
        st = dict(epoch=ep, val_mae=mae, static_regret=reg, static_top1=top, parents=npar, seconds=time.perf_counter() - t0)
        hist.append(st); print(json.dumps(st), flush=True)
        if best is None or reg < best['static_regret']: best = st; torch.save(net.state_dict(), out / 'best.pt')
    params = sum(p.numel() for p in net.parameters())
    (out / 'result.json').write_text(json.dumps(dict(config=vars(a), params=params, train_rows=n, best=best, history=hist), indent=1))
    print('BEST', a.name, json.dumps(best), 'params', params, flush=True)


if __name__ == '__main__':
    main()
