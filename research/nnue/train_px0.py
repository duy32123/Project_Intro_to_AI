"""Train an XNET (engine/native/xnet.h) on px0 shards or on our Pikafish-labelled rows, then export and check it.
Net: features = eval32 piece-square ids (1260) per view, accumulator (1260 -> H) shared by both views,
     SCReLU clamp(x, 0, 1)^2, concat(side to move, opponent) -> B output buckets (B = 1 or 8, xnet_bucket).
     Output o is in units of cp/400: the engine returns 400 * o (xnet.quantize / xnet_eval).
Loss (bullet-style, sigmoid space): mean |sigmoid(o) - t| ^ power, power 2.5 by default.
  px0:  t = lam * result + (1 - lam) * q    (q = px0 search expectation, result = game result; both side to move)
  ours: t = sigmoid(cp_stm / 400)           (Pikafish depth-8 cp from research/nnue/data/train.pt)
Weights are clipped to +-1.98 after every step so the int16 accumulator cannot overflow. Left-right mirror augmentation.
The exported net is the LAST epoch (no checkpoint picking on validation). Metrics every epoch:
  px0 val MSE vs q and vs result (when px0 val shards exist), our val MSE vs sigmoid(cp/400),
  static move choice on our validation parents (regret cp / top1 vs Pikafish, as research/nnue/train.py).
python -B research/nnue/train_px0.py --name px0_1m --source px0 --positions 1000000 --lam 0.5
python -B research/nnue/train_px0.py --name ours_1m --source ours --positions 1000000
Output: research/nnue/runs/<name>/{net.bin, result.json, float.pt}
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
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import xnet  # noqa: E402

DATA = HERE / 'data'
EVAL_SETS = HERE / 'eval_sets'   # val.pt + val_children.pt (1.5 MB, in git; encode.py writes the same files to data/)
PAD_KING = 11340          # pad id in the shards (palace-king features, encode.py)
NPS = 1260                # eval32 features; row 1260 = padding (always zero)
CLIP = 1.98


def ps_ids(ids):
    """Palace-king ids (int16 [N, 2, 32], pad 11340) -> eval32 ids (int16, pad 1260)."""
    ids = ids.long()
    return torch.where(ids == PAD_KING, torch.full_like(ids, NPS), ids % NPS).to(torch.int16)


def mirror_table():
    t = torch.arange(NPS + 1); f = t[:NPS]; piece, sq = f // 90, f % 90
    t[:NPS] = piece * 90 + (sq // 9) * 9 + 8 - sq % 9
    return t


def material_bucket(ps):
    """xnet_bucket from the Red view ids: total rooks >= 3 -> +4, min(knights + cannons, 7) // 2."""
    kind = torch.where(ps[:, 0] == NPS, torch.full_like(ps[:, 0], -1), ps[:, 0].long() // 90)   # 0..13, -1 pad
    rooks = ((kind == 3) | (kind == 10)).sum(1); nc = ((kind == 1) | (kind == 4) | (kind == 8) | (kind == 11)).sum(1)
    return ((rooks >= 3).long() * 4 + nc.clamp(max=7) // 2).to(torch.int8)


def load_px0(split, limit, src, store='cpu'):
    """Shards -> one preallocated tensor set on `store` (no concatenation, so peak memory ~ the data itself: 34M positions
    = 4.4 GB of int16 ids). Each shard is memory-mapped, converted and copied, then dropped."""
    files = sorted(Path(src).glob(f'{split}_*.pt'))
    if not files: return None
    sizes = [len(torch.load(f, mmap=True)['side']) for f in files]
    n = min(sum(sizes), limit) if limit else sum(sizes)
    out = dict(ps=torch.empty((n, 2, 32), dtype=torch.int16, device=store), side=torch.empty(n, dtype=torch.int8, device=store),
               q=torch.empty(n, device=store), result=torch.empty(n, device=store), bucket=torch.empty(n, dtype=torch.int8, device=store))
    at = 0
    for f, k in zip(files, sizes):
        if at >= n: break
        d = torch.load(f, mmap=True); k = min(k, n - at); ps = ps_ids(d['ids'][:k])
        out['ps'][at:at + k] = ps.to(store); out['bucket'][at:at + k] = material_bucket(ps).to(store)
        for key in ('side', 'q', 'result'): out[key][at:at + k] = d[key][:k].to(store)
        at += k; del d, ps
    return out


def storage_for(n, dev, override):
    """Keep the training set on the GPU when it fits with ~2 GB to spare, else in RAM (batches are copied over)."""
    if override: return override
    if dev != 'cuda': return 'cpu'
    free, _ = torch.cuda.mem_get_info(); need = n * (128 + 1 + 4 + 4 + 1) + 2e9
    return 'cuda' if free > need else 'cpu'


def load_ours(name, limit=0):
    path = DATA / name
    if not path.exists() and (EVAL_SETS / name).exists(): path = EVAL_SETS / name
    d = torch.load(path)
    if limit: d = {k: v[:limit] for k, v in d.items()}
    out = dict(ps=ps_ids(d['ids']), side=d['side'], score=d['score'])
    if 'cp' in d: out['cp'] = d['cp']
    for k in ('parent', 'teacher'):
        if k in d: out[k] = d[k]
    return out


class XNetModel(torch.nn.Module):
    def __init__(self, width, buckets):
        super().__init__(); self.width, self.buckets = width, buckets
        self.ft_w = torch.nn.Parameter(torch.randn(NPS + 1, width) * .05)
        with torch.no_grad(): self.ft_w[NPS].zero_()
        self.ft_b = torch.nn.Parameter(torch.full((width,), .25))
        self.out_w = torch.nn.Parameter(torch.randn(buckets, 2 * width) / math.sqrt(2 * width))
        self.out_b = torch.nn.Parameter(torch.zeros(buckets))

    def forward(self, ps, side, bucket):
        """ps int64 [N, 2, 32] (view 0 Red, view 1 Black), side +-1 -> o (side to move, units of cp/400)."""
        n = len(ps)
        acc = F.embedding_bag(ps.view(2 * n, -1), self.ft_w, mode='sum', padding_idx=NPS).view(n, 2, -1) + self.ft_b
        act = acc.clamp(0, 1) ** 2
        red = (side > 0).unsqueeze(1)
        x = torch.cat([torch.where(red, act[:, 0], act[:, 1]), torch.where(red, act[:, 1], act[:, 0])], 1)
        b = bucket.long() if self.buckets > 1 else torch.zeros(n, dtype=torch.long, device=ps.device)
        return (x * self.out_w[b]).sum(1) + self.out_b[b]

    @torch.no_grad()
    def clip(self):
        self.ft_w.clamp_(-CLIP, CLIP); self.ft_w[NPS].zero_(); self.ft_b.clamp_(-CLIP, CLIP); self.out_w.clamp_(-CLIP, CLIP)

    @torch.no_grad()
    def load_blob(self, blob):
        """Start from an exported net (dequantised: int / QA, int / QB, int / (QA*QB))."""
        h, b, ft_w, ft_b, out_w, out_b = xnet.unpack(blob)
        assert (h, b) == (self.width, self.buckets), f'blob is width {h} buckets {b}'
        t = lambda a, sc: torch.tensor(a / sc, dtype=torch.float32, device=self.ft_w.device)
        self.ft_w[:NPS] = t(ft_w, xnet.QA); self.ft_w[NPS].zero_(); self.ft_b.copy_(t(ft_b, xnet.QA))
        self.out_w.copy_(t(out_w, xnet.QB)); self.out_b.copy_(t(out_b, xnet.QA * xnet.QB))

    def export(self):
        g = lambda t: t.detach().cpu().double().numpy()
        return xnet.quantize(g(self.ft_w[:NPS]), g(self.ft_b), g(self.out_w), g(self.out_b))


@torch.no_grad()
def predict(model, d, dev, bs=65536):
    out = []
    for i in range(0, len(d['side']), bs):
        ps = d['ps'][i:i + bs].to(dev).long(); side = d['side'][i:i + bs].to(dev)
        out.append(model(ps, side, material_bucket(ps)).float().cpu())
    return torch.cat(out)


def move_choice(o_stm, ch):
    """Child predictions (side to move of the child) -> parent choice; regret cp / top1 vs Pikafish teacher."""
    val = -o_stm.numpy(); parents = ch['parent'].numpy(); teacher = ch['teacher'].numpy(); reg = []; top = []
    order = np.argsort(parents, kind='stable'); parents, val, teacher = parents[order], val[order], teacher[order]
    cuts = np.flatnonzero(np.diff(parents)) + 1
    for x, y in zip(np.split(val, cuts), np.split(teacher, cuts)):
        chosen = x == x.max(); reg.append(y.max() - y[chosen].mean()); top.append(float(np.mean(y[chosen] == y.max())))
    return float(np.mean(reg)), float(np.mean(top)), len(reg)


def cells_from_ps(ps0):
    """Red-view eval32 ids -> our 90-cell board (Red positive)."""
    cells = [0] * 90
    for f in ps0.tolist():
        if f == NPS: continue
        kind, sq = divmod(f, 90); cells[sq] = (kind % 7 + 1) * (1 if kind < 7 else -1)
    return cells


def quantisation_check(model, blob, d, count=2000, seed=3160):
    """Python bit-exact twin of the engine (xnet.reference_eval) vs the float net on `count` positions, in cp."""
    m = xnet.unpack(blob); rng = np.random.default_rng(seed); idx = rng.choice(len(d['side']), min(count, len(d['side'])), replace=False)
    ps = d['ps'][idx].long(); side = d['side'][idx]; bucket = material_bucket(ps)
    boards = [cells_from_ps(ps[i, 0]) for i in range(len(idx))]
    assert [xnet.bucket_of(c) for c in boards] == bucket.tolist(), 'material_bucket != xnet_bucket'
    with torch.no_grad(): flt = (model.cpu()(ps, side, bucket) * 400).numpy()
    q = np.array([xnet.reference_eval(m, boards[i], int(side[i]), int(bucket[i]) if model.buckets > 1 else 0)
                  for i in range(len(idx))])
    err = np.abs(q - flt)
    return dict(positions=len(idx), mean_abs_cp=float(err.mean()), max_abs_cp=float(err.max()),
                eval_abs_p99_cp=float(np.quantile(np.abs(q), .99)), eval_abs_max_cp=float(np.abs(q).max()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--name', required=True); p.add_argument('--source', choices=['px0', 'ours'], required=True)
    p.add_argument('--px0', type=Path, default=DATA / 'px0', help='directory with train_NNN.pt / val_NNN.pt')
    p.add_argument('--positions', type=int, default=0, help='first N training positions (0 = all)')
    p.add_argument('--lam', type=float, default=0.5, help='px0 only: weight of the game result in the target')
    p.add_argument('--width', type=int, default=128); p.add_argument('--buckets', type=int, choices=[1, 8], default=1)
    p.add_argument('--epochs', type=int, default=12); p.add_argument('--batch', type=int, default=16384)
    p.add_argument('--lr', type=float, default=1e-3); p.add_argument('--power', type=float, default=2.5)
    p.add_argument('--init-blob', type=Path, help='start from this exported net (fine-tuning) instead of random weights')
    p.add_argument('--extra', type=Path, help='directory with extra shards (research/nnue/dagger.py build): train_000.pt, val_000.pt')
    p.add_argument('--extra-frac', type=float, default=0.1, help='share of every batch drawn from --extra (with replacement)')
    p.add_argument('--extra-lam', type=float, default=0.0, help='weight of the game result in the --extra target (0 = Pikafish only)')
    p.add_argument('--pct-start', type=float, default=.05, help='OneCycle warm-up share')
    p.add_argument('--store', choices=['cpu', 'cuda'], help='where the training set lives (default: GPU if it fits)')
    p.add_argument('--seed', type=int, default=3160); p.add_argument('--verify-dll', type=Path,
                   help='native build with the same width/buckets (xnet.py build --out ...): checks native == Python')
    a = p.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed); dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    t_start = time.perf_counter()
    if a.source == 'px0':
        files = sorted(Path(a.px0).glob('train_*.pt')); assert files, f'no shards in {a.px0}'
        total = sum(len(torch.load(f, mmap=True)['side']) for f in files); total = min(total, a.positions) if a.positions else total
        store = storage_for(total, dev, a.store)
        tr = load_px0('train', a.positions, a.px0, store)
        y = (a.lam * tr['result'] + (1 - a.lam) * tr['q']).float(); bucket = tr['bucket']; del tr['q'], tr['result']
    else:
        tr = load_ours('train.pt', a.positions); store = storage_for(len(tr['side']), dev, a.store)
        tr = {k: v.to(store) for k, v in tr.items()}
        y = torch.sigmoid(tr['cp'] * tr['side'].float() / 400); bucket = material_bucket(tr['ps'])
    pv = load_px0('val', 200_000, a.px0) if a.px0.exists() else None
    have_ours = all((DATA / f).exists() or (EVAL_SETS / f).exists() for f in ('val.pt', 'val_children.pt'))
    ov = load_ours('val.pt') if have_ours else None; ch = load_ours('val_children.pt') if have_ours else None
    if not have_ours: print('note: our validation sets not found; skipping ours_val_mse and static move choice', flush=True)
    n = len(tr['side']); ps = tr['ps']; side = tr['side']
    ex = load_px0('train', 0, a.extra, store) if a.extra else None; exv = load_px0('val', 0, a.extra) if a.extra else None
    k_extra = int(round(a.batch * a.extra_frac)) if ex is not None else 0; main_bs = a.batch - k_extra
    if ex is not None:
        ye = (a.extra_lam * ex['result'] + (1 - a.extra_lam) * ex['q']).float()
        print(f'extra: {len(ex["side"])} train positions from {a.extra}, {k_extra} per batch of {a.batch}', flush=True)
    mir = mirror_table().to(dev)
    model = XNetModel(a.width, a.buckets).to(dev)
    if a.init_blob: model.load_blob(a.init_blob.read_bytes()); print(f'init from {a.init_blob}', flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    steps = a.epochs * math.ceil(n / main_bs); sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=a.pct_start)
    def extra_metrics(st):
        if exv is not None:
            pe = torch.sigmoid(predict(model, exv, dev))
            st.update(extra_val_mse_q=float(((pe - exv['q']) ** 2).mean()), extra_val_mse_result=float(((pe - exv['result']) ** 2).mean()))
    if a.init_blob:
        model.eval(); st0 = dict(epoch=0)
        if pv is not None:
            pp = torch.sigmoid(predict(model, pv, dev)); st0['px0_val_mse_q'] = float(((pp - pv['q']) ** 2).mean())
        extra_metrics(st0); print(json.dumps(st0), flush=True)
    out = HERE / 'runs' / a.name; out.mkdir(parents=True, exist_ok=True); hist = []
    print(f'{a.name}: {a.source} {n} positions, width {a.width}, buckets {a.buckets}, lam {a.lam if a.source == "px0" else "-"}, '
          f'compute {dev}, data in {store}', flush=True)
    for ep in range(1, a.epochs + 1):
        t0 = time.perf_counter(); model.train(); order = torch.randperm(n, device=store); total = 0.
        for i in range(0, n, main_bs):
            bi = order[i:i + main_bs]; x = ps[bi].to(dev, non_blocking=True).long()
            sd, bk, yy = side[bi].to(dev), bucket[bi].to(dev), y[bi].to(dev)
            if k_extra:
                ei = torch.randint(len(ex['side']), (k_extra,), device=store)
                x = torch.cat([x, ex['ps'][ei].to(dev).long()]); sd = torch.cat([sd, ex['side'][ei].to(dev)])
                bk = torch.cat([bk, ex['bucket'][ei].to(dev)]); yy = torch.cat([yy, ye[ei].to(dev)])
            if torch.rand(()) < .5: x = mir[x]
            o = model(x, sd, bk)
            loss = (torch.sigmoid(o) - yy).abs().pow(a.power).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); model.clip(); total += float(loss.detach()) * len(bi)
        model.eval(); st = dict(epoch=ep, train_loss=total / n)
        if pv is not None:
            pp = torch.sigmoid(predict(model, pv, dev))
            st.update(px0_val_mse_q=float(((pp - pv['q']) ** 2).mean()), px0_val_mse_result=float(((pp - pv['result']) ** 2).mean()))
        if ov is not None:
            po = torch.sigmoid(predict(model, ov, dev))
            st['ours_val_mse'] = float(((po - torch.sigmoid(ov['cp'] * ov['side'].float() / 400)) ** 2).mean())
            st['static_regret'], st['static_top1'], st['parents'] = move_choice(predict(model, ch, dev), ch)
        extra_metrics(st)
        st['seconds'] = round(time.perf_counter() - t0, 1); hist.append(st); print(json.dumps(st), flush=True)
    blob = model.export(); (out / 'net.bin').write_bytes(blob); torch.save(model.state_dict(), out / 'float.pt')
    qc = quantisation_check(model, blob, pv if pv is not None else ov); print('quantisation', json.dumps(qc), flush=True)
    res = dict(config={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}, train_positions=n, final=hist[-1],
               history=hist, quantisation=qc, blob=str((out / 'net.bin').relative_to(ROOT)), blob_bytes=len(blob),
               seconds=round(time.perf_counter() - t_start))
    if a.verify_dll:
        res['native_checks'] = xnet.verify(a.width, blob, a.buckets, dll=a.verify_dll)
    (out / 'result.json').write_text(json.dumps(res, indent=1))
    print('DONE', a.name, json.dumps(hist[-1]), flush=True)


if __name__ == '__main__':
    main()
