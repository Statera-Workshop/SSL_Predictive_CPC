"""reprs.py - representation learning on Crop36, first-pass convergence check (S).

    python p1/reprs.py --model cpc        # cpc | graphmae
Eval: linear probe (36 classes) on frozen features; "chance" = the same probe on the randomly initialised network
(the S rule needs better than random, not better than other methods). Pass: loss decreased and probe > chance.
  cpc       CPC (van den Oord et al. 2018), image version: 7 x 7 grid of 16 px patches (stride 8), patch encoder,
            GRU context down the rows, InfoNCE on the next 3 rows, negatives from the batch
  graphmae  GraphMAE (Hou et al. 2022): kNN graph (k 10, cosine) over all Crop36 crops with 64-d PCA pixel
            features; 50 % node features masked, 2-layer GCN encoder, re-mask, 1-layer GCN decoder, scaled cosine
            error (gamma 2). Workshop: GCN instead of GAT
"""
import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Run, device, linear_probe, load_crops, loss_decreased, seed_all  # noqa: E402


class PatchEnc(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        self.n = nn.Sequential(nn.Conv2d(1, 64, 3, 1, 1), nn.ReLU(), nn.Conv2d(64, 64, 3, 2, 1), nn.ReLU(),
                               nn.Conv2d(64, 128, 3, 2, 1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                               nn.Linear(128, d))

    def forward(self, x):                                       # x [B, 1, 64, 64] -> [B, 7, 7, d]
        p = x.unfold(2, 16, 8).unfold(3, 16, 8)                  # [B, 1, 7, 7, 16, 16]
        b = x.shape[0]
        z = self.n(p.permute(0, 2, 3, 1, 4, 5).reshape(-1, 1, 16, 16))
        return z.view(b, 7, 7, -1)


class CPC(nn.Module):
    def __init__(self, d=128, k=3):
        super().__init__()
        self.enc, self.k = PatchEnc(d), k
        self.gru = nn.GRU(d, d, batch_first=True)
        self.W = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(k)])

    def loss(self, x):
        z = self.enc(x)                                          # [B, R, C, d]
        b, r, c, d = z.shape
        ctx, _ = self.gru(z.permute(0, 2, 1, 3).reshape(b * c, r, d))      # down the rows, per column
        ctx = ctx.view(b, c, r, d).permute(0, 2, 1, 3)
        tot = 0
        for k, W in enumerate(self.W, 1):
            pred = W(ctx[:, : r - k]).reshape(-1, d)             # [(B*(R-k)*C), d]
            tgt = z[:, k:].reshape(-1, d)
            logits = pred @ tgt.T
            tot = tot + F.cross_entropy(logits, torch.arange(len(pred), device=x.device))
        return tot / len(self.W)

    @torch.no_grad()
    def feats(self, x):
        return torch.cat([self.enc(x[i:i + 1000]).mean((1, 2)) for i in range(0, len(x), 1000)])


def knn_graph(f, k=10):
    fn = F.normalize(f, dim=1)
    idx = []
    for i in range(0, len(f), 4096):
        s = fn[i:i + 4096] @ fn.T
        s[torch.arange(len(s)), torch.arange(i, i + len(s))] = -2
        idx.append(s.topk(k, dim=1).indices)
    nbr = torch.cat(idx)
    n = len(f)
    row = torch.arange(n, device=f.device).repeat_interleave(k)
    col = nbr.flatten()
    row, col = torch.cat([row, col, torch.arange(n, device=f.device)]), \
        torch.cat([col, row, torch.arange(n, device=f.device)])            # symmetric + self loops
    a = torch.sparse_coo_tensor(torch.stack([row, col]), torch.ones(len(row), device=f.device), (n, n)).coalesce()
    deg = torch.sparse.sum(a, 1).to_dense()
    i = a.indices()
    v = a.values().clamp(max=1) / (deg[i[0]] * deg[i[1]]).sqrt()
    return torch.sparse_coo_tensor(i, v, (n, n)).coalesce()


class GCN(nn.Module):
    def __init__(self, din, dh, layers):
        super().__init__()
        dims = [din] + [dh] * layers
        self.l = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(layers)])

    def forward(self, a, x, act_last=True):
        for i, l in enumerate(self.l):
            x = torch.sparse.mm(a, l(x))
            if i < len(self.l) - 1 or act_last:
                x = F.prelu(x, torch.tensor([0.25], device=x.device))
        return x


class GraphMAE(nn.Module):
    def __init__(self, din, dh=256):
        super().__init__()
        self.enc = GCN(din, dh, 2)
        self.e2d = nn.Linear(dh, dh, bias=False)
        self.dec = GCN(dh, din, 1)
        self.mask_tok = nn.Parameter(torch.zeros(din))

    def loss(self, a, x, rate=0.5):
        n = len(x)
        m = torch.rand(n, device=x.device) < rate
        xm = x.clone()
        xm[m] = self.mask_tok
        h = self.e2d(self.enc(a, xm))
        h = h.masked_fill(m[:, None], 0)                         # re-mask
        r = self.dec(a, h, act_last=False)
        cos = F.cosine_similarity(r[m], x[m], dim=1)
        return (1 - cos).pow(2).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["cpc", "graphmae"])
    ap.add_argument("--steps", type=int, default=0, help="default: cpc 6000, graphmae 1500 (full-graph epochs)")
    ap.add_argument("--max-min", type=float, default=60)
    a = ap.parse_args()
    seed_all()
    dev = device()
    data, meta = load_crops(dev)
    xtr, ytr = data["train"]
    xte, yte = data["test"]
    run = Run(f"repr_{a.model}", "REPR", "S-train", a.max_min)
    if a.model == "cpc":
        net = CPC().to(dev)
        chance = linear_probe(net.feats(xtr), ytr, net.feats(xte), yte)
        opt = torch.optim.Adam(net.parameters(), 2e-4)
        steps = a.steps or 6000
        for step in range(1, steps + 1):
            x = xtr[torch.randint(0, len(xtr), (64,), device=dev)]
            loss = net.loss(x)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 25 == 0:
                run.log(step, loss=loss.item())
            if run.out_of_time():
                break
        net.eval()
        acc = linear_probe(net.feats(xtr), ytr, net.feats(xte), yte)
    else:
        x = torch.cat([xtr, xte]).flatten(1)
        mu = x[: len(xtr)].mean(0)
        _, _, v = torch.pca_lowrank(x[: len(xtr)] - mu, q=64)
        f = (x - mu) @ v
        f = (f - f[: len(xtr)].mean(0)) / (f[: len(xtr)].std(0) + 1e-6)
        adj = knn_graph(f)
        net = GraphMAE(64).to(dev)
        ntr = len(xtr)
        emb = lambda: net.enc(adj, f).detach()
        with torch.no_grad():
            e = emb()
        chance = linear_probe(e[:ntr], ytr, e[ntr:], yte)
        opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=2e-4)
        steps = a.steps or 1500
        for step in range(1, steps + 1):
            loss = net.loss(adj, f)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 10 == 0:
                run.log(step, loss=loss.item())
            if run.out_of_time():
                break
        net.eval()
        with torch.no_grad():
            e = emb()
        acc = linear_probe(e[:ntr], ytr, e[ntr:], yte)
        pca_acc = linear_probe(f[:ntr], ytr, f[ntr:], yte)
        run.log(step, pca_probe=pca_acc)
    conv = loss_decreased(run)
    ok = conv and acc > chance
    reason = "converged, probe above random-init" if ok else ("loss did not decrease" if not conv else
                                                              "probe not above random-init network")
    notes = f"steps {step}; chance = probe on the random-init network"
    if a.model == "graphmae":
        notes += f"; probe on the 64-d PCA input features {pca_acc:.3f}"
    run.finish("pass" if ok else "fail", reason, "probe top1", acc, chance, notes)


if __name__ == "__main__":
    main()
