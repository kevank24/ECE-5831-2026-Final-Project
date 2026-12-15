"""Driver-history sequence model: GRU over a driver's last K sessions + MLP over current-session features.

Multi-task (energy, duration), trained with L1 loss on standardized targets. Saves test/covid predictions
for ensembling (separate process from LightGBM because torch + lightgbm clash on macOS).
"""
import numpy as np
import pandas as pd
import torch
from torch import nn

from common import INPUTS, ROOT, TARGETS, load_splits, metrics

torch.set_num_threads(4)
K, N_SEEDS, MAX_EPOCHS, PATIENCE, BATCH = 10, 3, 60, 8, 256
sp = load_splits()
full = pd.concat(sp.values()).sort_index()

# per-session vector describing what that session looked like (known once it has ended)
dep = full.disconnectTime.dt.hour + full.disconnectTime.dt.minute / 60
V = np.stack([full.kWhDelivered, full.duration_h, full.arr_sin, full.arr_cos,
              np.sin(2 * np.pi * dep / 24), np.cos(2 * np.pi * dep / 24),
              np.log1p(full.days_since_last.fillna(30).clip(upper=30)), full.req_kwh, full.is_weekend], 1).astype(np.float32)
tr_idx = sp["train"].index
mu, sd = V[full.index.get_indexer(tr_idx)].mean(0), V[full.index.get_indexer(tr_idx)].std(0) + 1e-6
V = (V - mu) / sd
F = V.shape[1]
H = np.zeros((len(full), K, F + 1), np.float32)  # last channel = "slot is real"
uid = (full.site + ":" + full.userID.fillna("unknown").astype(str)).to_numpy()
pos = {i: p for p, i in enumerate(full.index)}
for _, g in pd.Series(np.arange(len(full))).groupby(uid):
    ix = g.to_numpy()  # already in time order because `full` is time-sorted
    for j in range(len(ix)):
        prev = ix[max(0, j - K):j]
        if len(prev):
            H[ix[j], K - len(prev):, :F] = V[prev]
            H[ix[j], K - len(prev):, F] = 1


class Net(nn.Module):
    def __init__(self, d_cur, hid=64):
        super().__init__()
        self.gru = nn.GRU(F + 1, hid, batch_first=True)
        self.cur = nn.Sequential(nn.Linear(d_cur, hid), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(2 * hid, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 64), nn.ReLU(),
                                  nn.Linear(64, 2))

    def forward(self, seq, cur):
        return self.head(torch.cat([self.gru(seq)[1][0], self.cur(cur)], 1))


xm, xs = sp["train"][INPUTS].mean(), sp["train"][INPUTS].std().replace(0, 1)
cols = [TARGETS["energy"], TARGETS["duration"]]
ym, ys = sp["train"][cols].mean().to_numpy(), sp["train"][cols].std().to_numpy()
data = {}
for s, d in sp.items():
    data[s] = (torch.tensor(H[full.index.get_indexer(d.index)]),
               torch.tensor(((d[INPUTS] - xm) / xs).to_numpy(np.float32)),
               d[cols].to_numpy(), torch.tensor(((d[cols].to_numpy() - ym) / ys).astype(np.float32)))


def pred(net, s):
    net.eval()
    with torch.no_grad():
        return net(data[s][0], data[s][1]).numpy() * ys + ym


rows, saved = [], {s: [] for s in ("val", "test", "covid")}
for seed in range(N_SEEDS):
    torch.manual_seed(seed)
    net = Net(len(INPUTS))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-5)
    seq, cur, _, yz = data["train"]
    best, bad, state = np.inf, 0, None
    for ep in range(MAX_EPOCHS):
        net.train()
        perm = torch.randperm(len(seq))
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            opt.zero_grad()
            nn.functional.l1_loss(net(seq[b], cur[b]), yz[b]).backward()
            opt.step()
        v = np.abs(pred(net, "val") - data["val"][2]).mean(0) / ys
        if v.sum() < best - 1e-4:
            best, bad, state = v.sum(), 0, {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    net.load_state_dict(state)
    for s in saved:
        p = pred(net, s)
        saved[s].append(p)
        for j, tname in enumerate(TARGETS):
            rows.append({"target": tname, "split": s, "seed": seed, **metrics(data[s][2][:, j], p[:, j])})
    print(f"seed {seed} done, epochs={ep + 1}", flush=True)

res = pd.DataFrame(rows)
res.to_csv(ROOT / "reports" / "seqmodel_all.csv", index=False)
out = res.groupby(["target", "split"])[["MAE", "RMSE", "MAPE%"]].mean().round(2)
out.to_csv(ROOT / "reports" / "seqmodel.csv")
print(out.to_string())
np.savez(ROOT / "reports" / "seq_preds.npz", **{s: np.mean(v, 0) for s, v in saved.items()})
