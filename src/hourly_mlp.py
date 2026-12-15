"""Neural (MLP, L1 loss) hourly-demand forecaster on the rich feature set; static + walk-forward."""
import numpy as np
import pandas as pd
import torch
from torch import nn

from hourly_rich import HORIZONS, ROOT, cut, mae_rmse, make, prep

torch.set_num_threads(4)
MAX_EPOCHS, PATIENCE, BATCH = 60, 6, 256


def train_predict(Xtr, ytr, Xva, yva, Xte_list, seed):
    torch.manual_seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    f = lambda a: torch.tensor((a - mu) / sd)
    net = nn.Sequential(nn.Linear(Xtr.shape[1], 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 128), nn.ReLU(),
                        nn.Dropout(0.1), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-5)
    xt, yt, xv = f(Xtr), torch.tensor(ytr), f(Xva)
    best, bad, state = np.inf, 0, None
    for _ in range(MAX_EPOCHS):
        net.train()
        perm = torch.randperm(len(xt))
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            opt.zero_grad()
            nn.functional.l1_loss(net(xt[b]).squeeze(1), yt[b]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = np.abs(net(xv).squeeze(1).numpy() - yva).mean()
        if v < best - 1e-4:
            best, bad, state = v, 0, {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    net.load_state_dict(state)
    with torch.no_grad():
        return [net(f(X)).squeeze(1).numpy() for X in Xte_list]


rows = []
for h in HORIZONS:
    D = make(h, True)
    X, y = prep(D), (D["y"] / D["scale"]).to_numpy(np.float32)
    t = D["t"].to_numpy()
    tr = t < cut("val") - h
    va = (t >= cut("val")) & (t < cut("test"))
    te = (t >= cut("test")) & (t < cut("covid"))
    co = t >= cut("covid")
    saved = []
    # static: 3 seeds
    ps = [train_predict(X[tr], y[tr], X[va], y[va], [X[te], X[co]], s) for s in range(3)]
    for k, (name, m) in enumerate((("test", te), ("covid static", co))):
        p = np.mean([q[k] for q in ps], 0) * D["scale"].to_numpy()[m]
        rows.append({"horizon": h, "model": "neural mlp (rich, L1)", "split": name,
                     **dict(zip(("MAE", "RMSE", "MAPE%"), mae_rmse(D[m], p / D["scale"].to_numpy()[m])))})
        saved.append(D[m].assign(split=name, pred=p))
    # walk-forward: retrain every 30 days on previous 365 days (2 seeds)
    idx, pw = [], []
    for start in range(cut("covid"), int(t.max()) + 1, 24 * 30):
        b = np.where((t >= start) & (t < start + 24 * 30))[0]
        w = np.where((t < start - h) & (t >= start - 24 * 365))[0]
        if len(b) < 50 or len(w) < 1000:
            continue
        vs = start - h - 24 * 30
        wt, wv = w[t[w] < vs], w[t[w] >= vs]
        p = np.mean([train_predict(X[wt], y[wt], X[wv], y[wv], [X[b]], s)[0] for s in range(2)], 0)
        idx.append(b); pw.append(p * D["scale"].to_numpy()[b])
    ix = np.concatenate(idx)
    p = np.concatenate(pw)
    rows.append({"horizon": h, "model": "neural mlp (rich, L1)", "split": "covid walk-forward",
                 **dict(zip(("MAE", "RMSE", "MAPE%"), mae_rmse(D.iloc[ix], p / D["scale"].to_numpy()[ix])))})
    saved.append(D.iloc[ix].assign(split="covid walk-forward", pred=p))
    pd.concat(saved)[["t", "site", "split", "y", "pred"]].to_parquet(ROOT / "reports" / f"hourly_preds_mlp_h{h}.parquet")
    print("done h", h, flush=True)
res = pd.DataFrame(rows)
res.to_csv(ROOT / "reports" / "hourly_mlp.csv", index=False)
print(res.pivot_table(index=["model", "split"], columns="horizon", values="MAE").round(2).to_string())
