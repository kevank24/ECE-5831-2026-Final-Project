"""LSTM over the last 48 hours + rich tabular features (lags, rolling means, holidays), L1 loss.

Static eval with 3 seeds; post-2020-03 walk-forward retrains every 90 days on the previous 365 days (1 seed).
"""
import json

import numpy as np
import pandas as pd
import torch
from torch import nn

from hourly_data import calendar
from hourly_rich import HORIZONS, HR, ROOT, cut, hourly, mae_rmse, make, prep

torch.set_num_threads(4)
W, MAX_EPOCHS, PATIENCE, BATCH = 48, 30, 5, 256
cfgs = json.loads((ROOT / "reports" / "lstm_configs.json").read_text())


class Net(nn.Module):
    def __init__(self, d_seq, d_stat, hidden, layers, dropout):
        super().__init__()
        self.lstm = nn.LSTM(d_seq, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0)
        self.stat = nn.Sequential(nn.Linear(d_stat, 128), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(hidden + 128, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 1))

    def forward(self, seq, stat):
        return self.head(torch.cat([self.lstm(seq)[0][:, -1], self.stat(stat)], 1)).squeeze(1)


def sequences(D, h):
    """48h history window ending at each sample's origin hour (load / site scale + calendar)."""
    seq = np.zeros((len(D), W, 6), np.float32)
    for si, site in enumerate(hourly.columns):
        x = hourly[site].dropna()
        hrs = x.index.as_unit("ns").asi8 // HR
        z = (x.to_numpy(np.float32) / D.loc[D.site == si, "scale"].iloc[0])[:, None]
        sig = np.concatenate([z, calendar(x.index)], 1)
        rows = np.where(D.site.to_numpy() == si)[0]
        pos = np.searchsorted(hrs, D.t.to_numpy()[rows] - h)
        assert (hrs[pos] == D.t.to_numpy()[rows] - h).all()
        seq[rows] = np.stack([sig[p - W + 1:p + 1] for p in pos])
    return seq


def train_predict(S, X, y, tr, va, tests, cfg, seed):
    torch.manual_seed(seed)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    Xs = torch.tensor((X - mu) / sd)
    St, yt = torch.tensor(S), torch.tensor(y)
    net = Net(S.shape[2], X.shape[1], cfg["hidden"], cfg["layers"], cfg["dropout"])
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    pred = lambda ix: torch.cat([net(St[ix[i:i + 2048]], Xs[ix[i:i + 2048]]) for i in range(0, len(ix), 2048)]).detach().numpy()
    best, bad, state = np.inf, 0, None
    tri = torch.tensor(np.where(tr)[0] if tr.dtype == bool else tr)
    vai = torch.tensor(np.where(va)[0] if va.dtype == bool else va)
    for _ in range(MAX_EPOCHS):
        net.train()
        perm = tri[torch.randperm(len(tri))]
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            opt.zero_grad()
            nn.functional.l1_loss(net(St[b], Xs[b]), yt[b]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = np.abs(pred(vai) - y[vai.numpy()]).mean()
        if v < best - 1e-4:
            best, bad, state = v, 0, {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        return [pred(torch.tensor(ix)) for ix in tests]


rows = []
for h in HORIZONS:
    D = make(h, True)
    cfg = {k: v for k, v in cfgs[f"h{h}"].items() if k != "val_mae"}
    S, X = sequences(D, h), prep(D)
    y, t, sc = (D["y"] / D["scale"]).to_numpy(np.float32), D["t"].to_numpy(), D["scale"].to_numpy()
    tr, va = t < cut("val") - h, (t >= cut("val")) & (t < cut("test"))
    te, co = np.where((t >= cut("test")) & (t < cut("covid")))[0], np.where(t >= cut("covid"))[0]
    saved = []
    ps = [train_predict(S, X, y, tr, va, [te, co], cfg, s) for s in range(3)]
    for k, (name, ix) in enumerate((("test", te), ("covid static", co))):
        p = np.mean([q[k] for q in ps], 0)
        rows.append({"horizon": h, "model": "lstm (rich, L1)", "split": name,
                     **dict(zip(("MAE", "RMSE", "MAPE%"), mae_rmse(D.iloc[ix], p)))})
        saved.append(D.iloc[ix].assign(split=name, pred=p * sc[ix]))
    idx, pw = [], []
    for start in range(cut("covid"), int(t.max()) + 1, 24 * 90):
        b = np.where((t >= start) & (t < start + 24 * 90))[0]
        w = np.where((t < start - h) & (t >= start - 24 * 365))[0]
        if len(b) < 50 or len(w) < 1000:
            continue
        vs = start - h - 24 * 30
        pw.append(train_predict(S, X, y, w[t[w] < vs], w[t[w] >= vs], [b], cfg, 0)[0])
        idx.append(b)
        print(f"h={h} block@{start} done", flush=True)
    ix, p = np.concatenate(idx), np.concatenate(pw)
    rows.append({"horizon": h, "model": "lstm (rich, L1)", "split": "covid walk-forward (90d)",
                 **dict(zip(("MAE", "RMSE", "MAPE%"), mae_rmse(D.iloc[ix], p)))})
    saved.append(D.iloc[ix].assign(split="covid walk-forward", pred=p * sc[ix]))
    pd.concat(saved)[["t", "site", "split", "y", "pred"]].to_parquet(ROOT / "reports" / f"hourly_preds_lstm_h{h}.parquet")
    print("done h", h, flush=True)
res = pd.DataFrame(rows)
res.to_csv(ROOT / "reports" / "hourly_lstm.csv", index=False)
print(res.pivot_table(index=["model", "split"], columns="horizon", values="MAE").round(2).to_string())
