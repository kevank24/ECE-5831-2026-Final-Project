"""MLP for session-level energy / duration, with random hyperparameter search on validation MAE."""
import itertools
import json
import random

import numpy as np
import pandas as pd
import torch
from torch import nn

from common import FEATURE_SETS, ROOT, TARGETS, load_splits, metrics

torch.set_num_threads(4)
SPACE = {"hidden": [(64, 64), (128, 64), (128, 128), (256, 128, 64)],
         "dropout": [0.0, 0.1, 0.2], "lr": [3e-4, 1e-3, 3e-3],
         "wd": [0.0, 1e-5, 1e-4], "batch": [256, 512]}
N_SEARCH, N_SEEDS, MAX_EPOCHS, PATIENCE = 8, 3, 80, 10


def build(d_in, hidden, dropout):
    layers, d = [], d_in
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
        d = h
    return nn.Sequential(*layers, nn.Linear(d, 1))


def fit(Xtr, ytr, Xva, yva, cfg, seed):
    torch.manual_seed(seed)
    net = build(Xtr.shape[1], cfg["hidden"], cfg["dropout"])
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    loss_fn = nn.HuberLoss(delta=1.0)  # on standardized target; robust to long-tailed kWh
    Xtr_t, ytr_t = torch.tensor(Xtr), torch.tensor(ytr)
    Xva_t = torch.tensor(Xva)
    best, best_state, bad = np.inf, None, 0
    for _ in range(MAX_EPOCHS):
        net.train()
        perm = torch.randperm(len(Xtr_t))
        for i in range(0, len(perm), cfg["batch"]):
            idx = perm[i:i + cfg["batch"]]
            opt.zero_grad()
            loss_fn(net(Xtr_t[idx]).squeeze(1), ytr_t[idx]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = np.abs(net(Xva_t).squeeze(1).numpy() - yva).mean()
        if v < best - 1e-4:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    net.load_state_dict(best_state)
    return net.eval()


def predict(net, X, mu, sd):
    with torch.no_grad():
        return net(torch.tensor(X)).squeeze(1).numpy() * sd + mu


sp = load_splits()
rng = random.Random(0)
configs = [{k: rng.choice(v) for k, v in SPACE.items()} for _ in range(N_SEARCH)]
rows, chosen = [], {}
for (fsname, feats), (tname, col) in itertools.product(FEATURE_SETS.items(), TARGETS.items()):
    xm, xs = sp["train"][feats].mean(), sp["train"][feats].std().replace(0, 1)
    ym, ys = sp["train"][col].mean(), sp["train"][col].std()
    X = {k: ((v[feats] - xm) / xs).to_numpy(np.float32) for k, v in sp.items()}
    y = {k: v[col].to_numpy() for k, v in sp.items()}
    yz = {k: ((v - ym) / ys).astype(np.float32) for k, v in y.items()}

    scores = []
    for cfg in configs:
        net = fit(X["train"], yz["train"], X["val"], yz["val"], cfg, seed=0)
        scores.append(np.abs(predict(net, X["val"], ym, ys) - y["val"]).mean())
    cfg = configs[int(np.argmin(scores))]
    chosen[f"{fsname}/{tname}"] = {**cfg, "val_mae": float(min(scores))}

    per_seed = {s: [] for s in ("val", "test", "covid")}
    preds = {s: [] for s in per_seed}
    for seed in range(N_SEEDS):
        net = fit(X["train"], yz["train"], X["val"], yz["val"], cfg, seed=seed)
        for s in per_seed:
            p = predict(net, X[s], ym, ys)
            preds[s].append(p)
            per_seed[s].append(metrics(y[s], p))
    if fsname == "hist+inputs":  # saved for the MLP+LightGBM ensemble (separate process)
        np.savez(ROOT / "reports" / f"mlp_preds_{tname}.npz", **{s: np.mean(v, 0) for s, v in preds.items()})
    for s, ms in per_seed.items():
        df = pd.DataFrame(ms)
        rows.append({"features": fsname, "target": tname, "model": "mlp", "split": s,
                     **df.mean().to_dict(), **{f"{c}_std": df[c].std() for c in df}})
    r = [x for x in rows if x["split"] == "test"][-1]
    print(f"{fsname:12s} {tname:9s} cfg={cfg}  test MAE={r['MAE']:.2f}±{r['MAE_std']:.2f} "
          f"RMSE={r['RMSE']:.2f} MAPE={r['MAPE%']:.1f}", flush=True)

pd.DataFrame(rows).to_csv(ROOT / "reports" / "mlp.csv", index=False)
(ROOT / "reports" / "mlp_configs.json").write_text(json.dumps(chosen, indent=1, default=str))
