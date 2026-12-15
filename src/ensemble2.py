"""Final session-level ensemble: tuned L1 LightGBM + GRU sequence model (+ MLP)."""
import lightgbm as lgb
import numpy as np
import pandas as pd

from common import HOL, INPUTS, ROOT, TARGETS, add_holidays, load_splits, metrics

sp = {k: add_holidays(v) for k, v in load_splits().items()}
F = INPUTS + HOL
BASE = dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=40, subsample=0.8,
            subsample_freq=1, colsample_bytree=0.8, verbose=-1, objective="l1")
seq = np.load(ROOT / "reports" / "seq_preds.npz")
rows = []
for j, (tname, col) in enumerate(TARGETS.items()):
    g = lgb.LGBMRegressor(**BASE).fit(sp["train"][F], sp["train"][col])
    gl = lgb.LGBMRegressor(**{**BASE, "objective": "l1"}).fit(sp["train"][F], np.log1p(sp["train"][col]))
    mlp = np.load(ROOT / "reports" / f"mlp_preds_{tname}.npz")
    for s in ("val", "test", "covid"):
        y = sp[s][col].to_numpy()
        p = {"lightgbm (L1)": g.predict(sp[s][F]), "lightgbm (log+L1)": np.expm1(gl.predict(sp[s][F])),
             "gru sequence": seq[s][:, j], "mlp": mlp[s]}
        p["ens: lgbm + gru"] = (p["lightgbm (L1)"] + p["gru sequence"]) / 2
        p["ens: lgbm(L1+log) + gru"] = (p["lightgbm (L1)"] + p["lightgbm (log+L1)"] + 2 * p["gru sequence"]) / 4
        p["ens: lgbm + gru + mlp"] = (p["lightgbm (L1)"] + p["gru sequence"] + p["mlp"]) / 3
        for name, pr in p.items():
            rows.append({"target": tname, "model": name, "split": s, **metrics(y, pr)})
res = pd.DataFrame(rows)
res.to_csv(ROOT / "reports" / "ensemble2.csv", index=False)
print(res[res.split == "test"].round(2).to_string(index=False))
print(res[res.split == "covid"][["target", "model", "MAE"]].round(2).to_string(index=False))
