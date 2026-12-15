"""Average MLP and LightGBM session-level predictions (MLP preds saved by mlp.py)."""
import lightgbm as lgb
import numpy as np
import pandas as pd

from common import INPUTS, ROOT, TARGETS, load_splits, metrics

sp = load_splits()
P = dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=40,
         subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
rows = []
for tname, col in TARGETS.items():
    gbm = lgb.LGBMRegressor(**P).fit(sp["train"][INPUTS], sp["train"][col])
    mlp = np.load(ROOT / "reports" / f"mlp_preds_{tname}.npz")
    for split in ("val", "test", "covid"):
        y = sp[split][col].to_numpy()
        pg, pm = gbm.predict(sp[split][INPUTS]), mlp[split]
        for name, p in [("lightgbm", pg), ("mlp", pm), ("ensemble (avg)", (pg + pm) / 2)]:
            rows.append({"target": tname, "model": name, "split": split, **metrics(y, p)})
res = pd.DataFrame(rows)
res.to_csv(ROOT / "reports" / "ensemble.csv", index=False)
print(res[res.split == "test"].round(2).to_string(index=False))
