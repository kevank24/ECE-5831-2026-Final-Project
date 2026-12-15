"""Error by driver familiarity, and walk-forward retraining to handle the post-2020-03 shift."""
import lightgbm as lgb
import numpy as np
import pandas as pd

from common import INPUTS, ROOT, TARGETS, TZ, load_splits, metrics

sp = load_splits()
P = dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=40,
         subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
fit = lambda d, col: lgb.LGBMRegressor(**P).fit(d[INPUTS], d[col])
rows = []

# 1) error by how many past sessions the driver has (test split, static model)
for tname, col in TARGETS.items():
    m = fit(sp["train"], col)
    te = sp["test"]
    bins = pd.cut(te.user_n_prev, [-1, 0, 5, 20, np.inf], labels=["new (0)", "1-5", "6-20", ">20"])
    for b, g in te.groupby(bins, observed=True):
        rows.append({"exp": "by_history", "target": tname, "group": b, "n": len(g),
                     **metrics(g[col], m.predict(g[INPUTS]))})

# 2) walk-forward: predict each month using only the previous `win` months (+ val)
full = pd.concat([sp["train"], sp["val"], sp["test"], sp["covid"]]).sort_values("connectionTime")
full["ym"] = full.connectionTime.dt.tz_localize(None).dt.to_period("M")
months = sorted(full.ym[full.connectionTime >= pd.Timestamp("2020-03-16", tz=TZ)].unique())
for tname, col in TARGETS.items():
    static = fit(sp["train"], col)
    for win in (3, 6, 12):
        ys, ps, pst = [], [], []
        for mth in months:
            te = full[full.ym == mth]
            te = te[te.connectionTime >= pd.Timestamp("2020-03-16", tz=TZ)]
            tr = full[(full.ym < mth) & (full.ym >= mth - win)]
            tr = tr[tr.connectionTime < te.connectionTime.min()]
            if len(te) < 50 or len(tr) < 500:
                continue
            ys.append(te[col]); ps.append(fit(tr, col).predict(te[INPUTS])); pst.append(static.predict(te[INPUTS]))
        y = pd.concat(ys)
        rows.append({"exp": "walk_forward", "target": tname, "group": f"{win}-month window", "n": len(y),
                     **metrics(y, np.concatenate(ps))})
    rows.append({"exp": "walk_forward", "target": tname, "group": "static (train<=2019-10)", "n": len(y),
                 **metrics(y, np.concatenate(pst))})
res = pd.DataFrame(rows)
res.to_csv(ROOT / "reports" / "shift.csv", index=False)
print(res.round(2).to_string(index=False))
