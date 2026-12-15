"""Linear regression and LightGBM baselines for session energy and duration."""
import itertools

import lightgbm as lgb
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from common import ROOT, FEATURE_SETS, TARGETS, load_splits, metrics

sp = load_splits()
print({k: len(v) for k, v in sp.items()})
rows = []
for (fsname, FEATURES), (tname, col) in itertools.product(FEATURE_SETS.items(), TARGETS.items()):
    Xtr, ytr = sp["train"][FEATURES], sp["train"][col]
    models = {
                "linreg": make_pipeline(StandardScaler(), LinearRegression()),
        "lightgbm": lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31,
                                      min_child_samples=40, subsample=0.8, subsample_freq=1,
                                      colsample_bytree=0.8, verbose=-1),
    }
    for mname, m in models.items():
        m.fit(Xtr, ytr)
        for split in ["val", "test", "covid"]:
            X, y = sp[split][FEATURES], sp[split][col]
            p = m.predict(X)
            rows.append({"features": fsname, "target": tname, "model": mname, "split": split, **metrics(y, p)})
res = pd.DataFrame(rows)
res.to_csv(ROOT / "reports" / "baselines.csv", index=False)
print(res[res.split == "test"].round(2).to_string(index=False))
