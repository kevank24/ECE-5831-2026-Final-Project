"""Naive and LightGBM baselines for hourly aggregate demand (same samples as lstm.py)."""
import lightgbm as lgb
import numpy as np
import pandas as pd

from hourly_data import HORIZONS, ROOT, build, occupancy, report

hourly = pd.read_parquet(ROOT / "data" / "processed" / "hourly.parquet")
rows = []
for h in HORIZONS:
    data, scale = build(hourly, h)
    sc = np.array([scale[c] for c in hourly.columns], np.float32)
    for split in ("val", "test", "covid"):
        d = data[split]
        report("persistence", d, d["persist"], h, rows, {"split": split})
        report("seasonal_naive_24h", d, d["snaive24"], h, rows, {"split": split})
        report("seasonal_naive_168h", d, d["snaive168"], h, rows, {"split": split})

    tab = lambda d: np.concatenate([d["lags"], d["static"]], 1)
    gbm = lgb.LGBMRegressor(n_estimators=500, learning_rate=0.03, num_leaves=31, subsample=0.8,
                            subsample_freq=1, colsample_bytree=0.8, verbose=-1)
    gbm.fit(tab(data["train"]), data["train"]["y"] / sc[data["train"]["site"]])
    for split in ("val", "test", "covid"):
        d = data[split]
        report("lightgbm", d, gbm.predict(tab(d)) * sc[d["site"]], h, rows, {"split": split})

    # + plugged-in-cars channel
    data, _ = build(hourly, h, occ=occupancy(hourly))
    gbm = lgb.LGBMRegressor(n_estimators=500, learning_rate=0.03, num_leaves=31, subsample=0.8,
                            subsample_freq=1, colsample_bytree=0.8, verbose=-1)
    gbm.fit(tab(data["train"]), data["train"]["y"] / sc[data["train"]["site"]])
    for split in ("val", "test", "covid"):
        d = data[split]
        report("lightgbm+occupancy", d, gbm.predict(tab(d)) * sc[d["site"]], h, rows, {"split": split})

res = pd.DataFrame(rows)
res.to_csv(ROOT / "reports" / "hourly_baselines.csv", index=False)
t = res[(res.split == "test") & (res.scope == "all")]
print(t.pivot(index="model", columns="horizon", values="MAE").round(2))
c = res[(res.split == "covid") & (res.scope == "all")]
print(c.pivot(index="model", columns="horizon", values="MAE").round(2))
