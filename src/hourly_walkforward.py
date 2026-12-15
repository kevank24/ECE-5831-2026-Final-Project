"""Walk-forward (rolling retrain) LightGBM for hourly demand after the 2020-03 shift."""
import lightgbm as lgb
import numpy as np
import pandas as pd

from hourly_data import BOUNDS, HORIZONS, ROOT, build, report

hourly = pd.read_parquet(ROOT / "data" / "processed" / "hourly.parquet")
rows = []
P = dict(n_estimators=500, learning_rate=0.03, num_leaves=31, subsample=0.8, subsample_freq=1,
         colsample_bytree=0.8, verbose=-1)
tab = lambda d: np.concatenate([d["lags"], d["static"]], 1)
for h in HORIZONS:
    data, scale = build(hourly, h)
    sc = np.array([scale[c] for c in hourly.columns], np.float32)
    cat = {k: np.concatenate([data[s][k] for s in ("train", "val", "test", "covid")]) for k in data["train"]}
    order = np.argsort(cat["t"], kind="stable")
    cat = {k: v[order] for k, v in cat.items()}
    cut = BOUNDS["covid"][0].value // 3_600_000_000_000
    block = 24 * 30  # retrain every 30 days
    test_idx = np.where(cat["t"] >= cut)[0]
    sub = lambda m: {k: v[m] for k, v in cat.items()}
    static_m = lgb.LGBMRegressor(**P).fit(tab(sub(cat["t"] < cut - h)), cat["y"][cat["t"] < cut - h] / sc[cat["site"][cat["t"] < cut - h]])
    d = sub(test_idx)
    report("lightgbm static", d, static_m.predict(tab(d)) * sc[d["site"]], h, rows, {"split": "covid"})
    report("persistence", d, d["persist"], h, rows, {"split": "covid"})
    for win_days in (90, 180, 365):
        ys, ps = [], []
        for start in range(cut, int(cat["t"].max()) + 1, block):
            te = (cat["t"] >= start) & (cat["t"] < start + block)
            tr = (cat["t"] < start - h) & (cat["t"] >= start - win_days * 24)
            if te.sum() < 50 or tr.sum() < 1000:
                continue
            m = lgb.LGBMRegressor(**P).fit(tab(sub(tr)), cat["y"][tr] / sc[cat["site"][tr]])
            ps.append(m.predict(tab(sub(te))) * sc[cat["site"][te]])
            ys.append(te)
        mask = np.zeros(len(cat["t"]), bool)
        for m_ in ys:
            mask |= m_
        d = sub(mask)
        report(f"lightgbm walk-forward {win_days}d", d, np.concatenate(ps), h, rows, {"split": "covid"})
res = pd.DataFrame(rows)
res.to_csv(ROOT / "reports" / "hourly_walkforward.csv", index=False)
r = res[res.scope == "all"]
print(r.pivot(index="model", columns="horizon", values=["MAE", "RMSE", "MAPE%"]).round(2).to_string())
