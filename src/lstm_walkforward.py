"""Walk-forward LSTM: retrain every 90 days on the previous 365 days (best config from lstm.py)."""
import json

import numpy as np
import pandas as pd

from hourly_data import BOUNDS, HORIZONS, ROOT, build, report
from lstm_model import fit, predict

HR = 3_600_000_000_000
BLOCK, WIN, VAL_DAYS = 90 * 24, 365 * 24, 30 * 24
cfgs = json.loads((ROOT / "reports" / "lstm_configs.json").read_text())
hourly = pd.read_parquet(ROOT / "data" / "processed" / "hourly.parquet")
rows = []
for h in HORIZONS:
    data, scale = build(hourly, h)
    sc = np.array([scale[c] for c in hourly.columns], np.float32)
    cat = {k: np.concatenate([data[s][k] for s in ("train", "val", "test", "covid")]) for k in data["train"]}
    order = np.argsort(cat["t"], kind="stable")  # time order, so block-wise preds line up with targets
    cat = {k: v[order] for k, v in cat.items()}
    sub = lambda m: {k: v[m] for k, v in cat.items()}
    cfg = {k: v for k, v in cfgs[f"h{h}"].items() if k != "val_mae"}
    cut = BOUNDS["covid"][0].value // HR
    masks, preds = [], []
    for start in range(cut, int(cat["t"].max()) + 1, BLOCK):
        te = (cat["t"] >= start) & (cat["t"] < start + BLOCK)
        pool = (cat["t"] < start - h) & (cat["t"] >= start - WIN)
        if te.sum() < 50 or pool.sum() < 1000:
            continue
        vstart = start - h - VAL_DAYS
        d = {"train": sub(pool & (cat["t"] < vstart)), "val": sub(pool & (cat["t"] >= vstart))}
        net, v = fit(d, sc, cfg, seed=0)
        dt = sub(te)
        preds.append(predict(net, dt) * sc[dt["site"]])
        masks.append(te)
        print(f"h={h} block@{start}: val MAE {v:.2f}", flush=True)
    mask = np.any(masks, 0)
    d = sub(mask)
    report("lstm walk-forward 365d", d, np.concatenate(preds), h, rows, {"split": "covid"})
    t = pd.DataFrame(rows)
    print(t[(t.horizon == h) & (t.scope == "all")][["model", "MAE", "RMSE", "MAPE%"]].round(2).to_string(index=False), flush=True)
pd.DataFrame(rows).to_csv(ROOT / "reports" / "lstm_walkforward.csv", index=False)
