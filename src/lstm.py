"""LSTM for hourly aggregate demand forecasting (per-site load, h hours ahead)."""
import json
import random

import numpy as np
import pandas as pd

from hourly_data import HORIZONS, ROOT, build, report
from lstm_model import fit, predict

SPACE = {"hidden": [32, 64, 128], "layers": [1, 2], "dropout": [0.0, 0.2],
         "lr": [1e-3, 3e-3], "wd": [0.0, 1e-5]}
N_SEARCH, N_SEEDS = 6, 3


hourly = pd.read_parquet(ROOT / "data" / "processed" / "hourly.parquet")
rows, chosen = [], {}
rng = random.Random(0)
configs = [{k: rng.choice(v) for k, v in SPACE.items()} for _ in range(N_SEARCH)]
for h in HORIZONS:
    data, scale = build(hourly, h)
    sc = np.array([scale[c] for c in hourly.columns], np.float32)
    scores = []
    for i, cfg in enumerate(configs):
        scores.append(fit(data, sc, cfg, seed=0)[1])
        print(f"h={h} config {i + 1}/{N_SEARCH} val MAE={scores[-1]:.2f}", flush=True)
    cfg = configs[int(np.argmin(scores))]
    chosen[f"h{h}"] = {**cfg, "val_mae": float(min(scores))}
    nets = [fit(data, sc, cfg, seed=s)[0] for s in range(N_SEEDS)]
    for split in ("val", "test", "covid"):
        d = data[split]
        for i, n in enumerate(nets):
            report("lstm", d, predict(n, d) * sc[d["site"]], h, rows, {"split": split, "seed": i})
    t = pd.DataFrame(rows)
    t = t[(t.horizon == h) & (t.split == "test") & (t.scope == "all")]
    print(f"h={h} LSTM test:", t[["MAE", "RMSE", "MAPE%"]].mean().round(2).to_dict(), "cfg", cfg, flush=True)

res = pd.DataFrame(rows)
res.to_csv(ROOT / "reports" / "lstm_all.csv", index=False)
res.drop(columns="seed").groupby(["horizon", "model", "scope", "split"], as_index=False).mean(
    numeric_only=True).to_csv(ROOT / "reports" / "lstm.csv", index=False)
(ROOT / "reports" / "lstm_configs.json").write_text(json.dumps(chosen, indent=1))
