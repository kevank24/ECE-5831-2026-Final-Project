"""Ensemble LightGBM + neural hourly forecasts (pandas/numpy only; predictions saved by the scripts)."""
import numpy as np
import pandas as pd

from common import ROOT
from hourly_data import metrics

rows = []
for h in (1, 24):
    ld = lambda m: pd.read_parquet(ROOT / "reports" / f"hourly_preds_{m}_h{h}.parquet")
    m = ld("lgbm").merge(ld("mlp"), on=["t", "site", "split"], suffixes=("_lgbm", "_mlp"))
    l = ld("lstm").rename(columns={"y": "y_lstm", "pred": "pred_lstm"})
    m = m.merge(l, on=["t", "site", "split"])
    assert np.allclose(m.y_lgbm, m.y_mlp) and np.allclose(m.y_lgbm, m.y_lstm, atol=1e-3)
    m["pred_ens"] = (m.pred_lgbm + m.pred_mlp) / 2
    m["pred_ens3"] = (m.pred_lgbm + m.pred_mlp + m.pred_lstm) / 3
    for split, g in m.groupby("split"):
        for name in ("lgbm", "mlp", "lstm", "ens", "ens3"):
            rows.append({"horizon": h, "split": split, "model": name, "n": len(g),
                         **metrics(g.y_lgbm, g[f"pred_{name}"], mape_floor=5.0)})
res = pd.DataFrame(rows)
res.to_csv(ROOT / "reports" / "hourly_ensemble.csv", index=False)
print(res.pivot_table(index=["split", "model"], columns="horizon", values=["MAE", "RMSE", "MAPE%"]).round(2).to_string())
print(res.groupby(["split", "horizon"]).n.first().to_dict())
