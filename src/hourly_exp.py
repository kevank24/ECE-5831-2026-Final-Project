"""Richer hourly-demand features + L1 loss, with static and walk-forward evaluation (LightGBM)."""
import lightgbm as lgb
import numpy as np
import pandas as pd

from hourly_rich import HORIZONS, HR, ROOT, cut, mae_rmse, make

P = dict(n_estimators=500, learning_rate=0.03, num_leaves=31, subsample=0.8, subsample_freq=1,
         colsample_bytree=0.8, verbose=-1)


def fit(d, feats, obj):
    return lgb.LGBMRegressor(**P, objective=obj).fit(d[feats], d["y"] / d["scale"])


rows = []
for h in HORIZONS:
    for rich in (False, True):
        D = make(h, rich)
        feats = [c for c in D.columns if c not in ("y", "scale", "persist", "t")]
        tr = D[D.t < cut("val") - h]
        te = D[(D.t >= cut("test")) & (D.t < cut("covid"))]
        co = D[D.t >= cut("covid")]
        for obj in ("regression", "l1"):
            name = f"{'rich' if rich else 'basic'} features, {obj}"
            m = fit(tr, feats, obj)
            if rich and obj == "l1":
                saved = [te.assign(split="test", pred=m.predict(te[feats]) * te["scale"]),
                         co.assign(split="covid static", pred=m.predict(co[feats]) * co["scale"])]
            rows.append({"horizon": h, "model": name, "split": "test", **dict(zip(("MAE", "RMSE", "MAPE%"), mae_rmse(te, m.predict(te[feats]))))})
            rows.append({"horizon": h, "model": name, "split": "covid static", **dict(zip(("MAE", "RMSE", "MAPE%"), mae_rmse(co, m.predict(co[feats]))))})
            # walk-forward: retrain every 30 days on the previous 365 days
            ps, idx = [], []
            for start in range(cut("covid"), int(D.t.max()) + 1, 24 * 30):
                b = co[(co.t >= start) & (co.t < start + 24 * 30)]
                w = D[(D.t < start - h) & (D.t >= start - 24 * 365)]
                if len(b) < 50 or len(w) < 1000:
                    continue
                ps.append(fit(w, feats, obj).predict(b[feats])); idx.append(b.index)
            ix = np.concatenate(idx)
            if rich and obj == "l1":
                wf = D.loc[ix].assign(split="covid walk-forward", pred=np.concatenate(ps) * D.loc[ix, "scale"].to_numpy())
                pd.concat(saved + [wf])[["t", "site", "split", "y", "pred"]].to_parquet(ROOT / "reports" / f"hourly_preds_lgbm_h{h}.parquet")
            rows.append({"horizon": h, "model": name, "split": "covid walk-forward",
                         **dict(zip(("MAE", "RMSE", "MAPE%"), mae_rmse(D.loc[ix], np.concatenate(ps))))})
        print("done", h, rich, flush=True)
res = pd.DataFrame(rows)
res.to_csv(ROOT / "reports" / "hourly_exp.csv", index=False)
print(res.pivot_table(index=["model", "split"], columns="horizon", values="MAE").round(2).to_string())
