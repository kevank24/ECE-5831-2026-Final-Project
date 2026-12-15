"""Rich hourly-demand feature builder shared by the LightGBM and neural experiments (no torch/lightgbm)."""
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from common import ROOT
from hourly_data import BOUNDS, HORIZONS, metrics

HR = 3_600_000_000_000
hourly = pd.read_parquet(ROOT / "data" / "processed" / "hourly.parquet")
hol = USFederalHolidayCalendar().holidays("2018-01-01", "2022-12-31")


def make(h, rich):
    frames = []
    for si, site in enumerate(hourly.columns):
        x = hourly[site].dropna()
        v = x.to_numpy(np.float64)
        sc = v[x.index < BOUNDS["train"][1]].std()
        n = len(v)
        i = np.arange(168 * 4, n - h)  # origin index (4 weeks of history available)
        tgt = x.index[i + h]
        f = {f"lag{k}": v[i - k] / sc for k in range(24)}
        f["site"] = np.full(len(i), si)
        f["hour"], f["dow"] = tgt.hour.to_numpy(), tgt.dayofweek.to_numpy()
        f["month"] = tgt.month.to_numpy()
        f["same_h_1d"], f["same_h_1w"] = v[i + h - 24] / sc, v[i + h - 168] / sc
        if rich:
            for k in range(2, 8):
                f[f"same_h_{k}d"] = v[i + h - 24 * k] / sc
            for k in range(2, 5):
                f[f"same_h_{k}w"] = v[i + h - 168 * k] / sc
            cs = np.concatenate([[0], np.cumsum(v)])
            for w in (24, 168):
                f[f"roll{w}"] = (cs[i + 1] - cs[i + 1 - w]) / w / sc
            f["roll4w_same_h"] = np.mean([v[i + h - 168 * k] for k in range(1, 5)], 0) / sc
            d = tgt.tz_localize(None).normalize()
            f["is_holiday"] = d.isin(hol).astype(int)
            f["winter_break"] = (((d.month == 12) & (d.day >= 24)) | ((d.month == 1) & (d.day <= 1))).astype(int)
            f["prev_day_holiday"] = (d - pd.Timedelta(days=1)).isin(hol).astype(int)
        df = pd.DataFrame(f)
        df["y"], df["scale"], df["persist"] = v[i + h], sc, v[i]
        df["t"] = tgt.as_unit("ns").asi8 // HR
        frames.append(df)
    return pd.concat(frames, ignore_index=True).sort_values("t", kind="stable").reset_index(drop=True)


def mae_rmse(d, pred):
    m = metrics(d["y"], pred * d["scale"].to_numpy(), mape_floor=5.0)
    return m["MAE"], m["RMSE"], m["MAPE%"]




cut = lambda s: BOUNDS[s][0].value // HR


def prep(D):
    X = D.drop(columns=["y", "scale", "persist", "t", "hour", "dow", "month", "site"]).copy()
    for name, col, per in (("hour", "hour", 24), ("dow", "dow", 7), ("month", "month", 12)):
        X[f"{name}_s"], X[f"{name}_c"] = np.sin(2 * np.pi * D[col] / per), np.cos(2 * np.pi * D[col] / per)
    X["site1"] = (D["site"] == 1).astype(float)
    return X.to_numpy(np.float32)
