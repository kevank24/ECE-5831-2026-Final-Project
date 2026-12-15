"""Shared split, feature list and metrics."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed" / "sessions.parquet"
FEATURES = ["site_id", "arr_sin", "arr_cos", "dow", "is_weekend", "month", "season",
            "has_user", "user_mean_kwh", "user_mean_dur", "user_n_prev"]
HIST = FEATURES + ["user_last_kwh", "user_last_dur", "user_med5_kwh", "user_med5_dur",
                   "user_std_kwh", "user_mean_arr", "user_mean_depart", "n_concurrent", "days_since_last"]
INPUTS = HIST + ["has_input", "req_kwh", "req_dur_h", "req_miles", "req_whpm"]
FEATURE_SETS = {"base": FEATURES, "hist": HIST, "hist+inputs": INPUTS}
TARGETS = {"energy": "kWhDelivered", "duration": "duration_h"}
TZ = "America/Los_Angeles"


def load_splits():
    """Chronological split. Test = Jan-mid Mar 2020 (pre-shutdown); `covid` = after, as a shift check."""
    df = pd.read_parquet(PROC).sort_values("connectionTime").reset_index(drop=True)
    t = df.connectionTime
    ts = lambda s: pd.Timestamp(s, tz=TZ)
    sp = {
        "train": df[t < ts("2019-11-01")],
        "val": df[(t >= ts("2019-11-01")) & (t < ts("2020-01-01"))],
        "test": df[(t >= ts("2020-01-01")) & (t < ts("2020-03-16"))],
        "covid": df[t >= ts("2020-03-16")],
    }
    fill = sp["train"][INPUTS].mean()  # cold-start users / missing inputs -> train mean
    for k in sp:
        sp[k] = sp[k].copy()
        sp[k][INPUTS] = sp[k][INPUTS].fillna(fill)
    return sp


def metrics(y, p, mape_floor=1.0):
    y, p = np.asarray(y), np.asarray(p)
    m = y >= mape_floor  # MAPE is unstable for near-zero targets
    return {"MAE": np.mean(np.abs(y - p)), "RMSE": np.sqrt(np.mean((y - p) ** 2)),
            "MAPE%": 100 * np.mean(np.abs(y[m] - p[m]) / y[m])}


def add_holidays(df):
    """US federal holidays + year-end closure; a workplace is near-empty on these days."""
    from pandas.tseries.holiday import USFederalHolidayCalendar
    hol = USFederalHolidayCalendar().holidays("2018-01-01", "2022-12-31")
    d = df.connectionTime.dt.tz_localize(None).dt.normalize()
    df = df.copy()
    df["is_holiday"] = d.isin(hol).astype(int)
    df["winter_break"] = (((d.dt.month == 12) & (d.dt.day >= 24)) | ((d.dt.month == 1) & (d.dt.day <= 1))).astype(int)
    pos = np.searchsorted(hol.values, d.values)
    nxt = hol.values[np.minimum(pos, len(hol) - 1)]
    prv = hol.values[np.maximum(pos - 1, 0)]
    df["days_to_holiday"] = np.clip((nxt - d.values).astype("timedelta64[D]").astype(int), 0, 7)
    df["days_from_holiday"] = np.clip((d.values - prv).astype("timedelta64[D]").astype(int), 0, 7)
    return df


HOL = ["is_holiday", "winter_break", "days_to_holiday", "days_from_holiday"]
