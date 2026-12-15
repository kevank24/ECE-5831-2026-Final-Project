"""Clean raw ACN-Data sessions and engineer session-level features."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROC_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
TIME_COLS = ["connectionTime", "disconnectTime", "doneChargingTime"]


def load_raw(path):
    df = pd.DataFrame(json.loads(Path(path).read_text()))
    df["site"] = Path(path).name.split("_")[0]
    for c in TIME_COLS:
        df[c] = pd.to_datetime(df[c], utc=True, errors="coerce").dt.tz_convert(
            "America/Los_Angeles"
        )
    first = df["userInputs"].map(_first_input)
    df["req_kwh"] = first.map(lambda d: d.get("kWhRequested", np.nan) if d else np.nan)
    df["req_miles"] = first.map(lambda d: d.get("milesRequested", np.nan) if d else np.nan)
    df["req_whpm"] = first.map(lambda d: d.get("WhPerMile", np.nan) if d else np.nan)
    df["req_departure"] = pd.to_datetime(
        first.map(lambda d: d.get("requestedDeparture") if d else None), utc=True, errors="coerce"
    ).dt.tz_convert("America/Los_Angeles")
    return df


def _first_input(inputs):
    """Earliest driver entry (by modifiedAt), closest to plug-in time; later edits may leak."""
    if not isinstance(inputs, list) or not inputs:
        return None
    return min(inputs, key=lambda d: pd.to_datetime(d.get("modifiedAt"), utc=True, errors="coerce")
               if d.get("modifiedAt") else pd.Timestamp.max.tz_localize("UTC"))


def clean(df):
    df = df.dropna(subset=["connectionTime", "disconnectTime", "kWhDelivered"]).copy()
    df["duration_h"] = (
        df["disconnectTime"] - df["connectionTime"]
    ).dt.total_seconds() / 3600
    df = df[(df.duration_h > 0.1) & (df.duration_h < 24)]
    df = df[(df.kWhDelivered > 0.1) & (df.kWhDelivered < 100)]
    return df.sort_values("connectionTime").reset_index(drop=True)


def _user_history(df):
    """Per-user running mean of past energy/duration (no leakage: shift before expanding)."""
    uid = df["site"] + ":" + df["userID"].fillna("unknown").astype(str)
    g = df.groupby(uid)
    for col, name in [("kWhDelivered", "user_mean_kwh"), ("duration_h", "user_mean_dur")]:
        df[name] = g[col].transform(lambda s: s.shift().expanding().mean())
    df["user_n_prev"] = g.cumcount()
    df["days_since_last"] = g["connectionTime"].diff().dt.total_seconds() / 86400
    df["user_last_kwh"] = g["kWhDelivered"].shift()
    df["user_last_dur"] = g["duration_h"].shift()
    df["user_med5_kwh"] = g["kWhDelivered"].transform(lambda s: s.shift().rolling(5, min_periods=1).median())
    df["user_med5_dur"] = g["duration_h"].transform(lambda s: s.shift().rolling(5, min_periods=1).median())
    df["user_std_kwh"] = g["kWhDelivered"].transform(lambda s: s.shift().expanding(min_periods=2).std())
    df["user_mean_arr"] = g["arr_hour"].transform(lambda s: s.shift().expanding().mean())
    df["user_mean_depart"] = g["depart_hour"].transform(lambda s: s.shift().expanding().mean())
    # Cold-start users fall back to the global mean (set from train split later).
    return df


def add_features(df):
    t = df["connectionTime"]
    df["arr_hour"] = t.dt.hour + t.dt.minute / 60
    df["arr_sin"] = np.sin(2 * np.pi * df["arr_hour"] / 24)
    df["arr_cos"] = np.cos(2 * np.pi * df["arr_hour"] / 24)
    df["dow"] = t.dt.dayofweek
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df["month"] = t.dt.month
    df["season"] = (t.dt.month % 12 // 3).astype(int)  # 0=winter .. 3=autumn
    df["has_user"] = df["userID"].notna().astype(int)
    df["depart_hour"] = df["disconnectTime"].dt.hour + df["disconnectTime"].dt.minute / 60
    df = _user_history(df)
    # driver-entered inputs (available at plug-in): requested energy / requested stay length
    df["has_input"] = df["req_kwh"].notna().astype(int)
    df["req_dur_h"] = (df["req_departure"] - df["connectionTime"]).dt.total_seconds() / 3600
    df.loc[(df.req_dur_h <= 0) | (df.req_dur_h > 48), "req_dur_h"] = np.nan
    return _station_context(df)


def _station_context(df):
    """Cars already plugged in at the site when each session arrives (uses only past events)."""
    df["n_concurrent"] = 0
    for site, g in df.groupby("site"):
        conn = np.sort(g.connectionTime.astype("int64").to_numpy())
        disc = np.sort(g.disconnectTime.astype("int64").to_numpy())
        t = g.connectionTime.astype("int64").to_numpy()
        df.loc[g.index, "n_concurrent"] = (
            np.searchsorted(conn, t, side="left") - np.searchsorted(disc, t, side="right")
        )
    return df


def hourly_demand(df):
    """Aggregate energy (kWh) per hour by spreading each session uniformly over its duration."""
    idx = pd.date_range(
        df.connectionTime.min().floor("h"),
        df.disconnectTime.max().ceil("h"),
        freq="h",
    )
    load = pd.Series(0.0, index=idx)
    for s, e, kwh in zip(df.connectionTime, df.disconnectTime, df.kWhDelivered):
        hrs = pd.date_range(s.floor("h"), e.floor("h"), freq="h")
        # overlap of [s, e] with each hour bucket
        starts = pd.Series(hrs).clip(lower=s)
        ends = (pd.Series(hrs) + pd.Timedelta(hours=1)).clip(upper=e)
        ov = (ends - starts).dt.total_seconds().clip(lower=0).to_numpy()
        if ov.sum() > 0:
            load.loc[hrs] += kwh * ov / ov.sum()
    return load.rename("kwh")


if __name__ == "__main__":
    import sys

    raw = pd.concat([load_raw(p) for p in sys.argv[1:]], ignore_index=True)
    df = clean(raw)
    df = add_features(df)
    df["site_id"] = (df["site"] == "jpl").astype(int)
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    keep = ["site", "site_id", "userID", "connectionTime", "disconnectTime", "kWhDelivered",
            "duration_h", "arr_hour", "arr_sin", "arr_cos", "dow", "is_weekend", "month",
            "season", "has_user", "user_mean_kwh", "user_mean_dur", "user_n_prev",
            "user_last_kwh", "user_last_dur", "user_med5_kwh", "user_med5_dur", "user_std_kwh",
            "user_mean_arr", "user_mean_depart", "n_concurrent",
            "has_input", "req_kwh", "req_dur_h", "req_miles", "req_whpm", "days_since_last"]
    df[keep].to_parquet(PROC_DIR / "sessions.parquet")
    pd.concat(
        {site: hourly_demand(g) for site, g in df.groupby("site")}, axis=1
    ).to_parquet(PROC_DIR / "hourly.parquet")
    print(df.groupby("site").size().to_dict(), df.connectionTime.min(), "->", df.connectionTime.max())
