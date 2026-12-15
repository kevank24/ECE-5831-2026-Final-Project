"""Shared hourly-demand dataset builder (no torch/lightgbm import, so both scripts can use it)."""
import numpy as np
import pandas as pd

from common import ROOT, TZ, metrics

WINDOW, HORIZONS = 48, (1, 24)
ts = lambda s: pd.Timestamp(s, tz=TZ)
BOUNDS = {"train": (None, ts("2019-11-01")), "val": (ts("2019-11-01"), ts("2020-01-01")),
          "test": (ts("2020-01-01"), ts("2020-03-16")), "covid": (ts("2020-03-16"), None)}


def calendar(idx):
    h, d = idx.hour.to_numpy(), idx.dayofweek.to_numpy()
    return np.stack([np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24),
                     np.sin(2 * np.pi * d / 7), np.cos(2 * np.pi * d / 7), (d >= 5)], 1).astype(np.float32)


def occupancy(hourly):
    """Cars plugged in at the top of each hour, per site (known at forecast time)."""
    ses = pd.read_parquet(ROOT / "data" / "processed" / "sessions.parquet")
    occ = {}
    for site in hourly.columns:
        g = ses[ses.site == site]
        conn = np.sort(g.connectionTime.astype("int64").to_numpy())
        disc = np.sort(g.disconnectTime.astype("int64").to_numpy())
        t = hourly.index.astype("int64").to_numpy()
        occ[site] = np.searchsorted(conn, t, side="right") - np.searchsorted(disc, t, side="right")
    return pd.DataFrame(occ, index=hourly.index).astype(np.float32)


def build(hourly, horizon, occ=None):
    """Returns {split: dict(seq, static, y, site, raw arrays for baselines)}. `occ` adds a plugged-in-cars channel."""
    out = {s: {k: [] for k in ("seq", "static", "y", "site", "persist", "snaive24", "snaive168", "lags", "t")}
           for s in BOUNDS}
    scale = {}
    for si, site in enumerate(hourly.columns):
        x = hourly[site].dropna()
        tr = x[x.index < BOUNDS["train"][1]]
        scale[site] = tr.std()
        v = x.to_numpy(np.float32)
        z = v / scale[site]
        cal = calendar(x.index)
        if occ is not None:
            oc = occ[site].reindex(x.index).to_numpy(np.float32)
            oz = oc / oc[x.index < BOUNDS["train"][1]].std()
        for i in range(168, len(x) - horizon):  # origin index
            tgt = x.index[i + horizon]
            split = next(s for s, (lo, hi) in BOUNDS.items()
                         if (lo is None or tgt >= lo) and (hi is None or tgt < hi))
            o = out[split]
            chans = [z[i - WINDOW + 1:i + 1, None], cal[i - WINDOW + 1:i + 1]]
            if occ is not None:
                chans.append(oz[i - WINDOW + 1:i + 1, None])
            seq = np.concatenate(chans, 1)
            o["seq"].append(seq)
            st = [cal[i + horizon], [z[i + horizon - 24], z[i + horizon - 168]], np.eye(len(hourly.columns))[si]]
            if occ is not None:
                st.append([oz[i]])
            o["static"].append(np.concatenate(st))
            o["y"].append(v[i + horizon])
            o["t"].append(tgt.value // 3_600_000_000_000)  # hours since epoch
            o["site"].append(si)
            o["persist"].append(v[i])
            o["snaive24"].append(v[i + horizon - 24])
            o["snaive168"].append(v[i + horizon - 168])
            o["lags"].append(np.concatenate([z[i - 23:i + 1], oz[i - 23:i + 1]]) if occ is not None else z[i - 23:i + 1])
    for o in out.values():
        for k in o:
            o[k] = np.array(o[k], dtype=np.float32 if k != "site" else int)
    return out, scale


def report(name, d, pred, h, rows, extra=None):
    for scope, m in [("all", np.ones(len(d["y"]), bool))] + [(f"site{k}", d["site"] == k) for k in (0, 1)]:
        rows.append({"horizon": h, "model": name, "scope": scope, **metrics(d["y"][m], pred[m], mape_floor=5.0),
                     **(extra or {})})


