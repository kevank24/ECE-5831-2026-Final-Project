"""Presentation figures (static PNGs, light surface; palette slots 1-3 validated all-pairs)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import ROOT, TARGETS, load_splits

R, OUT = ROOT / "reports", ROOT / "reports" / "figures"
OUT.mkdir(exist_ok=True)
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
BLUE, ORANGE, AQUA, GRAY, LGRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984", "#c3c2b7"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
                     "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.edgecolor": GRID, "font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.axisbelow": True, "font.family": "sans-serif"})


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def bars(ax, labels, vals, colors, fmt="{:.2f}", ylabel=None, horizontal=False):
    pos = np.arange(len(vals))
    (ax.barh(pos, vals, color=colors, height=0.62) if horizontal else ax.bar(pos, vals, color=colors, width=0.62))
    for p, v in zip(pos, vals):  # direct value labels (aqua fails 3:1 contrast, so labels are required)
        if horizontal:
            ax.text(v, p, " " + fmt.format(v), va="center", color=INK, fontsize=11)
        else:
            ax.text(p, v, fmt.format(v), ha="center", va="bottom", color=INK, fontsize=11)
    (ax.set_yticks if horizontal else ax.set_xticks)(pos)
    (ax.set_yticklabels if horizontal else ax.set_xticklabels)(labels)
    if horizontal:
        ax.invert_yaxis(); ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
    if ylabel:
        (ax.set_xlabel if horizontal else ax.set_ylabel)(ylabel)


# 1) session-level: model comparison -------------------------------------------------------
sp = load_splits()
e2, bl = pd.read_csv(R / "ensemble2.csv"), pd.read_csv(R / "baselines.csv")
fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))
for ax, (tname, col), unit in zip(axes, TARGETS.items(), ("kWh", "hours")):
    mean = np.abs(sp["test"][col] - sp["train"][col].mean()).mean()
    lin = bl[(bl.features == "hist+inputs") & (bl.target == tname) & (bl.model == "linreg") & (bl.split == "test")].MAE.iloc[0]
    g = lambda m: e2[(e2.target == tname) & (e2.model == m) & (e2.split == "test")].MAE.iloc[0]
    rows = [("Predict\nmean", mean, LGRAY), ("Linear\nreg.", lin, GRAY), ("LightGBM", g("lightgbm (L1)"), BLUE),
            ("MLP", g("mlp"), ORANGE), ("GRU\n(history)", g("gru sequence"), ORANGE),
            ("LightGBM\n+ GRU", g("ens: lgbm(L1+log) + gru"), AQUA)]
    bars(ax, [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows], ylabel=f"Test MAE ({unit}), lower is better")
    ax.set_title(f"{'Energy per session' if tname == 'energy' else 'Session duration'}", loc="left", color=INK, fontsize=14)
fig.suptitle("Session level: neural models match boosted trees; the ensemble is best", x=0.01, ha="left", fontsize=15)
save(fig, "1_session_models.png")

# 2) what drives the prediction ----------------------------------------------------------------
ab = pd.read_csv(R / "ablation_features.csv")
names = {"drop user_history": "Driver history", "drop driver_inputs": "Driver's requested kWh / departure",
         "drop calendar": "Arrival time & calendar", "drop station_context": "Cars already plugged in", "drop site": "Site (Caltech vs JPL)"}
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
for ax, tname, unit in zip(axes, TARGETS, ("kWh", "hours")):
    a = ab[ab.target == tname].set_index("setting")
    d = (a.MAE - a.loc["all features", "MAE"]).drop("all features").rename(index=names).sort_values(ascending=False)
    bars(ax, d.index.tolist(), d.values, [BLUE] * len(d), fmt="{:+.2f}", ylabel=f"Change in test MAE ({unit}) when removed", horizontal=True)
    ax.set_title("Energy per session" if tname == "energy" else "Session duration", loc="left", fontsize=14)
fig.suptitle("What the models rely on: driver history and arrival time; site and congestion add nothing", x=0.01, ha="left", fontsize=15)
save(fig, "2_feature_importance.png")

# 3) forecast vs actual for one test week ----------------------------------------------------
def load_preds(model, h):
    return pd.read_parquet(R / f"hourly_preds_{model}_h{h}.parquet")
a, b = load_preds("lgbm", 24), load_preds("mlp", 24)
m = a[a.split == "test"].merge(b[b.split == "test"], on=["t", "site"], suffixes=("_g", "_m"))
m["pred"] = (m.pred_g + m.pred_m) / 2
m["time"] = pd.to_datetime(m.t * 3600, unit="s", utc=True).dt.tz_convert("America/Los_Angeles")
fig, axes = plt.subplots(2, 1, figsize=(13, 6.4), sharex=True)
for ax, site, name in zip(axes, (0, 1), ("Caltech", "JPL")):
    w = m[(m.site == site) & (m.time >= "2020-01-13") & (m.time < "2020-01-20")].sort_values("time")
    ax.plot(w.time, w.y_g, color=INK, lw=1.8, label="Actual")
    ax.plot(w.time, w.pred, color=BLUE, lw=1.8, label="Forecast made 24 hours earlier")
    ax.set_ylabel("Site demand (kWh / hour)"); ax.set_title(name, loc="left", fontsize=13)
    ax.margins(x=0)
axes[0].legend(frameon=False, loc="upper right", ncol=2)
axes[1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%a %b %d"))
fig.suptitle("Hourly demand, one test week: the daily pattern is captured, but peak heights are underestimated at Caltech", x=0.01, ha="left", fontsize=15)
save(fig, "3_forecast_week.png")

# 4) hourly demand: accuracy + effect of retraining ------------------------------------------
ens, base = pd.read_csv(R / "hourly_ensemble.csv"), pd.read_csv(R / "hourly_baselines.csv")
bsel = lambda mod, split, h: base[(base.model == mod) & (base.split == split) & (base.horizon == h) & (base.scope == "all")].MAE.iloc[0]
fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))
for ax, h, title in zip(axes, (1, 24), ("1 hour ahead", "24 hours ahead")):
    e = lambda mod, s: ens[(ens.model == mod) & (ens.split == s) & (ens.horizon == h)].MAE.iloc[0]
    rows = [("Same as\nlast hour" if h == 1 else "Same as\nyesterday", bsel("persistence", "test", h), LGRAY),
            ("Same as\nlast week", bsel("seasonal_naive_168h", "test", h), GRAY),
            ("LightGBM", e("lgbm", "test"), BLUE), ("Neural\nMLP", e("mlp", "test"), ORANGE),
            ("LSTM", e("lstm", "test"), ORANGE), ("Average of\nall three", e("ens3", "test"), AQUA)]
    bars(ax, [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows], ylabel="Test MAE (kWh per hour), lower is better")
    ax.set_title(title, loc="left", fontsize=14)
fig.suptitle("Hourly site demand: learned models cut error in half versus naive forecasts", x=0.01, ha="left", fontsize=15)
save(fig, "4_hourly_models.png")

fig, ax = plt.subplots(figsize=(8.5, 5.2))
labels = [("LightGBM", "lgbm", BLUE), ("Neural MLP", "mlp", ORANGE), ("LightGBM + MLP", "ens", AQUA)]
x = np.arange(len(labels))
st = [ens[(ens.model == k) & (ens.split == "covid static") & (ens.horizon == 24)].MAE.iloc[0] for _, k, _ in labels]
wf = [ens[(ens.model == k) & (ens.split == "covid walk-forward") & (ens.horizon == 24)].MAE.iloc[0] for _, k, _ in labels]
ax.bar(x - 0.2, st, 0.38, color=LGRAY, label="Trained once (before Mar 2020)")
ax.bar(x + 0.2, wf, 0.38, color=[c for *_, c in labels], label="Retrained every 30 days")
for xi, v in zip(x - 0.2, st): ax.text(xi, v, f"{v:.2f}", ha="center", va="bottom", fontsize=11)
for xi, v in zip(x + 0.2, wf): ax.text(xi, v, f"{v:.2f}", ha="center", va="bottom", fontsize=11)
yd = bsel("persistence", "covid", 24)
ax.axhline(yd, color=INK2, ls="--", lw=1.2); ax.text(-0.48, yd + 0.06, f"same as yesterday: {yd:.2f}", ha="left", va="bottom", color=INK2, fontsize=11)
ax.set_ylim(0, 7.2)
ax.set_xticks(x); ax.set_xticklabels([l for l, *_ in labels]); ax.set_ylabel("MAE after Mar 2020 (kWh per hour)")
ax.legend(frameon=False, loc="upper right")
ax.set_title("After COVID changed behavior, retraining on recent data fixes the forecast", loc="left", fontsize=14)
save(fig, "5_retraining.png")

# 5) smart-charging demo --------------------------------------------------------------------
s = pd.read_csv(R / "scheduling.csv")
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
for ax, site, name in zip(axes, ("caltech", "jpl"), ("Caltech", "JPL")):
    d = s[(s.site == site) & (s.policy != "uncapped") & (s.cap_frac <= 0.6)]
    for pol, col, lab, ls in (("fcfs", GRAY, "First come, first served", "-"), ("llf_pred", BLUE, "Scheduler using predictions", "-"),
                              ("llf_oracle", AQUA, "Perfect information (upper bound)", "--")):
        q = d[d.policy == pol].sort_values("cap_frac")
        ax.plot(q.cap_frac * 100, q["energy_delivered_%"], color=col, lw=2.4, ls=ls, marker="o", ms=6, label=lab)
    ax.set_xlabel("Power cap (% of uncontrolled peak)"); ax.set_title(name, loc="left", fontsize=14)
    ax.set_xticks([60, 50, 40, 30, 20]); ax.invert_xaxis()
axes[0].set_ylabel("Requested energy delivered (%)")
axes[0].legend(frameon=False, loc="lower left")
fig.suptitle("Smart charging: predictions recover most of the gap to a perfect scheduler at moderate power caps", x=0.01, ha="left", fontsize=15)
save(fig, "6_scheduling.png")
