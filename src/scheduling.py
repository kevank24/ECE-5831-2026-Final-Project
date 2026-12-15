"""Smart-charging demo: schedule charging under a site power cap using predicted energy / stay length.

Replays the test period (Jan to mid-Mar 2020) per site in 15-minute steps. Each EV can draw at most
MAX_KW; the site total is capped at a fraction of its uncontrolled peak. Cars charge until they have
received their true energy (kWhDelivered) or leave (true disconnect). Policies:
  uncapped      - no cap (reference)
  fcfs          - first come first served under the cap
  llf_pred      - least-laxity-first using MODEL-PREDICTED energy and departure (LightGBM + GRU ensemble)
  llf_pred_safe - same, with conservative predictions (stay x0.8, energy x1.1)
  llf_oracle    - least-laxity-first with true energy and departure (upper bound)
Metrics: energy delivered / energy demanded (%), sessions served in full (%), peak site load.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd

from common import HOL, INPUTS, ROOT, TARGETS, add_holidays, load_splits

DT, MAX_KW = 0.25, 6.6
CAPS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
P = dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=40,
         subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)

sp = {k: add_holidays(v) for k, v in load_splits().items()}
te = sp["test"].copy()
seq = np.load(ROOT / "reports" / "seq_preds.npz")["test"]  # GRU predictions, same row order as the test split
F = INPUTS + HOL
for j, (tname, col) in enumerate(TARGETS.items()):
    gbm = lgb.LGBMRegressor(**{**P, "objective": "l1"}).fit(sp["train"][F], np.log1p(sp["train"][col]))
    te[f"pred_{tname}"] = (np.expm1(gbm.predict(te[F])) + seq[:, j]) / 2  # ensemble: LightGBM (log+L1) + GRU
te["pred_energy"] = te.pred_energy.clip(lower=0.5)
te["pred_duration"] = te.pred_duration.clip(lower=0.25)


def simulate(g, policy, cap_kw):
    t0 = g.connectionTime.min().floor("15min")
    step = lambda s: ((s - t0).dt.total_seconds() / 3600 / DT).to_numpy()
    a, d = np.ceil(step(g.connectionTime)).astype(int), np.floor(step(g.disconnectTime)).astype(int)
    need = g.kWhDelivered.to_numpy(float)
    dur_true = (d - a) * DT
    if policy in ("llf_pred", "llf_pred_safe"):
        k_d, k_e = (1.0, 1.0) if policy == "llf_pred" else (0.8, 1.1)
        p_dep, p_need = a + g.pred_duration.to_numpy() * k_d / DT, g.pred_energy.to_numpy() * k_e
    else:  # oracle (also used as placeholders for fcfs / uncapped)
        p_dep, p_need = d.astype(float), need
    got = np.zeros(len(g))
    load = np.zeros(d.max() + 1)
    order_arrival = np.argsort(a, kind="stable")
    for t in range(a.min(), d.max()):
        act = np.where((a <= t) & (d > t) & (got < need - 1e-9))[0]
        if len(act) == 0:
            continue
        if policy == "fcfs":
            act = act[np.argsort(a[act], kind="stable")]
        elif policy.startswith("llf"):
            rem = np.maximum(p_need[act] - got[act], 0.5)
            lax = (p_dep[act] - t) * DT - rem / MAX_KW
            act = act[np.argsort(lax, kind="stable")]
        left = np.inf if policy == "uncapped" else cap_kw
        for i in act:
            kw = min(MAX_KW, (need[i] - got[i]) / DT, left)
            if kw <= 0:
                break
            got[i] += kw * DT
            load[t] += kw
            left -= kw
    return got, need, load


rows = []
for site, g in te.groupby("site"):
    g = g.reset_index(drop=True)
    _, _, base_load = simulate(g, "uncapped", None)
    peak = base_load.max()
    for frac in (None,) + CAPS:
        policies = ["uncapped"] if frac is None else ["fcfs", "llf_pred", "llf_pred_safe", "llf_oracle"]
        for pol in policies:
            got, need, load = simulate(g, pol, None if frac is None else frac * peak)
            rows.append({"site": site, "cap_frac": frac or 1.0, "policy": pol,
                         "energy_delivered_%": 100 * got.sum() / need.sum(),
                         "sessions_full_%": 100 * np.mean(got >= need - 1e-6),
                         "peak_kW": load.max(), "uncapped_peak_kW": peak, "n_sessions": len(g)})
        print(site, frac, flush=True)
res = pd.DataFrame(rows)
res.to_csv(ROOT / "reports" / "scheduling.csv", index=False)
print(res.round(1).to_string(index=False))
