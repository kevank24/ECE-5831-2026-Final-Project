# Final results

Data: Caltech ACN-Data, Caltech + JPL sites, Apr 2018 - Sep 2021 (about 64,700 cleaned sessions; API has nothing later).
Split (chronological): train through Oct 2019, validation Nov-Dec 2019, **test Jan - mid-Mar 2020** (pre-COVID),
"covid" = after mid-Mar 2020 (distribution-shift check). Model/hyperparameter choices use validation only.
Metrics: MAE, RMSE, MAPE (MAPE only on targets >= 1 kWh / 1 h for sessions, >= 5 kWh for hourly demand).

## 1. Session level (test period)
| Target | Predict mean | Linear reg. | LightGBM | MLP | GRU over driver history | LightGBM + GRU |
|---|---|---|---|---|---|---|
| Energy MAE (kWh) | 7.76 | 3.83 | 3.04 | 3.14 | 2.94 | **2.91** |
| Duration MAE (h) | 3.03 | 1.57 | 1.32 | 1.37 | 1.31 | **1.30** |
Best energy MAPE 35.5%, duration 29.1% (`ensemble2.csv`). Original first baseline (base features, L2 LightGBM): 3.81 kWh / 1.48 h.

Feature ablation (LightGBM, MAE increase when a group is removed; energy / duration):
arrival time + calendar +1.14 kWh / +0.27 h; driver history +0.38 / +0.26; cars already plugged in +0.07 / 0.00;
driver-entered request about 0 once history is present (it overlaps with history; it helped most when history was absent);
site about 0. LightGBM hyperparameters: insensitive (energy MAE 3.18-3.41 over leaves 7-63, trees 200-1200).
Holiday features: no measurable gain. Error by driver experience: first-time drivers about 2.4x worse than frequent drivers but are <1% of test sessions.

## 2. Hourly site demand (MAE kWh/hour; test period)
| Model | 1 h ahead | 24 h ahead |
|---|---|---|
| Same as last hour / yesterday | 4.34 | 11.44 |
| Same as last week | 8.39 | 8.39 |
| LightGBM (rich features, L1) | 2.22 | 4.82 |
| Neural MLP (same features) | 2.29 | 4.69 |
| LSTM (48 h sequence + same features) | 2.11 | 4.75 |
| Average of the three | 2.12 | **4.61** |
First LSTM (no rich features): 2.30 / 5.59. Rich features = same-hour lags (1-7 days, 1-4 weeks), rolling means, holiday flags.

## 3. After the COVID shift (24 h ahead MAE; all-rows of the post-2020-03-16 period)
| Model | trained once | retrained |
|---|---|---|
| Same as yesterday | 4.68 | - |
| LightGBM | 3.68 | 3.41 |
| Neural MLP | 5.45 | 3.36 |
| LightGBM + MLP | 4.26 | **3.29** |
| LSTM | 5.30 | 3.65 (retrained every 90 days) |
Retraining: every 30 days on the previous 365 days (LightGBM, MLP, ensemble); LSTM every 90 days with one seed,
so the LSTM row is not like-for-like. At 1 h ahead the retrained LightGBM is best (1.94). Session-level retraining
(LightGBM): energy MAE 4.94 -> 4.13 kWh, duration 1.90 -> 1.58 h.

## 4. Smart-charging demo (test period, per-site cap as % of uncontrolled peak; energy delivered %)
| Site, cap | First come first served | Using predictions | Perfect information |
|---|---|---|---|
| Caltech 30% | 92.8 | 96.8 | 98.0 |
| Caltech 40% | 96.6 | 98.4 | 98.8 |
| JPL 30% | 91.4 | 93.3 | 96.3 |
| JPL 40% | 97.8 | 99.1 | 99.7 |
Caps of 60% or more cost almost nothing under any policy. At very tight caps the prediction-based scheduler leaves more
sessions only partly charged (JPL 20% cap: 34% of sessions fully charged vs 59% for first come first served), because it
spreads power to maximise total energy. Assumes 6.6 kW per EV, 15-minute steps.

## Honest limitations
- One 2.5-month test window; gaps below about 0.05 kWh (e.g. 3.07 vs 3.04) are within noise.
- Neural models match, but do not clearly beat, boosted trees; the gains came from features, loss choice, and retraining.
- Session error stays near 30-35% MAPE; much of it is driver behaviour not in the data.
- Forecasts underestimate Caltech's highest peaks (see figure 3).
- Hourly LSTM retraining cadence (90 days, 1 seed) differs from the others (30 days).
- Driver-entered requests exist for about 52% of Caltech and 94% of JPL sessions; only the first entry is used (later edits could leak).

## Files
`figures/` (6 PNGs), `baselines.csv`, `mlp.csv`, `seqmodel.csv`, `ensemble2.csv`, `ablation_*.csv`, `importance.csv`, `shift.csv`,
`hourly_baselines.csv`, `hourly_exp.csv`, `hourly_mlp.csv`, `hourly_lstm.csv`, `hourly_ensemble.csv`, `scheduling.csv`.
