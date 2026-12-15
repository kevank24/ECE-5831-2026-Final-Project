"""Feature-group ablation + importance + LightGBM hyperparameter sensitivity (test split)."""
import lightgbm as lgb
import pandas as pd

from common import INPUTS, ROOT, TARGETS, load_splits, metrics

GROUPS = {
    "calendar": ["arr_sin", "arr_cos", "dow", "is_weekend", "month", "season"],
    "site": ["site_id"],
    "user_history": ["has_user", "user_mean_kwh", "user_mean_dur", "user_n_prev", "user_last_kwh",
                     "user_last_dur", "user_med5_kwh", "user_med5_dur", "user_std_kwh",
                     "user_mean_arr", "user_mean_depart", "days_since_last"],
    "station_context": ["n_concurrent"],
    "driver_inputs": ["has_input", "req_kwh", "req_dur_h", "req_miles", "req_whpm"],
}
assert sorted(sum(GROUPS.values(), [])) == sorted(INPUTS)
sp = load_splits()


def model(**kw):
    p = dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=40,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
    return lgb.LGBMRegressor(**{**p, **kw})


def score(feats, col, **kw):
    m = model(**kw).fit(sp["train"][feats], sp["train"][col])
    return metrics(sp["test"][col], m.predict(sp["test"][feats])), m


abl, imp, hp = [], [], []
for tname, col in TARGETS.items():
    full, m = score(INPUTS, col)
    abl.append({"target": tname, "setting": "all features", **full})
    for g, cols in GROUPS.items():
        r, _ = score([f for f in INPUTS if f not in cols], col)
        abl.append({"target": tname, "setting": f"drop {g}", **r})
    imp += [{"target": tname, "feature": f, "gain_share": v / m.booster_.feature_importance("gain").sum()}
            for f, v in zip(INPUTS, m.booster_.feature_importance("gain"))]
    for nl in (7, 15, 31, 63):
        for ne in (200, 600, 1200):
            r, _ = score(INPUTS, col, num_leaves=nl, n_estimators=ne)
            hp.append({"target": tname, "num_leaves": nl, "n_estimators": ne, **r})

abl, imp, hp = pd.DataFrame(abl), pd.DataFrame(imp), pd.DataFrame(hp)
abl.to_csv(ROOT / "reports" / "ablation_features.csv", index=False)
imp.sort_values(["target", "gain_share"], ascending=[True, False]).to_csv(ROOT / "reports" / "importance.csv", index=False)
hp.to_csv(ROOT / "reports" / "ablation_hparams.csv", index=False)
print(abl.round(2).to_string(index=False))
print(imp.sort_values("gain_share", ascending=False).groupby("target").head(5).round(3).to_string(index=False))
print(hp.pivot_table(index=["target", "num_leaves"], columns="n_estimators", values="MAE").round(2))
