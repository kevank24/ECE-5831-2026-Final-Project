"""Session-level improvement experiments (LightGBM only): loss, target transform, holidays, tuning."""
import random

import lightgbm as lgb
import numpy as np
import pandas as pd

from common import HOL, INPUTS, ROOT, TARGETS, add_holidays, load_splits, metrics

sp = {k: add_holidays(v) for k, v in load_splits().items()}
BASE = dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=40,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
rows = []


def run(tname, col, name, feats, objective="regression", log=False, **hp):
    f, inv = (np.log1p, np.expm1) if log else (lambda x: x, lambda x: x)
    m = lgb.LGBMRegressor(**{**BASE, **hp}, objective=objective)
    m.fit(sp["train"][feats], f(sp["train"][col]))
    out = {}
    for s in ("val", "test", "covid"):
        out[s] = metrics(sp[s][col], inv(m.predict(sp[s][feats])))
    rows.append({"target": tname, "variant": name, **{f"{s}_{k}": v for s, d in out.items() for k, v in d.items()}})
    return out["val"]["MAE"]


for tname, col in TARGETS.items():
    run(tname, col, "baseline (L2)", INPUTS)
    run(tname, col, "L1 loss", INPUTS, objective="l1")
    run(tname, col, "huber", INPUTS, objective="huber", alpha=3.0)
    run(tname, col, "log target", INPUTS, log=True)
    run(tname, col, "log target + L1", INPUTS, objective="l1", log=True)
    run(tname, col, "+ holidays (L2)", INPUTS + HOL)
    run(tname, col, "+ holidays, L1", INPUTS + HOL, objective="l1")
    run(tname, col, "+ holidays, log+L1", INPUTS + HOL, objective="l1", log=True)
    # random search on validation MAE, best objective family chosen by the rows above
    rng = random.Random(0)
    best, best_hp = np.inf, None
    for _ in range(30):
        hp = dict(num_leaves=rng.choice([15, 31, 63, 127]), learning_rate=rng.choice([0.02, 0.04, 0.08]),
                  n_estimators=rng.choice([300, 600, 1000]), min_child_samples=rng.choice([10, 20, 40, 80]),
                  colsample_bytree=rng.choice([0.5, 0.7, 0.9]), reg_lambda=rng.choice([0, 1, 10]))
        m = lgb.LGBMRegressor(**{**BASE, **hp}, objective="l1").fit(sp["train"][INPUTS + HOL], sp["train"][col])
        v = np.abs(m.predict(sp["val"][INPUTS + HOL]) - sp["val"][col]).mean()
        if v < best:
            best, best_hp = v, hp
    run(tname, col, f"+ holidays, L1, tuned {best_hp}", INPUTS + HOL, objective="l1", **best_hp)

res = pd.DataFrame(rows)
res.to_csv(ROOT / "reports" / "exp_session.csv", index=False)
show = res[["target", "variant", "val_MAE", "test_MAE", "test_RMSE", "test_MAPE%", "covid_MAE"]]
print(show.round(2).to_string(index=False))
