"""learning_curve.py  [A]  Week 12: does MORE DATA help?

    python learning_curve.py                            # linear regression
    python learning_curve.py --model hist_gradient_boosting

How it works (train data only, time order kept)
  * The newest 20% of the training days are the fixed validation part.
  * We train on the most recent k days that come before it (a 7-day gap in between), for growing k.
  * If the validation error keeps falling as k grows, more data helps. If it flattens, more data
    will not fix the model: it needs better inputs or a different model.
Writes logs/learning_curve_<model>.csv (and a .png if matplotlib is installed) and one row in the
experiment log.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error

import config
import data_sources
import features
import train

SIZES = (90, 180, 365, 540, 730, 900, 1100)


def curve(daily, model="linear_regression", feature_set="base", sizes=SIZES, val_frac=0.2, threshold=None):
    thr = config.UNHEALTHY_THRESHOLD if threshold is None else float(threshold)
    tr = data_sources.load_train(daily)                                   # TRAIN ROWS ONLY
    X_all, y, _ = features.make_dataset(tr, thr)
    X = X_all[features.FEATURE_SETS[feature_set]]
    pipes = train.candidate_pipelines(extra=True)
    if model not in pipes:
        raise SystemExit(f"Unknown model '{model}'. Choose one of: {', '.join(pipes)}")
    n_val = max(30, int(len(X) * val_frac))
    X_val, y_val = X.iloc[-n_val:], y.iloc[-n_val:]
    X_pool, y_pool = X.iloc[: len(X) - n_val - train.CV_GAP], y.iloc[: len(X) - n_val - train.CV_GAP]
    rows = []
    for k in sorted(set(list(sizes) + [len(X_pool)])):
        if k > len(X_pool) or k < 30:
            continue
        Xk, yk = X_pool.iloc[-k:], y_pool.iloc[-k:]                      # the most recent k days before the gap
        m = clone(pipes[model]).fit(Xk, yk)
        rows.append({"train_days": k, "train_mae": mean_absolute_error(yk, m.predict(Xk)),
                     "val_mae": mean_absolute_error(y_val, m.predict(X_val))})
    persistence = mean_absolute_error(y_val, clone(pipes["persistence"]).fit(X_pool, y_pool).predict(X_val))
    out = pd.DataFrame(rows).round(3)
    out.attrs.update({"persistence_val_mae": float(persistence), "n_val": int(n_val)})
    return out


def verdict(out):
    """One honest sentence about the curve."""
    first, last = out["val_mae"].iloc[0], out["val_mae"].iloc[-1]
    half = out["val_mae"].iloc[len(out) // 2]
    if last < half - 0.15:
        return "More data still helps: the validation error is still falling."
    if last > first + 0.1:
        return "More data does NOT help (it even gets worse): older days may behave differently."
    return "The curve is flat: more data would help little. Better inputs or a different model are needed."


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["db", "csv"], default="db")
    ap.add_argument("--model", default="linear_regression")
    ap.add_argument("--feature-set", default="base", choices=list(features.FEATURE_SETS))
    a = ap.parse_args()
    out = curve(train.load_daily(a.source), a.model, a.feature_set)
    print(out.to_string(index=False))
    print(f"\nPersistence on the same validation days: MAE {out.attrs['persistence_val_mae']:.2f}")
    text = verdict(out)
    print(text)
    logs = Path(train.LOGS_DIR)
    logs.mkdir(exist_ok=True)
    out.to_csv(logs / f"learning_curve_{a.model}.csv", index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ax = out.plot(x="train_days", y=["train_mae", "val_mae"], marker="o", figsize=(6, 4))
        ax.axhline(out.attrs["persistence_val_mae"], color="gray", linestyle="--", label="persistence (val)")
        ax.set_xlabel("training days (most recent)"); ax.set_ylabel("MAE, ug/m3"); ax.legend()
        ax.set_title(f"Learning curve: {a.model}")
        plt.tight_layout(); plt.savefig(logs / f"learning_curve_{a.model}.png", dpi=150)
        print(f"Plot saved to logs/learning_curve_{a.model}.png")
    except ImportError:
        print("Tip: pip install matplotlib to also get a plot.")
    train.log_run(logs / "experiment_log.csv", f"Learning curve of {a.model} ({a.feature_set})",
                  "Does more data help? (week 12)",
                  f"val MAE {out['val_mae'].iloc[0]:.2f} at {int(out['train_days'].iloc[0])} days -> "
                  f"{out['val_mae'].iloc[-1]:.2f} at {int(out['train_days'].iloc[-1])} days. {text}", "Info")


if __name__ == "__main__":
    main()
