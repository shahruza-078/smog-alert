"""ensemble_compare.py  [A]  Week 14: the four ensemble models + a winter-by-year check.

    python ensemble_compare.py
    python ensemble_compare.py --feature-set trend_weather

What it does (TRAIN DATA ONLY, the test set is never opened)
  * Same time-ordered cross-validation as train.py, for: AdaBoost, Bagging, GradientBoosting,
    RandomForest. Persistence and linear regression (our v1 model) are run on the same folds as the
    reference, so the numbers can be compared directly.
  * Winter check: the out-of-fold error of every model, split by winter (Dec-Feb) and by the rest
    of the year. Shows whether winter is always the hard part and how many winters we really have.
Writes logs/ensemble_compare.csv, logs/winter_by_year.csv and one row per model in the experiment log.
Nothing here changes model_v1. A better model would be released as v2 (see docs/release_v1.md).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import (AdaBoostRegressor, BaggingRegressor, GradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.tree import DecisionTreeRegressor

import config
import data_sources
import features
import train

REFERENCE = ("persistence", "linear_regression")
WINTER_MONTHS = (12, 1, 2)


def ensemble_pipelines():
    """The four models the instructor named. Small, shallow trees: we have ~1000 days, not 100 000."""
    mk = train.make_pipeline
    return {
        "adaboost": mk(AdaBoostRegressor(
            estimator=DecisionTreeRegressor(max_depth=3, min_samples_leaf=20, random_state=0),
            n_estimators=100, learning_rate=0.05, random_state=0)),
        "bagging": mk(BaggingRegressor(
            estimator=DecisionTreeRegressor(max_depth=6, min_samples_leaf=10, random_state=0),
            n_estimators=100, random_state=0)),
        "gradient_boosting": mk(GradientBoostingRegressor(
            n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
            min_samples_leaf=20, random_state=0)),
        "random_forest": mk(RandomForestRegressor(
            n_estimators=300, max_depth=8, min_samples_leaf=10, random_state=0, n_jobs=1)),
    }


def winter_label(date):
    """'2024/25' for Dec 2024, Jan 2025 and Feb 2025; 'rest of year' for every other month."""
    if date.month not in WINTER_MONTHS:
        return "rest of year"
    start = date.year if date.month == 12 else date.year - 1
    return f"{start}/{str(start + 1)[-2:]}"


def winter_table(oof, models):
    """MAE per model for every winter and for the rest of the year (out-of-fold days only)."""
    seen = oof.dropna(subset=[f"pred_{m}" for m in models])
    groups = pd.Series([winter_label(d) for d in seen.index], index=seen.index, name="period")
    rows = []
    for period in sorted(set(groups), key=lambda p: (p == "rest of year", p)):
        part = seen[groups == period]
        row = {"period": period, "days": len(part)}
        for m in models:
            row[m] = float((part["y_true"] - part[f"pred_{m}"]).abs().mean())
        rows.append(row)
    return pd.DataFrame(rows)


def compare(daily, feature_set="base", threshold=None, echo=print, logs_dir=train.LOGS_DIR, log=True):
    thr = config.UNHEALTHY_THRESHOLD if threshold is None else float(threshold)
    logs_dir = Path(logs_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)
    tr = data_sources.load_train(daily)                                   # TRAIN ROWS ONLY
    X_all, y_reg, y_clf = features.make_dataset(tr, thr)
    X = X_all[features.FEATURE_SETS[feature_set]]
    if len(X) < train.MIN_ROWS:
        raise SystemExit(f"Only {len(X)} usable training days (need {train.MIN_ROWS}).")

    pipes = {k: v for k, v in train.candidate_pipelines().items() if k in REFERENCE}
    pipes.update(ensemble_pipelines())
    echo(f"Training rows: {len(X)} ({X.index.min().date()} .. {X.index.max().date()}); test part not touched.")
    results, oof = train.cv_evaluate(X, y_reg, y_clf, pipes, thr)

    ref = results["linear_regression"]["mae"]
    echo(f"\nCross-validation ({train.N_SPLITS} time-ordered folds), MAE in ug/m3, lower is better.")
    echo(f"{'model':<20}{'MAE':>8}{'+/-':>7}{'recall':>9}{'precision':>11}")
    table = []
    for name, r in results.items():
        rec = "   n/a" if r["recall"] is None else f"{r['recall']:>9.2f}"
        pre = "   n/a" if r["precision"] is None else f"{r['precision']:>11.2f}"
        echo(f"{name:<20}{r['mae']:>8.2f}{r['mae_std']:>7.2f}{rec}{pre}")
        table.append({"model": name, "mae": round(r["mae"], 3), "mae_std": round(r["mae_std"], 3),
                      "recall": r["recall"], "precision": r["precision"]})
    pd.DataFrame(table).to_csv(logs_dir / "ensemble_compare.csv", index=False)

    winters = winter_table(oof, list(pipes))
    winters.round(2).to_csv(logs_dir / "winter_by_year.csv", index=False)
    echo("\nMAE by winter (Dec-Feb) and the rest of the year, out-of-fold days only:")
    echo(winters.round(2).to_string(index=False))
    n_winters = int((winters["period"] != "rest of year").sum())
    echo(f"\nWinters with out-of-fold days: {n_winters}. Fewer than 3 winters = be careful with conclusions.")

    best = min(ensemble_pipelines(), key=lambda m: results[m]["mae"])
    if results[best]["mae"] < ref - 0.15:
        verdict = f"{best} beats linear regression ({results[best]['mae']:.2f} vs {ref:.2f}): a candidate for v2."
    else:
        verdict = (f"No ensemble clearly beats linear regression ({ref:.2f}); best is {best} "
                   f"({results[best]['mae']:.2f}). v1 stays.")
    echo(verdict)

    if log:
        path = logs_dir / "experiment_log.csv"
        tag = "" if feature_set == "base" else f" [{feature_set}]"
        why = {"adaboost": "Instructor asked: boosting with reweighted shallow trees",
               "bagging": "Instructor asked: many trees on random resamples, averaged",
               "gradient_boosting": "Instructor asked: trees added one by one to fix the last errors",
               "random_forest": "Instructor asked: bagging plus random feature choice at each split"}
        for name in ensemble_pipelines():
            r = results[name]
            kept = ("Yes - beats linear regression" if r["mae"] < ref - 0.15
                    else "No - linear regression is better or the same")
            rec = "n/a" if r["recall"] is None else f"{r['recall']:.2f}"
            pre = "n/a" if r["precision"] is None else f"{r['precision']:.2f}"
            train.log_run(path, f"{name}{tag} ({train.N_SPLITS}-fold time CV, threshold {thr:g})", why[name],
                          f"MAE {r['mae']:.2f} +/- {r['mae_std']:.2f}; recall {rec}; precision {pre}", kept)
        worst = winters[winters["period"] != "rest of year"]
        if len(worst):
            rest = winters[winters["period"] == "rest of year"]
            text = (f"linear regression MAE: winters {worst['linear_regression'].mean():.2f}"
                    + (f", rest of year {rest['linear_regression'].iloc[0]:.2f}" if len(rest) else "")
                    + f" ({n_winters} winters)")
            train.log_run(path, f"Winter-by-year check{tag}", "Instructor asked: how were past winters?", text, "Info")
    return {"results": results, "winters": winters, "verdict": verdict, "oof": oof}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["db", "csv"], default="db")
    ap.add_argument("--feature-set", default="base", choices=list(features.FEATURE_SETS))
    a = ap.parse_args()
    compare(train.load_daily(a.source), feature_set=a.feature_set)


if __name__ == "__main__":
    main()
