"""train.py  [A]  Evaluate the baselines on TRAIN data only and (optionally) save model v0.

    python train.py                          # cross-validation, writes the experiment log
    python train.py --save                   # also saves models/model_v0.joblib + .json
    python train.py --save --version 1 --model linear_regression --classifier logistic_balanced --cutoff 0.4
                                             # week 13: the release model (number + flag), never overwrites
    python train.py --week12                 # week 12: also kNN, decision tree, gradient boosting, flag classifiers
    python train.py --all-sets               # week 11: compare feature sets (base, trend, trend_weather)
    python train.py --why "tried X"          # your reason goes into logs/experiment_log.csv

Rules enforced here
  * Only data_sources.load_train() rows are used. The test part is never read in this file;
    only release_eval.py (week 13) opens it, once.
  * Cross-validation is time-ordered (TimeSeriesSplit with a 7-row gap), never random.
  * Every run is appended to logs/experiment_log.csv, good or bad. Never delete rows.
  * A saved model_vN.joblib / .json is never overwritten.

v0 = the baseline the app serves in week 11 (persistence: tomorrow = today). The course
models (kNN, decision tree, logistic regression) and promote.py come in weeks 12-14.
"""
import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

import config
import data_sources
import features
from ml.baselines import PersistenceRegressor

MODELS_DIR = config.ROOT / "models"
LOGS_DIR = config.ROOT / "logs"
N_SPLITS = 5
CV_GAP = 7          # rows skipped between a training fold and its validation fold
MIN_ROWS = 100
FEATURE_SET_WHY = {
    "trend": "Worksheet guess: sudden changes in PM2.5 are missed. Added trend features (today vs yesterday, last 3h vs today, today vs 7-day mean)",
    "trend_weather": "Worksheet guess: weather changes clear or trap the air. Added trend features plus day-to-day change of temperature, pressure and wind",
}
LOG_COLUMNS = ["#", "Date", "What changed", "Why we tried it", "CV score", "Kept?"]


# ------------------------------------------------------------------------- models
def make_pipeline(estimator):
    """The one helper every real model goes through: fill gaps, scale, then the model."""
    return Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler()),
                     ("model", estimator)])


def candidate_pipelines(extra=False):
    """extra=True adds the week 12 models (course models + gradient boosting)."""
    pipes = {
        # no imputer/scaler: these two must see the raw feature values
        "dummy_median": Pipeline([("model", DummyRegressor(strategy="median"))]),
        "persistence": Pipeline([("model", PersistenceRegressor())]),
        "linear_regression": make_pipeline(LinearRegression()),
    }
    if extra:
        pipes["knn"] = make_pipeline(KNeighborsRegressor(n_neighbors=15, weights="distance"))
        pipes["decision_tree"] = make_pipeline(
            DecisionTreeRegressor(max_depth=5, min_samples_leaf=20, random_state=0))
        pipes["hist_gradient_boosting"] = make_pipeline(
            HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200,
                                          min_samples_leaf=20, random_state=0))
    return pipes


def classifier_pipelines():
    """Models for the yes/no flag (they give a probability). Week 12."""
    return {
        "logistic_regression": make_pipeline(LogisticRegression(max_iter=1000)),
        "logistic_balanced": make_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced")),
    }


# ------------------------------------------------------------------------- evaluation
def _nan_to_none(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else x


def cv_evaluate(X, y_reg, y_clf, pipelines, threshold, n_splits=N_SPLITS, gap=CV_GAP):
    """Time-ordered CV. Returns (results per model, out-of-fold predictions)."""
    splitter = TimeSeriesSplit(n_splits=n_splits, gap=gap)
    oof = pd.DataFrame({"y_true": y_reg}, index=X.index)
    results = {}
    for name, pipe in pipelines.items():
        pred = pd.Series(np.nan, index=X.index)
        maes = []
        for tr, va in splitter.split(X):
            model = clone(pipe).fit(X.iloc[tr], y_reg.iloc[tr])
            p = model.predict(X.iloc[va])
            pred.iloc[va] = p
            maes.append(mean_absolute_error(y_reg.iloc[va], p))
        oof[f"pred_{name}"] = pred

        seen = pred.notna()
        flag = (pred[seen] >= threshold).astype(int)
        real = y_clf[seen]
        tp = int(((flag == 1) & (real == 1)).sum())
        results[name] = {
            "mae": float(np.mean(maes)), "mae_std": float(np.std(maes)),
            "recall": tp / int(real.sum()) if real.sum() else None,       # real unhealthy days caught
            "precision": tp / int(flag.sum()) if flag.sum() else None,    # alarms that were right
            "n_unhealthy": int(real.sum()), "n_flagged": int(flag.sum()),
        }
    return results, oof


CUTOFFS = (0.5, 0.4, 0.3, 0.2)      # probability cutoffs we look at for the flag


def cv_classifier(X, y_clf, pipelines, cutoffs=CUTOFFS, n_splits=N_SPLITS, gap=CV_GAP):
    """Time-ordered CV for the flag. Returns ({name: {cutoff: recall/precision/flagged}}, out-of-fold probabilities)."""
    splitter = TimeSeriesSplit(n_splits=n_splits, gap=gap)
    oof = pd.DataFrame(index=X.index)
    out = {}
    for name, pipe in pipelines.items():
        prob = pd.Series(np.nan, index=X.index)
        for tr, va in splitter.split(X):
            if y_clf.iloc[tr].nunique() < 2:
                continue                                   # a fold with no unhealthy day cannot train a classifier
            model = clone(pipe).fit(X.iloc[tr], y_clf.iloc[tr])
            prob.iloc[va] = model.predict_proba(X.iloc[va])[:, 1]
        oof[f"prob_{name}"] = prob
        seen = prob.notna()
        real = y_clf[seen]
        rows = {}
        for c in cutoffs:
            flag = (prob[seen] >= c).astype(int)
            tp = int(((flag == 1) & (real == 1)).sum())
            rows[c] = {"recall": tp / int(real.sum()) if real.sum() else None,
                       "precision": tp / int(flag.sum()) if flag.sum() else None,
                       "n_flagged": int(flag.sum())}
        out[name] = rows
    return out, oof


def write_error_worksheet(path, X, oof, model="persistence", n=20):
    """The n worst out-of-fold forecasts, ready for error worksheet 1 (fill in `cause`)."""
    err = (oof["y_true"] - oof[f"pred_{model}"]).abs().dropna().sort_values(ascending=False).head(n)
    ws = pd.concat([oof.loc[err.index, ["y_true", f"pred_{model}"]], err.rename("abs_error"),
                    X.loc[err.index, ["pm25_today", "pm25_lag1", "pm25_mean7", "temp_today", "wind_today"]]],
                   axis=1)
    ws.insert(0, "date", ws.index.strftime("%Y-%m-%d"))
    ws["cause"] = ""   # wrong label | missing feature | rare event | typo/outlier | duplicate/leak | other
    ws["notes"] = ""
    ws.to_csv(path, index=False)


# ------------------------------------------------------------------------- logging
def log_run(path, what, why, score, kept):
    new = not path.exists()
    n = 1
    if not new:
        with open(path, newline="", encoding="utf-8") as f:
            n = sum(1 for _ in csv.reader(f))      # header is row 1 -> next number
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(LOG_COLUMNS)
        w.writerow([n, datetime.now(ZoneInfo(config.TIMEZONE)).strftime("%Y-%m-%d %H:%M"),
                    what, why, score, kept])


def _git_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=config.ROOT,
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except Exception:
        return None


# ------------------------------------------------------------------------- the run
def run(daily, models_dir=MODELS_DIR, logs_dir=LOGS_DIR, version=0, model_name="persistence",
        threshold=None, why="", save=False, echo=print, feature_set="base", extra_models=False,
        classifier_name=None, cutoff=None):
    thr = config.UNHEALTHY_THRESHOLD if threshold is None else float(threshold)
    models_dir, logs_dir = Path(models_dir), Path(logs_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)
    if classifier_name is not None:
        if classifier_name not in classifier_pipelines():
            sys.exit(f"Unknown classifier '{classifier_name}'. Choose one of: {', '.join(classifier_pipelines())}")
        if cutoff is None or not 0 < float(cutoff) < 1:
            sys.exit("A classifier needs --cutoff between 0 and 1 (how sure it must be to raise the alarm).")
        extra_models = True
    elif cutoff is not None:
        sys.exit("--cutoff only makes sense together with --classifier.")
    if model_name in ("knn", "decision_tree", "hist_gradient_boosting"):
        extra_models = True

    if feature_set not in features.FEATURE_SETS:
        sys.exit(f"Unknown feature set '{feature_set}'. Choose one of: {', '.join(features.FEATURE_SETS)}")
    train = data_sources.load_train(daily)                 # TRAIN ROWS ONLY
    X_all, y_reg, y_clf = features.make_dataset(train, thr)
    X = X_all[features.FEATURE_SETS[feature_set]]
    if len(X) < MIN_ROWS:
        sys.exit(f"Only {len(X)} usable training days (need {MIN_ROWS}). Load more history first.")
    pipes = candidate_pipelines(extra=extra_models)
    if feature_set != "base":                  # features cannot change dummy
        pipes = {k: v for k, v in pipes.items() if k != "dummy_median"}
    if model_name not in pipes:
        sys.exit(f"Unknown model '{model_name}'. Choose one of: {', '.join(pipes)}")

    echo(f"Training rows: {len(X)} ({X.index.min().date()} .. {X.index.max().date()}); "
         f"the test part ({config.TEST_START_DATE} onwards) is not touched.")
    echo(f"Feature set '{feature_set}': {X.shape[1]} features.")
    echo(f"Unhealthy threshold {thr:g} ug/m3: {y_clf.mean():.0%} of training days are unhealthy.")

    results, oof = cv_evaluate(X, y_reg, y_clf, pipes, thr)

    # ---- table
    echo(f"\nCross-validation ({N_SPLITS} time-ordered folds). MAE in ug/m3: lower is better. "
         "Recall = share of real unhealthy days we caught.")
    echo(f"{'model':<20}{'MAE':>8}{'+/-':>7}{'recall':>9}{'precision':>11}")
    fmt = lambda v: "   n/a" if v is None else f"{v:>9.2f}"
    for name, r in results.items():
        echo(f"{name:<20}{r['mae']:>8.2f}{r['mae_std']:>7.2f}{fmt(r['recall'])}{fmt(r['precision']):>11}")

    # ---- experiment log (every run, good or bad)
    mae_best_ref = results["persistence"]["mae"]
    beats = lambda n: ("Yes" if results[n]["mae"] < results["linear_regression"]["mae"]
                       else "No - linear regression is better")
    notes = {"dummy_median": ("Reference point (always guess the median)", "Yes (reference)"),
             "persistence": ("The smart baseline to beat: tomorrow = today", "Yes (reference)"),
             "linear_regression": ("First course model, all features",
                                   "Yes" if results["linear_regression"]["mae"] < mae_best_ref
                                   else "No - persistence is better"),
             "knn": ("Course model: the 15 most similar past days (air + weather) vote on tomorrow", beats("knn")
                     if "knn" in results else ""),
             "decision_tree": ("Course model: can learn rules such as 'cold + calm + high PM2.5 today -> high tomorrow'",
                               beats("decision_tree") if "decision_tree" in results else ""),
             "hist_gradient_boosting": ("Gradient boosting (instructor allowed): many small trees, handles "
                                        "non-linear effects and interactions",
                                        beats("hist_gradient_boosting") if "hist_gradient_boosting" in results else "")}
    for name, r in results.items():
        rec = "n/a" if r["recall"] is None else f"{r['recall']:.2f}"
        pre = "n/a" if r["precision"] is None else f"{r['precision']:.2f}"
        reason, kept = notes[name]
        tag_set = "" if feature_set == "base" else f" [{feature_set}]"
        if feature_set != "base":
            if name in ("persistence",):
                reason, kept = "Same reference, for comparison", "Yes (reference)"
            else:
                reason = FEATURE_SET_WHY[feature_set]
                kept = "Decide: compare with base"
        log_run(logs_dir / "experiment_log.csv", f"{name}{tag_set} ({N_SPLITS}-fold time CV, threshold {thr:g})",
                why or reason, f"MAE {r['mae']:.2f} +/- {r['mae_std']:.2f}; recall {rec}; precision {pre}", kept)

    clf_results = None
    if extra_models:                                    # the yes/no flag (week 12)
        clf_results, clf_oof = cv_classifier(X, y_clf, classifier_pipelines())
        echo("\nFlag as a classifier. Cutoff = how sure the model must be before it raises the alarm "
             "(lower cutoff = more alarms).")
        echo(f"{'model':<22}{'cutoff':>7}{'recall':>9}{'precision':>11}{'alarms':>8}")
        for name, rows in clf_results.items():
            for c, r in rows.items():
                echo(f"{name:<22}{c:>7.2f}{fmt(r['recall'])}{fmt(r['precision']):>11}{r['n_flagged']:>8}")
            text = "; ".join(f"cutoff {c:g}: recall {'n/a' if r['recall'] is None else format(r['recall'], '.2f')}, "
                             f"precision {'n/a' if r['precision'] is None else format(r['precision'], '.2f')}"
                             for c, r in rows.items())
            log_run(logs_dir / "experiment_log.csv", f"{name} classifier{'' if feature_set == 'base' else f' [{feature_set}]'} "
                    f"({N_SPLITS}-fold time CV, threshold {thr:g})",
                    why or "The flag as its own task: a probability lets us trade missed days against false alarms",
                    text, "Decide: pick a cutoff in week 13")
        clf_oof.to_csv(logs_dir / f"oof_clf_{feature_set}.csv", index_label="date")
    oof.to_csv(logs_dir / f"oof_{feature_set}.csv", index_label="date")
    echo(f"\nLogged to {logs_dir / 'experiment_log.csv'}.")
    if feature_set == "base":
        write_error_worksheet(logs_dir / "error_worksheet_1_candidates.csv", X, oof)
        echo("Wrote the 20 worst persistence forecasts to error_worksheet_1_candidates.csv. "
             "Next: python error_analysis.py")
    if results["linear_regression"]["mae"] >= mae_best_ref:
        echo("NOTE: persistence is at least as good as linear regression. That is allowed - report it honestly.")

    summary = {"results": results, "n_rows": len(X), "threshold": thr, "feature_set": feature_set,
               "classifiers": clf_results}
    if not save:
        echo("\nNothing saved. Run with --save to write the model files.")
        return summary

    # ---- save the model (never overwrite a released version)
    models_dir.mkdir(parents=True, exist_ok=True)
    tag = f"model_v{version}"
    jpath, mpath = models_dir / f"{tag}.joblib", models_dir / f"{tag}.json"
    if jpath.exists() or mpath.exists():
        sys.exit(f"{jpath.name} already exists. A saved version never changes; use --version {version + 1}.")
    final = clone(pipes[model_name]).fit(X, y_reg)
    final_clf = clone(classifier_pipelines()[classifier_name]).fit(X, y_clf) if classifier_name else None
    bundle = {"regressor": final, "classifier": final_clf, "features": list(X.columns),
              "threshold": thr, "version": f"v{version}", "cutoff_hour": config.CUTOFF_HOUR}
    meta = {
        "version": f"v{version}",
        "created_at": datetime.now(ZoneInfo(config.TIMEZONE)).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "model": model_name,
        "feature_set": feature_set,
        "train_date_range": [str(X.index.min().date()), str(X.index.max().date())],
        "n_rows": int(len(X)),
        "features": list(X.columns),
        "cv_scores": {k: {m: _nan_to_none(v) for m, v in r.items()} for k, r in results.items()},
        "test_scores": None,                          # filled by release_eval.py, once, in week 13
        "unhealthy_threshold": thr,
        "classifier": classifier_name,
        "decision_probability_threshold": float(cutoff) if classifier_name else None,
        "classifier_cv": (clf_results or {}).get(classifier_name) if classifier_name else None,
        "feature_ranges": features.feature_ranges(X),
        "cutoff_hour": config.CUTOFF_HOUR,
        "min_hours_window": config.MIN_HOURS_WINDOW,
    }
    joblib.dump(bundle, jpath)
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    what = f"Saved {tag} ({model_name}" + (f" + {classifier_name}, cutoff {float(cutoff):g})" if classifier_name else ")")
    log_run(logs_dir / "experiment_log.csv", what,
            why or ("Release candidate" if classifier_name else "Baseline served by the app in week 11"),
            f"CV MAE {results[model_name]['mae']:.2f}", "Yes")
    echo(f"\nSaved {jpath} and {mpath}")
    summary["saved"] = [str(jpath), str(mpath)]
    return summary


def load_daily(source="db"):
    if source == "csv":
        return pd.read_csv(config.ROOT / "data" / "daily_all.csv", parse_dates=["date"])
    import db
    daily = db.get_daily()
    if daily.empty:
        sys.exit("The database has no daily rows yet. Fill it first:  python data_sources.py --to-db")
    return daily


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["db", "csv"], default="db", help="where the daily table comes from")
    ap.add_argument("--version", type=int, default=0)
    ap.add_argument("--model", default="persistence", help="which model to save as this version")
    ap.add_argument("--threshold", type=float, default=None, help="default: config.UNHEALTHY_THRESHOLD")
    ap.add_argument("--why", default="", help="why you are running this (goes into the experiment log)")
    ap.add_argument("--save", action="store_true", help="write models/model_vN.joblib and .json")
    ap.add_argument("--feature-set", default="base", choices=list(features.FEATURE_SETS),
                    help="which inputs to use (week 11: base, trend, trend_weather)")
    ap.add_argument("--classifier", default=None,
                    help="also save a flag classifier in the model file (needs --cutoff), e.g. logistic_balanced")
    ap.add_argument("--cutoff", type=float, default=None,
                    help="probability at which the flag classifier raises the alarm, e.g. 0.4")
    ap.add_argument("--week12", action="store_true",
                    help="also run kNN, decision tree, gradient boosting and the flag classifiers")
    ap.add_argument("--all-sets", action="store_true", help="run every feature set one after another (no saving)")
    a = ap.parse_args()
    daily = load_daily(a.source)
    if a.all_sets:
        if a.save:
            sys.exit("--all-sets cannot be combined with --save. Save one chosen set with --feature-set.")
        for fs in features.FEATURE_SETS:
            print(f"\n===== feature set: {fs} =====")
            run(daily, version=a.version, model_name=a.model, threshold=a.threshold, why=a.why,
                feature_set=fs, extra_models=a.week12)
        return
    run(daily, version=a.version, model_name=a.model, threshold=a.threshold, why=a.why,
        save=a.save, feature_set=a.feature_set, extra_models=a.week12,
        classifier_name=a.classifier, cutoff=a.cutoff)


if __name__ == "__main__":
    main()
