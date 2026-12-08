"""release_eval.py  [A]  Week 13: open the TEST period, ONCE, and score the release model.

    python release_eval.py --version 1

Rules enforced here
  * The test period (split_config.json) is opened exactly once for the whole project.
    logs/test_opened.json is the lock. A second run is refused, for any version.
    (If a run crashed before it printed results, the lock says so and a rerun is allowed.)
  * The model must already be saved (train.py --save). Nothing is trained or tuned here.
  * The scores are written into models/model_vN.json under "test_scores", plus logs/release_eval_vN.json.
  * Test rows = days D from test_start to test_end - 1 whose evening data was reliable and whose
    label (the full day D+1) lies inside the test period. The 7 days before test_start (the gap)
    are only used as history for the lag features, exactly as the bot would have had them.
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import config
import data_sources
import features
import predict
import train

MODELS_DIR = train.MODELS_DIR
LOGS_DIR = train.LOGS_DIR
BOOTSTRAP = 2000


def _now():
    return datetime.now(ZoneInfo(config.TIMEZONE)).isoformat(timespec="seconds")


def _flag_scores(real, flag):
    tp = int(((flag == 1) & (real == 1)).sum())
    n_bad, n_flag = int(real.sum()), int(flag.sum())
    return {"recall": tp / n_bad if n_bad else None, "precision": tp / n_flag if n_flag else None,
            "caught": tp, "missed": n_bad - tp, "false_alarms": n_flag - tp, "n_flagged": n_flag}


def _block_bootstrap(err_a, err_b, block=7, n=BOOTSTRAP, seed=0):
    """Resample whole 7-day blocks (days next to each other are not independent).
    Returns the 95% range of mean(err_a) and of mean(err_a) - mean(err_b), and the share of
    resamples in which a is better (smaller) than b."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(err_a, float), np.asarray(err_b, float)
    m = len(a)
    starts = np.arange(0, m, block)
    blocks = [np.arange(s, min(s + block, m)) for s in starts]
    mean_a, diff = [], []
    for _ in range(n):
        idx = np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))])
        mean_a.append(a[idx].mean())
        diff.append(a[idx].mean() - b[idx].mean())
    lo, hi = np.percentile(mean_a, [2.5, 97.5])
    dlo, dhi = np.percentile(diff, [2.5, 97.5])
    return {"mae_ci": [float(lo), float(hi)], "diff_ci": [float(dlo), float(dhi)],
            "share_better": float(np.mean(np.array(diff) < 0))}


def test_rows(daily, threshold):
    """(X, y_reg, y_clf) for the test period. THE ONLY PLACE THAT READS THE TEST DAYS."""
    d = features._continuous(daily)
    X = features.build_features(daily)
    y_reg, y_clf = features.make_targets(daily, threshold)
    start, end = pd.Timestamp(config.TEST_START_DATE), pd.Timestamp(config.TEST_END_DATE)
    keep = (X.index >= start) & (X.index <= end - pd.Timedelta(days=1))
    usable = keep & (d["is_reliable"].fillna(0) == 1).to_numpy() & y_reg.notna().to_numpy()
    return X[usable], y_reg[usable], y_clf[usable].astype(int)


def run(daily, version=1, models_dir=MODELS_DIR, logs_dir=LOGS_DIR, echo=print):
    models_dir, logs_dir = Path(models_dir), Path(logs_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)
    lock = logs_dir / "test_opened.json"
    if lock.exists():
        info = json.loads(lock.read_text(encoding="utf-8"))
        if info.get("status") == "finished":
            sys.exit(f"The test set was already opened on {info['opened_at']} for {info['version']}. "
                     "It is opened only once. Report that result; do not run this again.")
        echo(f"Note: the earlier run ({info['opened_at']}) stopped before it produced results; running again.")

    bundle = predict.load_model(version, models_dir=models_dir)
    meta = bundle["meta"]
    if meta.get("test_scores") is not None:
        sys.exit(f"{bundle['version']} already has test scores in its json file. Nothing to do.")
    thr = float(bundle["threshold"])
    lock.write_text(json.dumps({"version": bundle["version"], "opened_at": _now(), "status": "started"}),
                    encoding="utf-8")                                   # the test period is opened now

    X, y, y_clf = test_rows(daily, thr)
    if len(X) < 20:
        sys.exit(f"Only {len(X)} usable test days. Is the database filled up to {config.TEST_END_DATE}?")
    cols = bundle["features"]
    pred = pd.Series(np.maximum(bundle["regressor"].predict(X[cols]), 0), index=X.index)
    persistence = X["pm25_today"].fillna(float(y.median()))
    tr_X, tr_y, _ = features.make_dataset(data_sources.load_train(daily), thr)
    dummy = float(tr_y.median())

    err_model = (pred - y).abs()
    err_pers = (persistence - y).abs()
    err_dummy = (dummy - y).abs()
    boot = _block_bootstrap(err_model.to_numpy(), err_pers.to_numpy())
    scores = {
        "evaluated_at": _now(), "version": bundle["version"], "n_days": int(len(X)),
        "test_range": [str(X.index.min().date()), str(X.index.max().date())],
        "threshold": thr, "n_unhealthy": int(y_clf.sum()),
        "mae": float(err_model.mean()), "mae_persistence": float(err_pers.mean()),
        "mae_dummy": float(err_dummy.mean()),
        "mae_ci95": boot["mae_ci"], "mae_minus_persistence_ci95": boot["diff_ci"],
        "share_resamples_better_than_persistence": boot["share_better"],
        "flag_from_number": _flag_scores(y_clf, (pred >= thr).astype(int)),
        "flag_persistence": _flag_scores(y_clf, (persistence >= thr).astype(int)),
        "mae_by_month": {str(m): float(v) for m, v in err_model.groupby(X.index.month).mean().items()},
    }
    clf = bundle.get("classifier")
    if clf is not None:
        cut = float(meta.get("decision_probability_threshold") or 0.5)
        prob = pd.Series(clf.predict_proba(X[cols])[:, 1], index=X.index)
        scores["flag_final"] = {"source": "classifier", "cutoff": cut,
                                **_flag_scores(y_clf, (prob >= cut).astype(int))}
    else:
        scores["flag_final"] = {"source": "number >= threshold", **scores["flag_from_number"]}

    meta["test_scores"] = scores
    meta_path = models_dir / f"model_{bundle['version']}.json"
    meta_path.write_text(json.dumps({k: v for k, v in meta.items()}, indent=2), encoding="utf-8")
    (logs_dir / f"release_eval_{bundle['version']}.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    lock.write_text(json.dumps({"version": bundle["version"], "opened_at": scores["evaluated_at"],
                                "status": "finished"}), encoding="utf-8")

    f = scores["flag_final"]
    fmt = lambda v: "n/a" if v is None else f"{v:.2f}"
    echo(f"\nTEST RESULT for {bundle['version']}: {scores['n_days']} days "
         f"({scores['test_range'][0]} .. {scores['test_range'][1]}), {scores['n_unhealthy']} unhealthy (>= {thr:g})")
    echo(f"{'':<28}{'MAE':>7}")
    echo(f"{'model ' + bundle['version']:<28}{scores['mae']:>7.2f}   (95% range {boot['mae_ci'][0]:.2f} to {boot['mae_ci'][1]:.2f})")
    echo(f"{'persistence (v0 rule)':<28}{scores['mae_persistence']:>7.2f}")
    echo(f"{'dummy (training median)':<28}{scores['mae_dummy']:>7.2f}")
    echo(f"Model minus persistence: 95% range {boot['diff_ci'][0]:+.2f} to {boot['diff_ci'][1]:+.2f} "
         f"(below 0 = model better); better in {boot['share_better']:.0%} of resamples")
    fp = scores["flag_persistence"]
    echo(f"\nFlag ({f['source']}): recall {fmt(f['recall'])}, precision {fmt(f['precision'])}; "
         f"caught {f['caught']} of {scores['n_unhealthy']}, missed {f['missed']}, false alarms {f['false_alarms']}")
    echo(f"Flag of persistence: recall {fmt(fp['recall'])}, precision {fmt(fp['precision'])}; "
         f"caught {fp['caught']}, missed {fp['missed']}, false alarms {fp['false_alarms']}")
    if scores["n_unhealthy"] < 15:
        echo(f"WARNING: only {scores['n_unhealthy']} unhealthy days in the test period. Recall and precision are "
             "very uncertain: say so in the report.")
    train.log_run(logs_dir / "experiment_log.csv", f"TEST SET, once: {bundle['version']}",
                  "Release evaluation (opened one time)",
                  f"test MAE {scores['mae']:.2f} (persistence {scores['mae_persistence']:.2f}); flag recall "
                  f"{fmt(f['recall'])}, precision {fmt(f['precision'])}", "Final")
    echo(f"\nSaved to {meta_path.name} (test_scores) and logs/release_eval_{bundle['version']}.json. "
         "Lock: logs/test_opened.json. Do not run this again.")
    return scores


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", default="1")
    ap.add_argument("--source", choices=["db", "csv"], default="db")
    a = ap.parse_args()
    run(train.load_daily(a.source), a.version)


if __name__ == "__main__":
    main()
