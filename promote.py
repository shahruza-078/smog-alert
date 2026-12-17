"""promote.py  [A]  Week 14: switch the live model version safely, and go back with one command.

    python promote.py --candidate v2                 # compare v2 with the current model, decide, log
    python promote.py --candidate v2 --current v1    # name the current model yourself
    python promote.py --rollback                     # undo the last promotion (logs it, prints the command)
    python promote.py --candidate v2 --dry-run       # decide, but write nothing

What the comparison uses: ONLY non-test data. Every model file stores the cross-validation scores that
train.py measured on the training days (time-ordered folds, 7-day gap). The test period is never opened here.

A candidate is REFUSED (with the reasons printed and logged) when:
  * its model file is missing or cannot predict
  * it is not newer than the current model, or uses another unhealthy threshold
  * it needs inputs the service does not build (features.py)
  * its MAE is not at least MIN_MAE_GAIN better than the current model's
  * its flag recall falls by more than MAX_RECALL_DROP, or its precision by more than MAX_PRECISION_DROP

This script does not touch the server. A promotion ends with the Fly command B (or you) runs:
    fly secrets set MODEL_VERSION=<version> -a <app>
Every decision is written to logs/promotions.csv. Saved model files are never changed.
"""
import argparse
import csv
import re
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import config
import features
import predict

MIN_MAE_GAIN = 0.15          # same rule as ensemble_compare.py: smaller gains are noise (fold spread is ~0.8)
MAX_RECALL_DROP = 0.03       # missing unhealthy days is the costly error
MAX_PRECISION_DROP = 0.10
LOG_COLUMNS = ["time", "action", "from_version", "to_version", "mae_from", "mae_to", "recall_from",
               "recall_to", "reasons"]


# ----------------------------------------------------------------------------- helpers
def _number(version):
    return int(str(version).lstrip("vV"))


def _versions(models_dir):
    found = []
    for p in Path(models_dir).glob("model_v*.joblib"):
        m = re.fullmatch(r"model_v(\d+)\.joblib", p.name)
        if m:
            found.append(int(m.group(1)))
    return sorted(found)


def fly_app_name(root=None):
    try:
        text = (Path(root or config.ROOT) / "fly.toml").read_text(encoding="utf-8")
        m = re.search(r'^app\s*=\s*["\']([^"\']+)["\']', text, re.M)
        return m.group(1) if m else "<your-fly-app>"
    except OSError:
        return "<your-fly-app>"


def fly_command(version, root=None):
    return f"fly secrets set MODEL_VERSION=v{_number(version)} -a {fly_app_name(root)}"


def scores(meta):
    """(MAE, flag recall, flag precision) measured on the training days; None when not stored."""
    cv = (meta.get("cv_scores") or {}).get(meta.get("model") or "", {})
    cutoff = meta.get("decision_probability_threshold")
    flag = {}
    if meta.get("classifier") and cutoff is not None:
        flag = (meta.get("classifier_cv") or {}).get(str(float(cutoff)), {})
    else:                                    # no classifier: the flag comes from the number
        flag = cv
    return cv.get("mae"), flag.get("recall"), flag.get("precision")


def smoke_test(bundle):
    """Can the model predict from a typical input (the middle of every training range)?"""
    ranges = (bundle.get("meta") or {}).get("feature_ranges") or {}
    row = {}
    for c in bundle["features"]:
        lo, hi = ranges.get(c, [None, None])
        row[c] = 0.0 if lo is None else (lo + hi) / 2
    X = pd.DataFrame([row], columns=bundle["features"])
    try:
        y = float(bundle["regressor"].predict(X)[0])
    except Exception as e:                               # any failure is a reason to refuse
        return f"the model cannot predict from a typical input ({type(e).__name__})"
    return None if np.isfinite(y) else "the model predicts a number that is not finite"


# ----------------------------------------------------------------------------- the decision
def decide(current, candidate, cand_bundle=None):
    """current, candidate: meta dicts (model_vN.json). Returns (ok, reasons, notes)."""
    reasons, notes = [], []
    if _number(candidate.get("version", "v0")) <= _number(current.get("version", "v0")):
        reasons.append(f"{candidate.get('version')} is not newer than {current.get('version')}; "
                       "a version number is never reused")
    if candidate.get("unhealthy_threshold") != current.get("unhealthy_threshold"):
        reasons.append(f"different unhealthy threshold ({candidate.get('unhealthy_threshold')} against "
                       f"{current.get('unhealthy_threshold')}): the two cannot be compared")
    unknown = sorted(set(candidate.get("features") or []) - set(features.ALL_FEATURE_COLUMNS))
    if unknown:
        reasons.append(f"it needs inputs the service does not build: {', '.join(unknown)}")
    if not candidate.get("cv_scores"):
        reasons.append("no cross-validation scores stored in its model file")
    if cand_bundle is not None:
        problem = smoke_test(cand_bundle)
        if problem:
            reasons.append(problem)

    mae_c, rec_c, pre_c = scores(current)
    mae_n, rec_n, pre_n = scores(candidate)
    if mae_c is None or mae_n is None:
        reasons.append("MAE is missing for one of the models")
    elif mae_c - mae_n < MIN_MAE_GAIN:
        reasons.append(f"MAE {mae_n:.2f} is not at least {MIN_MAE_GAIN:g} better than the current {mae_c:.2f} "
                       "(smaller gains are inside the noise)")
    if rec_c is not None and rec_n is not None and rec_c - rec_n > MAX_RECALL_DROP:
        reasons.append(f"flag recall falls from {rec_c:.2f} to {rec_n:.2f}: more unhealthy days would be missed")
    if pre_c is not None and pre_n is not None and pre_c - pre_n > MAX_PRECISION_DROP:
        reasons.append(f"flag precision falls from {pre_c:.2f} to {pre_n:.2f}: too many false alarms")
    if current.get("train_date_range") != candidate.get("train_date_range"):
        notes.append(f"the models were trained on different days ({current.get('train_date_range')} against "
                     f"{candidate.get('train_date_range')}), so the scores are not from identical folds")
    return (not reasons), reasons, notes


# ----------------------------------------------------------------------------- log
def log_decision(path, action, frm, to, scores_from=(None, None, None), scores_to=(None, None, None), reasons=""):
    path = Path(path)
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    f2 = lambda v: "" if v is None else f"{v:.3f}"
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(LOG_COLUMNS)
        w.writerow([datetime.now(ZoneInfo(config.TIMEZONE)).strftime("%Y-%m-%d %H:%M"), action,
                    f"v{_number(frm)}" if frm is not None else "", f"v{_number(to)}" if to is not None else "",
                    f2(scores_from[0]), f2(scores_to[0]), f2(scores_from[1]), f2(scores_to[1]),
                    "; ".join(reasons) if isinstance(reasons, (list, tuple)) else reasons])


def read_log(path):
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=LOG_COLUMNS)
    return pd.read_csv(path, dtype=str).fillna("")


# ----------------------------------------------------------------------------- actions
def promote(candidate, current=None, models_dir=None, logs_dir=None, dry_run=False, echo=print):
    """Returns True when the candidate is approved. Nothing is changed on the server either way."""
    models_dir = Path(models_dir or predict.MODELS_DIR)
    logs_dir = Path(logs_dir or (config.ROOT / "logs"))
    versions = _versions(models_dir)
    n_new = _number(candidate)
    if n_new not in versions:
        echo(f"REFUSED: model_v{n_new}.joblib is not in {models_dir}.")
        if not dry_run:
            log_decision(logs_dir / "promotions.csv", "refuse", current, candidate, reasons="model file missing")
        return False
    if current is None:
        older = [v for v in versions if v < n_new]
        if not older:
            echo("REFUSED: there is no older model to compare with. Name one with --current.")
            return False
        current = f"v{older[-1]}"
    cur_bundle = predict.load_model(current, models_dir=models_dir)
    new_bundle = predict.load_model(candidate, models_dir=models_dir)
    ok, reasons, notes = decide(cur_bundle["meta"], new_bundle["meta"], new_bundle)
    sc, sn = scores(cur_bundle["meta"]), scores(new_bundle["meta"])
    fmt = lambda v: "n/a" if v is None else f"{v:.2f}"
    echo(f"Current {current}: MAE {fmt(sc[0])}, flag recall {fmt(sc[1])}, precision {fmt(sc[2])}")
    echo(f"Candidate v{n_new}: MAE {fmt(sn[0])}, flag recall {fmt(sn[1])}, precision {fmt(sn[2])}")
    echo("(cross-validation on training days only; the test period is not used)")
    for n in notes:
        echo(f"NOTE: {n}.")
    if ok:
        echo(f"\nAPPROVED: v{n_new} replaces {current}.")
        echo("Next: commit the model files, merge, `fly deploy`, then run on the server side:")
        echo(f"    {fly_command(n_new)}")
        echo("Roll back with:  python promote.py --rollback")
    else:
        echo("\nREFUSED. Reasons:")
        for r in reasons:
            echo(f"  - {r}")
        echo(f"{current} stays.")
    if not dry_run:
        log_decision(logs_dir / "promotions.csv", "promote" if ok else "refuse", current, candidate, sc, sn,
                     reasons if not ok else notes)
    return ok


def rollback(logs_dir=None, dry_run=False, echo=print):
    """Undo the last promotion that has not been rolled back yet. Returns the version to go back to, or None."""
    logs_dir = Path(logs_dir or (config.ROOT / "logs"))
    log = read_log(logs_dir / "promotions.csv")
    open_promotions = []
    for _, row in log.iterrows():
        if row["action"] == "promote":
            open_promotions.append(row)
        elif row["action"] == "rollback" and open_promotions:
            open_promotions.pop()
    if not open_promotions:
        echo("Nothing to roll back: no promotion in logs/promotions.csv that is still active.")
        echo("If something is wrong right now, the manual rollback is in docs/deployment.md.")
        return None
    last = open_promotions[-1]
    back, bad = last["from_version"], last["to_version"]
    echo(f"Rolling back {bad} -> {back}.")
    echo("Run this command (it restarts the machine; the page shows the old model after the next post):")
    echo(f"    {fly_command(back)}")
    if not dry_run:
        log_decision(logs_dir / "promotions.csv", "rollback", bad, back, reasons="manual rollback")
    return back


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidate", help="the new version, e.g. v2")
    ap.add_argument("--current", help="the version now live (default: the newest one below the candidate)")
    ap.add_argument("--rollback", action="store_true", help="go back to the version before the last promotion")
    ap.add_argument("--dry-run", action="store_true", help="decide but write nothing")
    a = ap.parse_args()
    if a.rollback:
        sys.exit(0 if rollback(dry_run=a.dry_run) else 1)
    if not a.candidate:
        ap.error("give --candidate vN, or use --rollback")
    sys.exit(0 if promote(a.candidate, a.current, dry_run=a.dry_run) else 1)


if __name__ == "__main__":
    main()
