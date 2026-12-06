"""check_same_answer.py  [A]  The "same answer" test: does the model give the same forecast now
as the bot logged then?

    python check_same_answer.py                 # all logged forecasts that have status ok
    python check_same_answer.py --version v0    # only one model version
    python check_same_answer.py --tolerance 0.1

For every logged forecast we rebuild the inputs from the daily table (using only rows up to the
forecast day), load the same model version, predict again and compare with what the bot logged.
If they differ, training and serving disagree (training-serving skew) or the data was revised
after the forecast. Both are worth knowing. Exit code 0 = all the same, 1 = some differ.
"""
import argparse
import json
import sys

import pandas as pd

import config
import predict

_bundles = {}


def _bundle(version, models_dir=None):
    if version not in _bundles:
        _bundles[version] = predict.load_model(version, models_dir=models_dir)
    return _bundles[version]


def check(daily, logged, tolerance=0.05, models_dir=None):
    """Compare logged forecasts with a fresh run. Returns a DataFrame, one row per forecast."""
    _bundles.clear()
    rows = []
    ok = logged[logged["status"] == "ok"]
    for _, r in ok.iterrows():
        D = pd.Timestamp(r["target_date"]) - pd.Timedelta(days=1)
        known = daily[pd.to_datetime(daily["date"]) <= D]            # nothing after day D
        try:
            rec = predict.predict_tomorrow(known, _bundle(r["model_version"], models_dir), day=D)
        except FileNotFoundError:
            rows.append({"target_date": r["target_date"], "model_version": r["model_version"],
                         "logged": r["prediction"], "now": None, "diff": None, "input_diff": None,
                         "result": "model file missing"})
            continue
        if rec["status"] != "ok":
            rows.append({"target_date": r["target_date"], "model_version": r["model_version"],
                         "logged": r["prediction"], "now": None, "diff": None, "input_diff": None,
                         "result": f"now no_forecast: {rec['reason']}"})
            continue
        diff = abs(rec["pred_pm25"] - float(r["prediction"]))
        old = json.loads(r["input"]) if isinstance(r["input"], str) else {}
        new = rec["input_json"]
        changed = [k for k in new if k != "day" and old.get(k) is not None and new[k] is not None
                   and abs(old[k] - new[k]) > 1e-3]
        rows.append({"target_date": r["target_date"], "model_version": r["model_version"],
                     "logged": float(r["prediction"]), "now": rec["pred_pm25"], "diff": round(diff, 4),
                     "input_diff": ",".join(changed) or None,
                     "result": "same" if diff <= tolerance else "DIFFERENT"})
    return pd.DataFrame(rows, columns=["target_date", "model_version", "logged", "now", "diff",
                                       "input_diff", "result"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", default=None)
    ap.add_argument("--tolerance", type=float, default=0.05, help="allowed difference in ug/m3")
    a = ap.parse_args()
    import db
    logged = db.get_predictions(model_version=a.version)
    if logged.empty:
        sys.exit("No logged forecasts yet. The bot (or jobs.py) must run at least once first.")
    out = check(db.get_daily(), logged, a.tolerance)
    n_same = int((out["result"] == "same").sum())
    print(out.to_string(index=False))
    print(f"\n{n_same} of {len(out)} logged forecasts give the same answer now (tolerance {a.tolerance} ug/m3).")
    bad = out[out["result"] != "same"]
    if len(bad):
        print("Different ones: look at `input_diff`. If it lists columns, the data was revised after the "
              "forecast (Open-Meteo updates its model values). If it is empty, features.py or the model changed.")
    sys.exit(0 if bad.empty else 1)


if __name__ == "__main__":
    main()
