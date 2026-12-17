"""december_check.py  [A]  Is December 2026 unusually bad? Compare with every past December.

    python december_check.py
    python december_check.py --live-mae 11.0 --live-persistence 11.8     # add this December's live numbers

Uses TRAIN DATA ONLY (the test period is never opened) and the same time-ordered cross-validation
as train.py. For persistence ("tomorrow = today") and linear regression (our v1 model) it prints the
out-of-fold MAE of each past December, next to the rest of the year. Writes logs/december_by_year.csv.
"""
import argparse
from pathlib import Path

import pandas as pd

import config
import data_sources
import features
import train

MODELS = ("persistence", "linear_regression")


def december_table(daily, threshold=None):
    thr = config.UNHEALTHY_THRESHOLD if threshold is None else float(threshold)
    tr = data_sources.load_train(daily)                                   # TRAIN ROWS ONLY
    X_all, y_reg, y_clf = features.make_dataset(tr, thr)
    X = X_all[features.FEATURE_SETS["base"]]
    pipes = {k: v for k, v in train.candidate_pipelines().items() if k in MODELS}
    _, oof = train.cv_evaluate(X, y_reg, y_clf, pipes, thr)
    oof = oof.dropna(subset=[f"pred_{m}" for m in MODELS])
    rows = []
    for year in sorted(set(oof.index.year)):
        part = oof[(oof.index.year == year) & (oof.index.month == 12)]
        if len(part):
            rows.append({"period": f"December {year}", "days": len(part),
                         **{m: float((part["y_true"] - part[f"pred_{m}"]).abs().mean()) for m in MODELS}})
    rest = oof[oof.index.month != 12]
    rows.append({"period": "all other months", "days": len(rest),
                 **{m: float((rest["y_true"] - rest[f"pred_{m}"]).abs().mean()) for m in MODELS}})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["db", "csv"], default="db")
    ap.add_argument("--live-mae", type=float, default=None, help="live MAE of the service this December")
    ap.add_argument("--live-persistence", type=float, default=None, help="live MAE of 'tomorrow = today' this December")
    a = ap.parse_args()
    table = december_table(train.load_daily(a.source))
    if a.live_mae is not None or a.live_persistence is not None:
        table = pd.concat([table, pd.DataFrame([{"period": "December 2026 (live)", "days": None,
                           "persistence": a.live_persistence, "linear_regression": a.live_mae}])], ignore_index=True)
    print(table.round(2).to_string(index=False))
    Path(train.LOGS_DIR).mkdir(exist_ok=True)
    table.round(3).to_csv(Path(train.LOGS_DIR) / "december_by_year.csv", index=False)
    past = table[table["period"].str.startswith("December 20") & ~table["period"].str.contains("live")]
    if len(past):
        worst = past["persistence"].max()
        print(f"\nWorst past December for persistence: {worst:.2f}. "
              "Compare it with this December's live number above.")
    train.log_run(Path(train.LOGS_DIR) / "experiment_log.csv", "December-by-year check",
                  "Is December 2026 unusually bad? (professor asked about past winters)",
                  "; ".join(f"{r.period}: persistence {r.persistence:.2f}, linear {r.linear_regression:.2f}"
                            for r in table.itertuples() if pd.notna(r.persistence) and pd.notna(r.linear_regression)),
                  "Info")


if __name__ == "__main__":
    main()
