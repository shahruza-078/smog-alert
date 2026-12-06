"""error_analysis.py  [A]  Week 11: where does the model go wrong, and why?

    python train.py                          # first: writes logs/oof_base.csv
    python error_analysis.py                 # analyse persistence (the model the app serves)
    python error_analysis.py --model linear_regression
    python error_analysis.py --kmeans 4      # also: split the days into 4 weather/air "regimes"

What it does (train data only, never the test part)
  1. Error structure: MAE by month, by how bad the real day was, and how many unhealthy days were missed.
  2. Error worksheet 1: the 20 worst forecasts, each with a SUGGESTED cause from simple rules.
     The suggestion is a hint. YOU decide: fill the `cause` column in logs/error_worksheet_1.csv
     (wrong label | missing feature | rare event | typo/outlier | duplicate/leak | other).
     An existing worksheet is never overwritten (a new one is written next to it).
  3. Data checks: duplicate dates, days with few measured hours, impossible values.
  4. Optional k-means regimes: which kind of day is hardest?
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import config
import data_sources
import features

LOGS_DIR = config.ROOT / "logs"
CAUSES = ["wrong label", "missing feature", "rare event", "typo/outlier", "duplicate/leak", "other"]
SHOW = ["pm25_today", "pm25_lag1", "pm25_mean7", "temp_today", "wind_today", "pressure_today"]


def suggest_cause(row, ref):
    """A first guess, from simple rules. Returns (cause, short reason)."""
    if row["next_day_hours"] < 20:
        return "wrong label", f"the target day had only {int(row['next_day_hours'])} of 24 measured hours"
    if row[["pm25_today", "pm25_lag1", "pm25_mean7", "wind_today", "pressure_today"]].isna().any():
        return "missing feature", "an input was empty and was filled with the median"
    if row["y_true"] > ref["p99_true"]:
        return "typo/outlier", f"real value {row['y_true']:.0f} is above the 99th percentile ({ref['p99_true']:.0f}): check it is real"
    if abs(row["wind_change"]) > 2 * ref["sd_wind_change"] or abs(row["pressure_change"]) > 2 * ref["sd_pressure_change"]:
        return "missing feature", "wind or pressure changed a lot since yesterday (a weather change)"
    if row["y_true"] >= 3 * max(row["pm25_mean7"], 1) or row["y_true"] > ref["p95_true"]:
        return "rare event", "a very high day compared with the last week"
    if row["pm25_today"] >= 3 * max(row["y_true"], 1):
        return "rare event", "air was bad today but cleaned up completely tomorrow"
    return "other", "no simple rule fits: look at the day yourself"


def error_structure(oof, model, thr, echo=print):
    d = oof[["y_true", f"pred_{model}"]].dropna().copy()
    d.columns = ["y", "p"]
    d["err"] = d["p"] - d["y"]
    d["abs"] = d["err"].abs()
    echo(f"\n--- Error structure of '{model}' (out-of-fold, {len(d)} days) ---")
    echo(f"Overall MAE {d['abs'].mean():.2f}; average error {d['err'].mean():+.2f} (negative = we under-predict)")
    bad = d["y"] >= thr
    echo(f"Unhealthy days (>= {thr:g}): MAE {d.loc[bad, 'abs'].mean():.2f}, average error {d.loc[bad, 'err'].mean():+.2f}")
    echo(f"Healthy days:                MAE {d.loc[~bad, 'abs'].mean():.2f}, average error {d.loc[~bad, 'err'].mean():+.2f}")
    missed = int((bad & (d["p"] < thr)).sum())
    false_alarm = int((~bad & (d["p"] >= thr)).sum())
    echo(f"Missed unhealthy days: {missed} of {int(bad.sum())}.  False alarms: {false_alarm}.")
    by_month = d.groupby(d.index.month)["abs"].agg(["mean", "count"]).round(2)
    echo("MAE by month (month: MAE, days):  " + "  ".join(f"{m}: {r['mean']:.1f} ({int(r['count'])})" for m, r in by_month.iterrows()))
    return {"mae": float(d["abs"].mean()), "bias": float(d["err"].mean()), "missed": missed,
            "false_alarms": false_alarm, "n_unhealthy": int(bad.sum()),
            "mae_unhealthy": float(d.loc[bad, "abs"].mean()) if bad.any() else None,
            "mae_by_month": by_month["mean"].to_dict()}


def data_checks(train, echo=print):
    echo("\n--- Data checks ---")
    dup = int(pd.to_datetime(train["date"]).duplicated().sum())
    echo(f"Duplicate dates: {dup}")
    cont = features._continuous(train)
    gaps = int(cont["pm25_full"].isna().sum())
    echo(f"Days with no usable full-day PM2.5 (gaps): {gaps} of {len(cont)}")
    neg = int((cont["pm25_full"] < 0).sum())
    huge = int((cont["pm25_full"] > 500).sum())
    echo(f"Impossible values (negative or above 500): {neg + huge}")
    return {"duplicates": dup, "gaps": gaps, "impossible": neg + huge}


def worksheet(oof, X, daily_cont, model, ref, n=20):
    err = (oof["y_true"] - oof[f"pred_{model}"]).abs().dropna().sort_values(ascending=False).head(n)
    ws = pd.concat([oof.loc[err.index, ["y_true", f"pred_{model}"]], err.rename("abs_error"),
                    X.loc[err.index, SHOW + ["wind_change", "pressure_change"]]], axis=1)
    ws["next_day_hours"] = daily_cont["hours_full"].shift(-1).reindex(ws.index).fillna(0)
    sug = [suggest_cause(r, ref) for _, r in ws.iterrows()]
    ws["suggested_cause"] = [s[0] for s in sug]
    ws["why_suggested"] = [s[1] for s in sug]
    ws = ws.drop(columns=["next_day_hours"])
    ws.insert(0, "date", ws.index.strftime("%Y-%m-%d"))
    ws["cause"] = ""          # YOU fill this in
    ws["notes"] = ""
    return ws.round(2)


def summarise_worksheet(path, echo=print):
    if not Path(path).exists():
        return None
    ws = pd.read_csv(path)
    filled = ws["cause"].fillna("").astype(str).str.strip()
    if not (filled != "").any():
        return None
    counts = filled[filled != ""].value_counts()
    echo("\n--- Your filled worksheet: causes of the worst errors ---")
    for cause, k in counts.items():
        echo(f"  {cause}: {k}")
    return counts.to_dict()


def regimes(X, oof, model, k, echo=print):
    """k-means on the standardised inputs. Shows which kind of day is hardest."""
    from sklearn.cluster import KMeans
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    cols = ["pm25_today", "temp_today", "humidity_today", "wind_today", "pressure_today", "doy_sin", "doy_cos"]
    Z = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(X[cols]))
    lab = pd.Series(KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(Z), index=X.index)
    d = oof[["y_true", f"pred_{model}"]].dropna()
    d = d.assign(abs=(d["y_true"] - d[f"pred_{model}"]).abs(), cluster=lab.reindex(d.index))
    out = d.groupby("cluster").agg(days=("abs", "size"), mean_pm25=("y_true", "mean"), mae=("abs", "mean")).round(2)
    out["mean_temp"] = X.groupby(lab)["temp_today"].mean().round(1)
    out["mean_wind"] = X.groupby(lab)["wind_today"].mean().round(1)
    out["share_of_days"] = (out["days"] / out["days"].sum()).round(2)
    echo(f"\n--- k-means regimes (k={k}). Which kind of day has the biggest MAE? ---")
    echo(out.to_string())
    return out


def analyze(daily, logs_dir=LOGS_DIR, model="persistence", threshold=None, kmeans=0, feature_set="base", echo=print):
    thr = config.UNHEALTHY_THRESHOLD if threshold is None else float(threshold)
    logs_dir = Path(logs_dir)
    oof_path = logs_dir / f"oof_{feature_set}.csv"
    if not oof_path.exists():
        sys.exit(f"{oof_path.name} not found. Run first:  python train.py")
    oof = pd.read_csv(oof_path, parse_dates=["date"]).set_index("date")
    if f"pred_{model}" not in oof.columns:
        sys.exit(f"No column pred_{model} in {oof_path.name}. Models there: "
                 f"{', '.join(c[5:] for c in oof.columns if c.startswith('pred_'))}")

    train = data_sources.load_train(daily)                          # TRAIN ROWS ONLY
    X, y_reg, _ = features.make_dataset(train, thr)
    cont = features._continuous(train)
    ref = {"p99_true": float(y_reg.quantile(0.99)), "p95_true": float(y_reg.quantile(0.95)),
           "sd_wind_change": float(X["wind_change"].std()), "sd_pressure_change": float(X["pressure_change"].std())}

    out = {"structure": error_structure(oof, model, thr, echo), "checks": data_checks(train, echo)}
    ws = worksheet(oof, X, cont, model, ref)
    target = logs_dir / "error_worksheet_1.csv"
    if target.exists():
        target = logs_dir / "error_worksheet_1_new.csv"
        echo(f"\nlogs/error_worksheet_1.csv already exists, so it was NOT changed. New suggestions: {target.name}")
    ws.to_csv(target, index=False)
    echo(f"\nWorst 20 forecasts written to {target}.")
    echo("Suggested causes (count): " + ", ".join(f"{c} {n}" for c, n in ws["suggested_cause"].value_counts().items()))
    echo(f"Open it in Excel, check each day, and fill the `cause` column using: {' | '.join(CAUSES)}")
    out["worksheet"] = ws
    out["worksheet_path"] = str(target)
    out["filled"] = summarise_worksheet(logs_dir / "error_worksheet_1.csv", echo)
    if kmeans:
        out["regimes"] = regimes(X, oof, model, kmeans, echo)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["db", "csv"], default="db")
    ap.add_argument("--model", default="persistence")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--kmeans", type=int, default=0, help="number of regimes (try 4); 0 = skip")
    ap.add_argument("--feature-set", default="base")
    a = ap.parse_args()
    import train
    analyze(train.load_daily(a.source), model=a.model, threshold=a.threshold, kmeans=a.kmeans,
            feature_set=a.feature_set)


if __name__ == "__main__":
    main()
