"""weather_forecast_experiment.py  [B, week 15]  Would tomorrow's weather forecast help the model?

    python weather_forecast_experiment.py --data data/daily_with_nextday_weather.csv.gz

Question from the error analysis: the worst errors are sudden smog changes caused by weather
the model cannot see (wind and rain clean the air, calm cold nights trap it). Would adding
TOMORROW's weather as an input help?

Data. The daily table is built from Open-Meteo hourly data with the same rules as
data_sources.hourly_to_daily (hours before 20:00 for *_today, full day for the label), plus the
daily mean or sum of the next day's weather from the Open-Meteo Historical Forecast API
(f_temp, f_rh, f_wind, f_wind_max, f_press, f_precip). That API stitches together the first
hours of each forecast run, so it is close to what really happened. A forecast made at 20:00
for the whole next day is less accurate. The result here is therefore an UPPER BOUND: the
most a weather forecast could add. True day-ahead forecasts are only archived from 2024 on
(previous-runs API), which is not enough training history yet.

Rules kept: train rows only (data_sources.load_train; the test period is never read), the same
time-ordered 5-fold cross-validation with a 7-day gap as train.py, every run appended to
logs/experiment_log.csv. Nothing is saved as a model: a v2 would need its own release.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression

import config
import data_sources
import features
import train

FORECAST_COLUMNS = ["f_temp", "f_rh", "f_wind", "f_wind_max", "f_press", "f_precip"]
NEXTDAY_FEATURES = ["next_" + c[2:] for c in FORECAST_COLUMNS]


def load_daily_with_forecast(path):
    """Daily table (same columns as the database) + next-day weather for row D (forecast of D+1)."""
    raw = pd.read_csv(path)
    raw["date"] = pd.to_datetime(raw["date"])
    raw = raw.sort_values("date").reset_index(drop=True)
    reliable = raw["hours_in_window"] >= config.MIN_HOURS_WINDOW
    target_ok = raw["hours_full"] >= config.MIN_HOURS_FULL
    raw["pm25_full"] = raw["pm25_full_raw"].where(target_ok)
    for c in ("pm25_today", "pm25_max_today", "pm25_last3h"):
        raw[c] = raw[c].where(reliable)
    raw["is_reliable"] = reliable.astype(int)
    raw["target_ok"] = target_ok.astype(int)
    nxt = raw.set_index("date")[FORECAST_COLUMNS].shift(-1)          # row D gets the weather of D+1
    nxt.columns = NEXTDAY_FEATURES
    return raw, nxt


def dataset(daily, nxt, with_forecast):
    X, y_reg, y_clf = features.make_dataset(daily, columns=features.FEATURE_COLUMNS)
    if with_forecast:
        X = X.join(nxt, how="left")
    return X, y_reg, y_clf


REGRESSORS = {
    "linear_regression": lambda: train.make_pipeline(LinearRegression()),            # v1's number model
    "gradient_boosting": lambda: train.make_pipeline(HistGradientBoostingRegressor(   # same settings as week 12
        max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=20, random_state=0)),
}


def run(path, log=True):
    daily, nxt = load_daily_with_forecast(path)
    train_rows = data_sources.load_train(daily)
    thr = config.UNHEALTHY_THRESHOLD
    out = {}
    for with_fc in (False, True):
        X, y_reg, y_clf = dataset(train_rows, nxt, with_fc)
        winter = X.index.month.isin([12, 1, 2])
        clf, _ = train.cv_classifier(X, y_clf, {"logistic_balanced": train.make_pipeline(
            LogisticRegression(max_iter=1000, class_weight="balanced"))}, cutoffs=(0.4,))
        flag = clf["logistic_balanced"][0.4]
        for model, make in REGRESSORS.items():
            reg, oof = train.cv_evaluate(X, y_reg, y_clf, {model: make()}, thr)
            seen = oof[f"pred_{model}"].notna()
            err = (oof[f"pred_{model}"] - oof["y_true"]).abs()
            out[(model, "v1 features + tomorrow's weather" if with_fc else "v1 features")] = {
                "rows": int(len(X)), "mae": reg[model]["mae"], "mae_std": reg[model]["mae_std"],
                "mae_winter": float(err[seen & winter].mean()), "mae_rest": float(err[seen & ~winter].mean()),
                "number_recall": reg[model]["recall"],
                "flag_recall_0.4": flag["recall"], "flag_precision_0.4": flag["precision"]}
    if log:
        for model in REGRESSORS:
            a, b = out[(model, "v1 features")], out[(model, "v1 features + tomorrow's weather")]
            train.log_run(train.LOGS_DIR / "experiment_log.csv",
                          f"{model}, v1 features + tomorrow's weather (Open-Meteo historical forecast = upper bound); "
                          "flag: logistic_balanced 0.4",
                          "Error analysis: weather the model cannot see causes the worst errors",
                          f"MAE {b['mae']:.2f} vs {a['mae']:.2f} without (winter {b['mae_winter']:.2f} vs "
                          f"{a['mae_winter']:.2f}); flag recall {b['flag_recall_0.4']:.2f} vs {a['flag_recall_0.4']:.2f}, "
                          f"precision {b['flag_precision_0.4']:.2f} vs {a['flag_precision_0.4']:.2f}",
                          "No - experiment only: upper bound, a v2 needs true day-ahead forecasts and its own release")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(config.ROOT / "data" / "daily_with_nextday_weather.csv.gz"))
    ap.add_argument("--no-log", action="store_true")
    a = ap.parse_args()
    res = run(Path(a.data), log=not a.no_log)
    rows = [{"model": m, "features": f, **v} for (m, f), v in res.items()]
    table = pd.DataFrame(rows).set_index(["model", "features"]).round(3)
    print(table.to_string())
    table.to_csv(config.ROOT / "logs" / "weather_forecast_experiment.csv")


if __name__ == "__main__":
    main()
