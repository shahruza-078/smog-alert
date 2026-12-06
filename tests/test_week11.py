"""Week 11 tests [A]: new feature sets, error analysis, same-answer check. No internet needed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import pytest

import check_same_answer
import config
import error_analysis
import features
import predict
import train
from test_ml import at, make_daily, quiet


def test_feature_sets_are_nested_and_known():
    fs = features.FEATURE_SETS
    assert fs["base"] == features.FEATURE_COLUMNS
    assert set(fs["base"]) < set(fs["trend"]) < set(fs["trend_weather"])
    assert fs["trend_weather"] == features.ALL_FEATURE_COLUMNS


def test_new_features_do_not_use_the_future():
    daily = make_daily()
    D = pd.Timestamp("2025-06-10")
    base = at(features.build_features(daily), D)
    changed = daily.copy()
    later = pd.to_datetime(changed["date"]) > D
    changed.loc[later, ["pm25_today", "pm25_full", "temp_today", "wind_today", "pressure_today"]] = 999.0
    changed.loc[pd.to_datetime(changed["date"]) == D, "pm25_full"] = 999.0
    pd.testing.assert_series_equal(base, at(features.build_features(changed), D))


def test_new_features_have_the_meaning_we_claim():
    daily = make_daily("2026-01-01", "2026-01-20")
    X = features.build_features(daily)
    d = daily.set_index("date")
    D, P = pd.Timestamp("2026-01-12"), pd.Timestamp("2026-01-11")
    assert at(X, D)["pm25_trend"] == pytest.approx(d.loc[D, "pm25_today"] - d.loc[P, "pm25_full"])
    assert at(X, D)["wind_change"] == pytest.approx(d.loc[D, "wind_today"] - d.loc[P, "wind_today"])
    assert at(X, D)["pm25_evening_gap"] == pytest.approx(d.loc[D, "pm25_last3h"] - d.loc[D, "pm25_today"])


def test_make_dataset_can_pick_columns():
    X, _, _ = features.make_dataset(make_daily("2026-01-01", "2026-02-15"), columns=features.FEATURE_SETS["trend"])
    assert list(X.columns) == features.FEATURE_SETS["trend"]


def test_train_logs_each_feature_set_and_keeps_v0_inputs(tmp_path):
    daily = make_daily()
    train.run(daily, models_dir=tmp_path / "m", logs_dir=tmp_path / "l", echo=quiet)
    out = train.run(daily, models_dir=tmp_path / "m", logs_dir=tmp_path / "l", echo=quiet, feature_set="trend")
    assert set(out["results"]) == {"persistence", "linear_regression"}
    log = pd.read_csv(tmp_path / "l" / "experiment_log.csv")
    assert len(log) == 5 and log["What changed"].str.contains(r"\[trend\]").sum() == 2
    assert (tmp_path / "l" / "oof_base.csv").exists() and (tmp_path / "l" / "oof_trend.csv").exists()
    train.run(daily, models_dir=tmp_path / "m", logs_dir=tmp_path / "l", echo=quiet, save=True)
    bundle = predict.load_model(models_dir=tmp_path / "m")
    assert bundle["features"] == features.FEATURE_COLUMNS          # model v0 is unchanged


def test_unknown_feature_set_is_refused(tmp_path):
    with pytest.raises(SystemExit):
        train.run(make_daily(), models_dir=tmp_path, logs_dir=tmp_path, echo=quiet, feature_set="magic")


def test_error_analysis_writes_worksheet_and_never_overwrites(tmp_path):
    daily = make_daily()
    train.run(daily, models_dir=tmp_path, logs_dir=tmp_path, echo=quiet)
    out = error_analysis.analyze(daily, logs_dir=tmp_path, kmeans=3, echo=quiet)
    ws = pd.read_csv(tmp_path / "error_worksheet_1.csv")
    assert len(ws) == 20 and set(ws["suggested_cause"]) <= set(error_analysis.CAUSES)
    assert ws["cause"].isna().all()                                  # the student decides
    assert ws["abs_error"].is_monotonic_decreasing
    assert len(out["regimes"]) == 3 and out["checks"]["duplicates"] == 0
    ws["cause"] = ws["cause"].astype(object)
    ws.loc[0, "cause"] = "rare event"                                # the student fills one in
    ws.to_csv(tmp_path / "error_worksheet_1.csv", index=False)
    out2 = error_analysis.analyze(daily, logs_dir=tmp_path, echo=quiet)
    assert (tmp_path / "error_worksheet_1_new.csv").exists()
    assert pd.read_csv(tmp_path / "error_worksheet_1.csv").loc[0, "cause"] == "rare event"
    assert out2["filled"] == {"rare event": 1}


def test_error_analysis_never_looks_at_the_test_period(tmp_path):
    daily = make_daily()
    train.run(daily, models_dir=tmp_path, logs_dir=tmp_path, echo=quiet)
    out = error_analysis.analyze(daily, logs_dir=tmp_path, echo=quiet)
    last = pd.to_datetime(out["worksheet"]["date"]).max()
    assert last < pd.Timestamp(config.TEST_START_DATE)


def test_suggest_cause_rules():
    ref = {"p99_true": 100, "p95_true": 60, "sd_wind_change": 1, "sd_pressure_change": 2}
    row = pd.Series({"next_day_hours": 24, "pm25_today": 20, "pm25_lag1": 20, "pm25_mean7": 20, "wind_today": 3,
                     "pressure_today": 950, "wind_change": 0.1, "pressure_change": 0.1, "y_true": 22})
    assert error_analysis.suggest_cause(row, ref)[0] == "other"
    assert error_analysis.suggest_cause(row.copy().where(row.index != "next_day_hours", 12), ref)[0] == "wrong label"
    assert error_analysis.suggest_cause(row.copy().where(row.index != "y_true", 150), ref)[0] == "typo/outlier"
    assert error_analysis.suggest_cause(row.copy().where(row.index != "wind_change", 5), ref)[0] == "missing feature"
    assert error_analysis.suggest_cause(row.copy().where(row.index != "y_true", 70), ref)[0] == "rare event"
    nan = row.copy(); nan["wind_today"] = np.nan
    assert error_analysis.suggest_cause(nan, ref)[0] == "missing feature"


def test_same_answer_check(tmp_path, monkeypatch):
    daily = make_daily()
    train.run(daily, models_dir=tmp_path / "m", logs_dir=tmp_path / "l", save=True, echo=quiet)
    bundle = predict.load_model(models_dir=tmp_path / "m")
    rows = []
    for day in ("2026-11-18", "2026-11-19", "2026-11-20"):
        rec = predict.predict_tomorrow(daily, bundle, day=day)
        import json
        rows.append({"target_date": rec["target_date"], "model_version": "v0", "status": "ok",
                     "prediction": rec["pred_pm25"], "input": json.dumps(rec["input_json"])})
    logged = pd.DataFrame(rows)
    monkeypatch.setattr(predict, "MODELS_DIR", tmp_path / "m")
    same = check_same_answer.check(daily, logged, models_dir=tmp_path / "m")
    assert (same["result"] == "same").all()
    revised = daily.copy()                                           # data changed after the forecast
    revised.loc[revised["date"] == "2026-11-19", "pm25_today"] += 30
    diff = check_same_answer.check(revised, logged, models_dir=tmp_path / "m")
    assert (diff["result"] == "DIFFERENT").sum() >= 1
    assert diff.loc[diff["result"] == "DIFFERENT", "input_diff"].str.contains("pm25_today").all()
