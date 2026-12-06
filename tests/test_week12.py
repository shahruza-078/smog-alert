"""Week 12 tests [A]: new models, flag classifiers, learning curve, ARIMA comparison. No internet needed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import pytest

import arima_compare
import config
import features
import learning_curve
import predict
import train
from test_ml import make_daily, quiet


def test_default_run_is_unchanged_and_week12_adds_models(tmp_path):
    base = train.run(make_daily(), models_dir=tmp_path, logs_dir=tmp_path / "a", echo=quiet)
    assert set(base["results"]) == {"dummy_median", "persistence", "linear_regression"}
    assert base["classifiers"] is None
    full = train.run(make_daily(), models_dir=tmp_path, logs_dir=tmp_path / "b", echo=quiet, extra_models=True)
    assert {"knn", "decision_tree", "hist_gradient_boosting"} <= set(full["results"])
    assert set(full["classifiers"]) == {"logistic_regression", "logistic_balanced"}


def test_lower_cutoff_never_catches_fewer_unhealthy_days(tmp_path):
    out = train.run(make_daily(), models_dir=tmp_path, logs_dir=tmp_path, echo=quiet, extra_models=True)
    for rows in out["classifiers"].values():
        cutoffs = sorted(rows, reverse=True)                              # 0.5 ... 0.2
        recalls = [rows[c]["recall"] for c in cutoffs]
        flagged = [rows[c]["n_flagged"] for c in cutoffs]
        assert recalls == sorted(recalls) and flagged == sorted(flagged)


def test_every_run_including_new_models_is_logged(tmp_path):
    train.run(make_daily(), models_dir=tmp_path, logs_dir=tmp_path, echo=quiet, extra_models=True)
    log = pd.read_csv(tmp_path / "experiment_log.csv")
    assert len(log) == 6 + 2                                              # 6 regressors + 2 classifiers
    assert log["What changed"].str.contains("hist_gradient_boosting").any()
    assert log["What changed"].str.contains("classifier").sum() == 2
    assert (tmp_path / "oof_clf_base.csv").exists()


def test_a_new_model_can_be_saved_and_used_by_predict(tmp_path):
    train.run(make_daily(), models_dir=tmp_path, logs_dir=tmp_path, version=1, model_name="hist_gradient_boosting",
              save=True, echo=quiet, extra_models=True)
    bundle = predict.load_model(models_dir=tmp_path)
    rec = predict.predict_tomorrow(make_daily(), bundle, day="2026-11-20")
    assert rec["status"] == "ok" and rec["model_version"] == "v1" and rec["pred_pm25"] >= 0


def test_the_test_period_is_never_used_by_the_new_code():
    daily = make_daily()
    out = learning_curve.curve(daily, "linear_regression")
    assert len(out) >= 3 and out["val_mae"].notna().all()
    tr_end = pd.Timestamp(config.TEST_START_DATE) - pd.Timedelta(days=config.GAP_DAYS)
    X, _, _ = features.make_dataset(__import__("data_sources").load_train(daily))
    assert X.index.max() < tr_end


def test_learning_curve_uses_more_and_more_data():
    out = learning_curve.curve(make_daily(), "linear_regression", sizes=(90, 365, 900))
    assert list(out["train_days"]) == sorted(out["train_days"]) and out["train_days"].iloc[0] == 90
    assert "persistence_val_mae" in out.attrs
    assert isinstance(learning_curve.verdict(out), str)


def test_arima_comparison_runs_and_refuses_lag_1():
    pytest.importorskip("statsmodels")
    r = arima_compare.evaluate(make_daily("2024-01-01", "2026-11-24"))
    assert r["mae"] > 0 and r["oof"].notna().sum() > 100
    with pytest.raises(AssertionError):
        arima_compare.evaluate(make_daily("2024-01-01", "2026-11-24"), ar_lags=(1, 2))


def test_arima_prediction_does_not_use_the_unfinished_day():
    """Change the full-day value of day D: the forecast made on the evening of D must not move."""
    pytest.importorskip("statsmodels")
    daily = make_daily("2024-01-01", "2026-11-24")
    base = arima_compare.evaluate(daily)["oof"]
    D = base.dropna().index[len(base.dropna()) // 2]
    changed = daily.copy()
    changed.loc[pd.to_datetime(changed["date"]) == D, "pm25_full"] += 80      # day D's full mean (unknown at 20:00)
    alt = arima_compare.evaluate(changed)["oof"]
    assert alt.loc[D] == pytest.approx(base.loc[D], abs=1e-6)
