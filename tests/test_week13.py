"""Week 13 tests [A]: release model (number + flag classifier) and the one-time test evaluation."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import pytest

import config
import predict
import release_eval
import train
from test_ml import make_daily, quiet


def make_v1(tmp_path, cutoff=0.4):
    train.run(make_daily(), models_dir=tmp_path / "m", logs_dir=tmp_path / "l", version=1, save=True, echo=quiet,
              model_name="linear_regression", classifier_name="logistic_balanced", cutoff=cutoff)
    return tmp_path / "m", tmp_path / "l"


def test_release_model_saves_number_and_flag_classifier(tmp_path):
    models, logs = make_v1(tmp_path)
    bundle = predict.load_model(1, models_dir=models)
    assert bundle["classifier"] is not None and bundle["meta"]["decision_probability_threshold"] == 0.4
    assert bundle["meta"]["test_scores"] is None and bundle["meta"]["classifier"] == "logistic_balanced"
    rec = predict.predict_tomorrow(make_daily(), bundle, day="2026-11-20")
    assert rec["status"] == "ok" and rec["prob_unhealthy"] is not None and rec["confidence"] is not None
    assert rec["is_unhealthy"] == (rec["prob_unhealthy"] >= 0.4)
    with pytest.raises(SystemExit):                               # a saved version is never overwritten
        train.run(make_daily(), models_dir=models, logs_dir=logs, version=1, save=True, echo=quiet,
                  model_name="linear_regression", classifier_name="logistic_balanced", cutoff=0.4)


def test_classifier_needs_a_valid_cutoff_and_name(tmp_path):
    for kwargs in ({"classifier_name": "logistic_balanced"}, {"classifier_name": "logistic_balanced", "cutoff": 1.5},
                   {"classifier_name": "magic", "cutoff": 0.4}, {"cutoff": 0.4}):
        with pytest.raises(SystemExit):
            train.run(make_daily(), models_dir=tmp_path, logs_dir=tmp_path, echo=quiet, **kwargs)


def test_release_eval_scores_the_test_period_and_writes_them(tmp_path):
    models, logs = make_v1(tmp_path)
    scores = release_eval.run(make_daily(), 1, models_dir=models, logs_dir=logs, echo=quiet)
    meta = json.loads((models / "model_v1.json").read_text())
    assert meta["test_scores"]["mae"] == pytest.approx(scores["mae"])
    assert scores["test_range"][0] >= config.TEST_START_DATE and scores["test_range"][1] < config.TEST_END_DATE
    assert scores["mae"] > 0 and scores["mae_ci95"][0] <= scores["mae"] <= scores["mae_ci95"][1] + 1e-9
    assert scores["flag_final"]["source"] == "classifier" and scores["flag_final"]["cutoff"] == 0.4
    ff = scores["flag_final"]
    assert ff["caught"] + ff["missed"] == scores["n_unhealthy"]
    assert json.loads((logs / "test_opened.json").read_text())["status"] == "finished"
    assert (logs / "release_eval_v1.json").exists()
    log = pd.read_csv(logs / "experiment_log.csv")
    assert log["What changed"].str.contains("TEST SET").sum() == 1


def test_test_set_can_be_opened_only_once(tmp_path):
    models, logs = make_v1(tmp_path)
    release_eval.run(make_daily(), 1, models_dir=models, logs_dir=logs, echo=quiet)
    with pytest.raises(SystemExit) as e:
        release_eval.run(make_daily(), 1, models_dir=models, logs_dir=logs, echo=quiet)
    assert "only once" in str(e.value)
    train.run(make_daily(), models_dir=models, logs_dir=logs, version=2, save=True, echo=quiet)
    with pytest.raises(SystemExit):                               # another version cannot open it either
        release_eval.run(make_daily(), 2, models_dir=models, logs_dir=logs, echo=quiet)


def test_a_crashed_run_may_be_repeated_but_a_missing_model_is_not_a_peek(tmp_path):
    models, logs = make_v1(tmp_path)
    logs.mkdir(exist_ok=True)
    (logs / "test_opened.json").write_text(json.dumps({"version": "v1", "opened_at": "x", "status": "started"}))
    release_eval.run(make_daily(), 1, models_dir=models, logs_dir=logs, echo=quiet)     # allowed
    with pytest.raises(FileNotFoundError):
        release_eval.run(make_daily(), 9, models_dir=models, logs_dir=tmp_path / "other", echo=quiet)
    assert not (tmp_path / "other" / "test_opened.json").exists()                       # no model, no lock


def test_test_rows_use_only_days_inside_the_test_period():
    X, y, _ = release_eval.test_rows(make_daily(), 25.0)
    assert X.index.min() >= pd.Timestamp(config.TEST_START_DATE)
    assert X.index.max() <= pd.Timestamp(config.TEST_END_DATE) - pd.Timedelta(days=1)
    assert len(X) == len(y) > 50


def test_bootstrap_says_a_clearly_better_model_is_better():
    rng = np.random.default_rng(1)
    good, bad = rng.normal(2, 0.3, 60).clip(0), rng.normal(5, 0.3, 60).clip(0)
    b = release_eval._block_bootstrap(good, bad)
    assert b["diff_ci"][1] < 0 and b["share_better"] > 0.99 and b["mae_ci"][0] < 2.5 < b["mae_ci"][1] + 1
