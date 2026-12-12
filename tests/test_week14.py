"""Week 14 tests [A]: ensemble models and the winter-by-year check. No internet needed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

import ensemble_compare as ec
from test_ml import make_daily, quiet


def test_winter_label():
    assert ec.winter_label(pd.Timestamp("2024-12-15")) == "2024/25"
    assert ec.winter_label(pd.Timestamp("2025-01-10")) == "2024/25"
    assert ec.winter_label(pd.Timestamp("2025-02-28")) == "2024/25"
    assert ec.winter_label(pd.Timestamp("2025-07-01")) == "rest of year"


def test_compare_runs_logs_and_never_touches_test(tmp_path):
    out = ec.compare(make_daily(), echo=quiet, logs_dir=tmp_path)
    assert {"adaboost", "bagging", "gradient_boosting", "random_forest",
            "persistence", "linear_regression"} <= set(out["results"])
    assert (tmp_path / "ensemble_compare.csv").exists()
    assert (tmp_path / "winter_by_year.csv").exists()
    log = pd.read_csv(tmp_path / "experiment_log.csv")
    assert log["What changed"].str.contains("random_forest").any()
    assert log["What changed"].str.contains("Winter-by-year").any()
    assert out["oof"].index.max() < pd.Timestamp("2026-09-25")      # TEST_START_DATE: no test rows used
    assert (out["winters"]["period"] != "rest of year").sum() >= 1


def test_no_log_option_writes_no_log(tmp_path):
    ec.compare(make_daily(), echo=quiet, logs_dir=tmp_path, log=False)
    assert not (tmp_path / "experiment_log.csv").exists()
