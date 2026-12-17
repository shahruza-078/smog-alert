"""december_check tests [A]. No internet needed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

import december_check
from test_ml import make_daily


def test_table_has_each_past_december_and_no_test_rows():
    t = december_check.december_table(make_daily())
    assert any(p.startswith("December 2023") for p in t["period"])
    assert t["period"].iloc[-1] == "all other months"
    assert not any("2026" in p for p in t["period"])          # December 2026 is not in the training data
    assert (t["days"] > 0).all() and t[["persistence", "linear_regression"]].notna().all().all()
