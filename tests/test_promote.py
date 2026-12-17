"""promote.py tests [A]: refusal reasons, approval, log, rollback. No internet needed."""
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib
import pandas as pd

import predict
import promote
import train
from test_ml import make_daily, quiet


def make_models(tmp_path):
    """v1 = linear regression. v2 = a copy of v1 whose files we can edit to play out each case."""
    m, l = tmp_path / "m", tmp_path / "l"
    train.run(make_daily(), models_dir=m, logs_dir=l, version=1, save=True, echo=quiet,
              model_name="linear_regression", classifier_name="logistic_balanced", cutoff=0.4)
    return m, l


def add_version(models, number, edit=None):
    bundle = joblib.load(models / "model_v1.joblib")
    meta = json.loads((models / "model_v1.json").read_text(encoding="utf-8"))
    meta = copy.deepcopy(meta)
    meta["version"] = bundle["version"] = f"v{number}"
    if edit:
        edit(meta, bundle)
    joblib.dump(bundle, models / f"model_v{number}.joblib")
    (models / f"model_v{number}.json").write_text(json.dumps(meta), encoding="utf-8")


def better(meta, bundle):
    meta["cv_scores"]["linear_regression"]["mae"] -= 0.5


def test_clear_gain_is_approved_and_logged(tmp_path):
    m, l = make_models(tmp_path)
    add_version(m, 2, better)
    out = []
    assert promote.promote("v2", models_dir=m, logs_dir=l, echo=out.append) is True
    text = "\n".join(out)
    assert "APPROVED" in text and "fly secrets set MODEL_VERSION=v2" in text
    log = promote.read_log(l / "promotions.csv")
    assert list(log["action"]) == ["promote"] and log["from_version"].iloc[0] == "v1"


def test_no_real_gain_is_refused_with_a_reason(tmp_path):
    m, l = make_models(tmp_path)
    add_version(m, 2)                                            # identical scores
    out = []
    assert promote.promote("v2", models_dir=m, logs_dir=l, echo=out.append) is False
    assert "not at least" in "\n".join(out)
    assert list(promote.read_log(l / "promotions.csv")["action"]) == ["refuse"]


def test_lower_recall_is_refused_even_if_mae_is_better(tmp_path):
    m, l = make_models(tmp_path)

    def worse_flag(meta, bundle):
        better(meta, bundle)
        meta["classifier_cv"]["0.4"]["recall"] -= 0.10
    add_version(m, 2, worse_flag)
    out = []
    assert promote.promote("v2", models_dir=m, logs_dir=l, echo=out.append) is False
    assert "recall" in "\n".join(out)


def test_unknown_features_threshold_and_broken_model_are_refused(tmp_path):
    m, l = make_models(tmp_path)

    def bad(meta, bundle):
        better(meta, bundle)
        meta["features"] = meta["features"] + ["tomorrow_wind"]
        meta["unhealthy_threshold"] = 35.0
        bundle["regressor"] = object()                         # cannot predict
    add_version(m, 2, bad)
    out = []
    assert promote.promote("v2", models_dir=m, logs_dir=l, echo=out.append) is False
    text = "\n".join(out)
    assert "tomorrow_wind" in text and "threshold" in text and "cannot predict" in text


def test_missing_or_not_newer_candidate_is_refused(tmp_path):
    m, l = make_models(tmp_path)
    assert promote.promote("v7", models_dir=m, logs_dir=l, echo=quiet) is False
    assert promote.promote("v1", current="v1", models_dir=m, logs_dir=l, echo=quiet) is False


def test_dry_run_writes_nothing_and_saved_files_never_change(tmp_path):
    m, l = make_models(tmp_path)
    add_version(m, 2, better)
    before = (m / "model_v1.joblib").read_bytes()
    promote.promote("v2", models_dir=m, logs_dir=l, dry_run=True, echo=quiet)
    assert not (l / "promotions.csv").exists()
    assert (m / "model_v1.joblib").read_bytes() == before


def test_rollback_goes_back_once_and_only_once(tmp_path):
    m, l = make_models(tmp_path)
    add_version(m, 2, better)
    promote.promote("v2", models_dir=m, logs_dir=l, echo=quiet)
    out = []
    assert promote.rollback(logs_dir=l, echo=out.append) == "v1"
    assert "fly secrets set MODEL_VERSION=v1" in "\n".join(out)
    assert promote.rollback(logs_dir=l, echo=quiet) is None       # already rolled back
    assert list(promote.read_log(l / "promotions.csv")["action"]) == ["promote", "rollback"]


def test_rollback_without_history_says_so(tmp_path):
    assert promote.rollback(logs_dir=tmp_path, echo=quiet) is None


def test_fly_command_uses_the_app_name_from_fly_toml(tmp_path):
    (tmp_path / "fly.toml").write_text("app = 'my-app'\n", encoding="utf-8")
    assert promote.fly_command("v3", root=tmp_path) == "fly secrets set MODEL_VERSION=v3 -a my-app"
