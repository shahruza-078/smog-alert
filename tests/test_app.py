"""Tests for app.py [B]: the public page and the scheduler's "is it due?" rules."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import pytest

import app
import config
import db


@pytest.fixture(autouse=True)
def temp_database(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATABASE_PATH", str(tmp_path / "test.db"), raising=False)
    db.init_db()


def log_ok(day="2026-11-26", pred=40.0, unhealthy=True):
    db.log_prediction({"target_date": day, "pred_pm25": pred, "prob_unhealthy": 0.7,
                       "is_unhealthy": unhealthy, "confidence": 0.7, "model_version": "v1",
                       "input_json": {}, "status": "ok"})


def test_page_works_on_empty_database():
    page = app.render_page()
    assert "No forecast yet" in page and "What we store" in page


def test_page_shows_forecast_and_accuracy():
    log_ok()
    db.fill_label("2026-11-26", 36.0)
    page = app.render_page()
    assert "2026-11-26" in page and "Average error: 4.0" in page


def test_accuracy_counts_caught_and_false_alarms():
    log_ok("2026-11-20", 40, True); db.fill_label("2026-11-20", 30)    # caught
    log_ok("2026-11-21", 40, True); db.fill_label("2026-11-21", 5)     # false alarm
    acc = app.accuracy()
    assert (acc["n"], acc["bad_days"], acc["caught"], acc["false_alarms"]) == (2, 1, 1, 1)


def test_evening_due_window_and_after_posting():
    assert not app.evening_due(pd.Timestamp("2026-11-25 19:00"))
    assert app.evening_due(pd.Timestamp("2026-11-25 20:20"))
    log_ok("2026-11-26")
    assert app.evening_due(pd.Timestamp("2026-11-25 20:20"))           # logged but not yet posted
    db.mark_posted("2026-11-26", "v1")
    assert not app.evening_due(pd.Timestamp("2026-11-25 20:20"))       # posted: never again
    assert not app.evening_due(pd.Timestamp("2026-11-25 23:45"))


def test_nextday_due_only_when_labels_missing():
    assert not app.nextday_due(pd.Timestamp("2026-11-27 08:00"))
    log_ok("2026-11-26")
    assert app.nextday_due(pd.Timestamp("2026-11-27 08:00"))
    assert not app.nextday_due(pd.Timestamp("2026-11-27 06:00"))
    db.fill_label("2026-11-26", 30.0)
    assert not app.nextday_due(pd.Timestamp("2026-11-27 08:00"))


def test_page_hides_unposted_no_forecast_rows():
    db.log_prediction({"target_date": "2026-11-28", "model_version": "none", "status": "no_forecast",
                       "reason": "rehearsal"})
    log_ok("2026-11-30")
    page = app.render_page()
    assert "2026-11-30" in page and "rehearsal" not in page
    assert "2026-11-28" not in page                     # unposted no_forecast is not shown
    db.mark_posted("2026-11-28", "none")
    assert "2026-11-28" in app.render_page()            # once it was posted, subscribers saw it


def test_status_comes_from_database_not_memory():
    log_ok("2026-11-30")
    db.fill_label("2026-11-30", 31.0)
    page = app.render_page()
    assert "Last real value filled in: 20" in page      # a timestamp, not "None"


def test_api_latest_json_has_forecast_and_real_value():
    assert app.latest_json()["forecast"] is None
    log_ok(pred=40.0)
    db.fill_label("2026-11-26", 36.0)
    data = app.latest_json()
    assert data["forecast"]["pm25"] == 40.0 and data["forecast"]["real_pm25"] == 36.0
    assert data["forecast"]["unhealthy"] is True and data["unhealthy_threshold"] == config.UNHEALTHY_THRESHOLD


def test_chart_needs_two_days_and_shows_both_lines():
    log_ok("2026-11-25", 30.0)
    assert "<svg" not in app.render_page()
    log_ok("2026-11-26", 40.0)
    db.fill_label("2026-11-25", 28.0)
    page = app.render_page()
    assert "<svg" in page and "warning level 25" in page and page.count("<polyline") == 2


def _serve():
    import threading
    from http.server import ThreadingHTTPServer
    srv = ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def _request(srv, method, path):
    import http.client
    c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=5)
    c.request(method, path)
    r = c.getresponse()
    return r.status, r.read(), r


def test_http_hardening_query_head_exact_paths_and_no_version_leak():
    srv = _serve()
    try:
        assert _request(srv, "GET", "/?utm_source=telegram")[0] == 200       # tracking parameters are fine
        status, body, _ = _request(srv, "HEAD", "/health")
        assert status == 200 and body == b""                                  # monitors may use HEAD
        assert _request(srv, "GET", "/healthz")[0] == 404                    # exact paths only
        assert _request(srv, "GET", "/api/latest/../../etc/passwd")[0] == 404
        assert _request(srv, "GET", "/.env")[0] == 404
        assert _request(srv, "POST", "/")[0] == 501
        _, _, resp = _request(srv, "GET", "/nope")
        assert "Python" not in (resp.getheader("Server") or "")             # no software version leak
    finally:
        srv.shutdown()


def test_page_survives_a_forecast_row_without_a_number():
    db.log_prediction({"target_date": "2026-12-06", "pred_pm25": float("nan"), "prob_unhealthy": None,
                       "is_unhealthy": None, "confidence": None, "model_version": "v0",
                       "input_json": {}, "status": "ok"})
    assert "No forecast yet" in app.render_page()
    assert app.latest_json()["forecast"] is None


def test_security_headers_cache_and_slow_client_timeout():
    srv = _serve()
    try:
        _, _, page = _request(srv, "GET", "/")
        assert page.getheader("X-Content-Type-Options") == "nosniff"
        assert page.getheader("X-Frame-Options") == "DENY"
        assert "default-src 'none'" in page.getheader("Content-Security-Policy")
        assert page.getheader("Cache-Control") == "public, max-age=60"
        _, _, health = _request(srv, "GET", "/health")
        assert health.getheader("Cache-Control") == "no-store"       # a monitor must never get a cached "ok"
    finally:
        srv.shutdown()
    assert app.Handler.timeout and app.Handler.timeout <= 30


def _log(day, pred, real=None, today_seen=None, posted=True, version="v0"):
    import json
    db.log_prediction({"target_date": day, "pred_pm25": pred, "prob_unhealthy": None,
                       "is_unhealthy": pred >= 25, "confidence": None, "model_version": version,
                       "input_json": json.dumps({"pm25_today": today_seen if today_seen is not None else pred}),
                       "status": "ok"})
    if posted:
        db.mark_posted(day, version)
    if real is not None:
        db.fill_label(day, real)


def test_rule_uses_the_today_value_the_service_saw_not_a_later_download():
    _log("2026-12-02", pred=40, real=30, today_seen=40)          # rule error 10 = model error 10
    _log("2026-12-03", pred=10, real=20, today_seen=10)          # rule error 10 = model error 10
    acc = app.accuracy()
    assert acc["mae"] == pytest.approx(10.0)
    assert acc["baseline_mae"] == pytest.approx(10.0)            # persistence v0 and the rule are the same thing


def test_status_is_ok_when_nothing_is_due_yet():
    assert app.status_problems(pd.Timestamp("2026-12-05 12:00")) == []


def test_status_reports_a_missing_or_unposted_evening_forecast():
    late = pd.Timestamp("2026-12-05 21:30")
    assert any("no forecast logged" in p for p in app.status_problems(late))
    _log("2026-12-06", pred=20, posted=False)
    assert any("not posted" in p for p in app.status_problems(late))
    db.mark_posted("2026-12-06", "v0")
    assert app.status_problems(late) == []
    assert app.status_problems(pd.Timestamp("2026-12-05 20:30")) == []      # still inside the grace time


def test_status_reports_forecasts_that_never_got_their_real_value():
    _log("2026-12-02", pred=20)                                    # no real value filled in
    assert any("without a real value" in p for p in app.status_problems(pd.Timestamp("2026-12-05 11:00")))
    assert app.status_problems(pd.Timestamp("2026-12-05 08:00")) == []      # too early to complain


def test_status_ignores_the_evening_post_during_a_dry_run(monkeypatch):
    monkeypatch.setenv("DRY_RUN", "1")
    assert app.status_problems(pd.Timestamp("2026-12-05 22:00")) == []


def test_status_endpoint_gives_503_on_a_problem_and_200_when_fine(monkeypatch):
    srv = _serve()
    try:
        monkeypatch.setattr(app, "_now", lambda: pd.Timestamp("2026-12-05 12:00"))
        assert _request(srv, "GET", "/status")[0] == 200
        monkeypatch.setattr(app, "_now", lambda: pd.Timestamp("2026-12-05 22:00"))
        status, body, _ = _request(srv, "GET", "/status")
        assert status == 503 and b"no forecast logged" in body
    finally:
        srv.shutdown()


def test_second_source_never_takes_the_scheduler_down(monkeypatch):
    import types
    fake = types.ModuleType("second_source")

    def no_token():
        raise SystemExit("AQICN_TOKEN not found")            # what the real _token() does without a token
    fake.collect = no_token
    monkeypatch.setitem(sys.modules, "second_source", fake)
    assert app.collect_second_source() == "skipped: AQICN_TOKEN is not set"
    fake.collect = lambda: "logged"
    assert app.collect_second_source() == "logged"

    def boom():
        raise ValueError("odd answer")
    fake.collect = boom
    assert app.collect_second_source() == "skipped: ValueError"


def test_second_source_module_missing_is_not_fatal(monkeypatch):
    monkeypatch.setitem(sys.modules, "second_source", None)   # makes "import second_source" raise ImportError
    assert app.collect_second_source().startswith("skipped:")


def test_scheduler_asks_the_second_source_once_an_hour_and_keeps_running(monkeypatch):
    import threading
    calls, stop = [], threading.Event()

    def fake_second():
        calls.append(1)
        if len(calls) >= 2:
            stop.set()
        raise RuntimeError("a broken second source must not stop the loop")
    monkeypatch.setattr(app, "SECOND_SOURCE_SECONDS", 0)       # "an hour" is 0 s here: due on every tick
    monkeypatch.setattr(app, "STATE", {"last_evening": None, "last_nextday": None, "last_second_source": None})
    t = threading.Thread(target=app.scheduler_loop, args=(stop,),
                         kwargs={"tick": 0.01, "clock": lambda: pd.Timestamp("2026-12-06 12:00"),
                                 "second": fake_second})
    t.start()
    t.join(timeout=5)
    assert not t.is_alive() and len(calls) >= 2
