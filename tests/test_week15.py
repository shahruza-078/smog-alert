"""Week 15 [B]: stuck/stale input check, chance of an unhealthy day on the page and in JSON,
ground-station check, rate limiting, and the weather-forecast experiment's data loader."""
import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import pytest

import app
import config
import data_sources as ds
import db
import input_checks
import jobs
import second_source


@pytest.fixture(autouse=True)
def temp_database(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATABASE_PATH", str(tmp_path / "test.db"), raising=False)
    db.init_db()


def hourly(day="2026-12-16", values=None, last_hour=20):
    times = pd.date_range(pd.Timestamp(day), pd.Timestamp(day) + pd.Timedelta(hours=last_hour), freq="h")
    if values is None:
        values = [20.0 + (i % 5) for i in range(len(times))]
    return pd.DataFrame({"time": times, "pm2_5": values[:len(times)], "temperature_2m": 2.0,
                         "relative_humidity_2m": 70.0, "wind_speed_10m": 3.0,
                         "surface_pressure": 960.0, "precipitation": 0.0})


# ----------------------------------------------------------------------------- stuck / stale input
def test_normal_feed_passes():
    assert input_checks.check_hourly(hourly(), "2026-12-16") == []


def test_stuck_feed_is_refused():
    vals = [20.0 + (i % 5) for i in range(21)]
    vals[8:15] = [33.3] * 7                                   # 7 identical hours in a row
    problems = input_checks.check_hourly(hourly(values=vals), "2026-12-16")
    assert any("stuck" in p for p in problems)


def test_four_identical_hours_are_still_fine():                # the longest run seen in 3 years of real data
    vals = [20.0 + (i % 5) for i in range(21)]
    vals[3:7] = [25.0] * 4
    assert input_checks.check_hourly(hourly(values=vals), "2026-12-16") == []


def test_stale_feed_is_refused():
    problems = input_checks.check_hourly(hourly(last_hour=14), "2026-12-16")   # nothing after 14:00
    assert any("stale" in p for p in problems)


def test_empty_feed_is_refused():
    assert input_checks.check_hourly(pd.DataFrame(columns=["time", "pm2_5"]), "2026-12-16")


def test_evening_job_posts_no_forecast_for_a_stuck_feed():
    def stuck_fetch(start, end):
        times = pd.date_range(pd.Timestamp(start), pd.Timestamp("2026-11-25 20:00"), freq="h")
        return pd.DataFrame({"time": times, "pm2_5": 30.0, "temperature_2m": 5.0, "relative_humidity_2m": 60.0,
                             "wind_speed_10m": 3.0, "surface_pressure": 950.0, "precipitation": 0.0})
    sent = []
    result = jobs.evening_job(pd.Timestamp("2026-11-25 20:30"), fetch=stuck_fetch,
                              predict_fn=lambda d: pytest.fail("the model must not run on stuck data"),
                              send=lambda text: sent.append(text) or True)
    assert result["forecast"] == "no_forecast"
    assert "looked broken or out of date" in sent[0]


# ----------------------------------------------------------------------------- chance of an unhealthy day
def log_forecast(prob):
    db.log_prediction({"target_date": "2026-12-17", "pred_pm25": 23.2, "prob_unhealthy": prob,
                       "is_unhealthy": True, "confidence": 0.85, "model_version": "v1",
                       "input_json": {}, "status": "ok"})


def test_json_and_page_show_the_chance():
    log_forecast(0.85)
    assert app.latest_json()["forecast"]["chance_unhealthy"] == 0.85
    page = app.render_page()
    assert "Chance of an unhealthy day" in page and "85%" in page and "Unhealthy day likely" in page
    assert "from 40%" in page                       # the cutoff is read from models/model_v1.json


def test_v0_forecast_has_no_chance():
    log_forecast(None)
    assert app.latest_json()["forecast"]["chance_unhealthy"] is None
    assert "Chance of an unhealthy day" not in app.render_page()


# ----------------------------------------------------------------------------- ground station
def test_station_check_compares_full_days(tmp_path, monkeypatch):
    log_path = tmp_path / "aqicn_log.csv"
    monkeypatch.setattr(second_source, "LOG_PATH", log_path)
    rows = [{"observed_at": f"2026-12-10 {h:02d}:00", "pm25_ugm3": 30.0} for h in range(10)]     # 10 readings
    rows += [{"observed_at": f"2026-12-11 {h:02d}:00", "pm25_ugm3": 10.0} for h in range(3)]     # too few
    pd.DataFrame(rows, columns=second_source.LOG_COLUMNS).to_csv(log_path, index=False)
    db.upsert_daily(ds.hourly_to_daily(pd.concat([hourly("2026-12-10", last_hour=23), hourly("2026-12-11", last_hour=23)])))
    sc = app.station_check()
    assert sc["n"] == 1 and sc["rows"][0][0] == "2026-12-10" and sc["agree"] in (0, 1)
    assert "Check against a ground station" in app.render_page()


def test_station_check_without_a_log_never_breaks_the_page(tmp_path, monkeypatch):
    monkeypatch.setattr(second_source, "LOG_PATH", tmp_path / "missing.csv")
    assert app.station_check() == {"n": 0}
    assert "the comparison appears once full days are collected" in app.render_page()


# ----------------------------------------------------------------------------- rate limit
def test_rate_limiter_counts_per_address_and_forgets_after_the_window():
    now = [0.0]
    lim = app.RateLimiter(limit=3, window=60, clock=lambda: now[0])
    assert all(lim.allow("a") for _ in range(3))
    assert not lim.allow("a")                       # 4th within a minute
    assert lim.allow("b")                           # another address is not affected
    now[0] = 61.0
    assert lim.allow("a")                           # the window has passed


def test_server_answers_429_but_never_limits_health(monkeypatch):
    monkeypatch.setattr(app, "LIMITER", app.RateLimiter(limit=2, window=60))
    server = ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        codes = []
        for _ in range(3):
            try:
                codes.append(urllib.request.urlopen(base + "/api/latest", timeout=5).status)
            except urllib.error.HTTPError as e:
                codes.append(e.code)
        assert codes == [200, 200, 429]
        assert all(urllib.request.urlopen(base + "/health", timeout=5).status == 200 for _ in range(5))
    finally:
        server.shutdown()


# ----------------------------------------------------------------------------- experiment loader
def test_experiment_gives_row_d_the_weather_of_d_plus_1(tmp_path):
    import weather_forecast_experiment as w
    cols = ["date", "pm25_today", "pm25_max_today", "pm25_last3h", "temp_today", "humidity_today", "wind_today",
            "pressure_today", "precip_today", "pm25_full_raw", "hours_in_window", "hours_full"] + w.FORECAST_COLUMNS
    rows = [[f"2026-01-0{i}", 20, 30, 25, 0, 70, 3, 960, 0, 22, 20, 24, i, 70, 10 * i, 15, 960, 0] for i in (1, 2, 3)]
    path = tmp_path / "d.csv"
    pd.DataFrame(rows, columns=cols).to_csv(path, index=False)
    daily, nxt = w.load_daily_with_forecast(path)
    assert nxt.loc[pd.Timestamp("2026-01-01"), "next_wind"] == 20          # the forecast for 2 January
    assert pd.isna(nxt.loc[pd.Timestamp("2026-01-03"), "next_wind"])       # nothing after the last day
    assert int(daily["is_reliable"].sum()) == 3
