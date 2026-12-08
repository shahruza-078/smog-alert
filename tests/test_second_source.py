"""Tests for the AQICN second source [A]. No internet and no token needed."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import pytest

import compare_sources
import second_source as ss

SAMPLE = json.loads((Path(__file__).parent / "fixtures" / "aqicn_sample.json").read_text())


def test_aqi_to_ugm3_known_points():
    assert ss.aqi_to_ugm3(0) == 0.0
    assert ss.aqi_to_ugm3(50) == 12.0 and ss.aqi_to_ugm3(100) == 35.4
    assert ss.aqi_to_ugm3(150) == 55.4
    assert ss.aqi_to_ugm3(50, "2024") == 9.0
    assert ss.aqi_to_ugm3(None) is None
    assert ss.aqi_to_ugm3(63) == pytest.approx(17.8, abs=0.1)         # the real sample reading
    assert ss.aqi_to_ugm3(63, "2024") < ss.aqi_to_ugm3(63)


def test_aqi_to_ugm3_never_decreases():
    values = [ss.aqi_to_ugm3(a) for a in range(0, 500)]
    assert values == sorted(values)


def test_parse_the_real_sample():
    rec = ss.parse_feed(SAMPLE)
    assert rec["observed_at"] == "2026-12-06 04:00" and rec["aqi_pm25"] == 63
    assert "Chilanzar" in rec["station"] and rec["temp"] == 0.8 and rec["humidity"] == 96.5
    assert rec["fc_day"] == "2026-12-07" and rec["fc_aqi_pm25"] == 110      # forecast for the day after
    assert list(rec) == ss.LOG_COLUMNS


def test_parse_refuses_bad_answers():
    with pytest.raises(ValueError):
        ss.parse_feed({"status": "error", "data": "Invalid key"})
    no_pm = json.loads(json.dumps(SAMPLE))
    del no_pm["data"]["iaqi"]["pm25"]
    with pytest.raises(ValueError):
        ss.parse_feed(no_pm)


def test_log_never_duplicates_and_never_stores_the_token(tmp_path):
    path = tmp_path / "log.csv"
    rec = ss.parse_feed(SAMPLE)
    assert ss.append_reading(rec, path) is True
    assert ss.append_reading(rec, path) is False
    assert len(ss.read_log(path)) == 1
    assert "token" not in path.read_text().lower()


def test_collect_survives_a_failed_request(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("AQICN request failed: ConnectionError")
    monkeypatch.setattr(ss, "fetch", boom)
    assert ss.collect(tmp_path / "x.csv", token="secret").startswith("skipped")
    assert not (tmp_path / "x.csv").exists()


def test_request_error_hides_the_token(monkeypatch):
    import requests
    def boom(*a, **k):
        raise requests.ConnectionError("failed for url ...?token=SECRET123")
    monkeypatch.setattr(requests, "get", boom)
    with pytest.raises(RuntimeError) as e:
        ss.fetch("SECRET123")
    assert "SECRET123" not in str(e.value)


def test_compare_same_hour_and_agreement():
    log = pd.DataFrame({"observed_at": pd.to_datetime(["2026-12-06 04:00", "2026-12-06 05:00", "2026-12-06 06:00"]),
                        "aqi_pm25": [50, 100, 150]})              # 12.0, 35.4, 55.4 ug/m3
    hourly = pd.DataFrame({"time": pd.to_datetime(["2026-12-06 04:00", "2026-12-06 05:00", "2026-12-06 06:00"]),
                           "pm2_5": [10.0, 40.0, 20.0]})
    r = compare_sources.compare(log, hourly, threshold=25)
    assert r["n"] == 3 and r["mae"] == pytest.approx((2.0 + 4.6 + 35.4) / 3)
    assert r["agree_share"] == pytest.approx(2 / 3)               # the third hour disagrees
    assert compare_sources.compare(log.iloc[0:0], hourly)["n"] == 0
