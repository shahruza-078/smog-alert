"""second_source.py  [A]  Second data source: AQICN / WAQI (real ground station, not a model).

    python second_source.py            # fetch one reading now and append it to data/aqicn_log.csv

Why: Open-Meteo PM2.5 is MODELLED data for a grid cell. AQICN gives the reading of a real
station (Tashkent Chilanzar, Uzhydromet). We compare the two (compare_sources.py).

What the free API gives
  * the CURRENT reading (updated about hourly) and a 9-day forecast. NO history.
    So history only exists from the day we start logging. Log it every hour if you can.
  * PM2.5 comes as an AQI NUMBER (US scale), not ug/m3. aqi_to_ugm3() converts it.

The token is read from the environment variable AQICN_TOKEN (or from the local .env file).
It is never written to the log, never printed, never part of an error message.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import config

URL = "https://api.waqi.info/feed/{city}/"
CITY = "tashkent"
LOG_PATH = Path(os.environ.get("AQICN_LOG_PATH", config.ROOT / "data" / "aqicn_log.csv"))
LOG_COLUMNS = ["observed_at", "station", "aqi_pm25", "pm25_ugm3", "aqi_pm10", "temp", "humidity",
               "wind", "pressure", "fc_day", "fc_aqi_pm25", "fc_ugm3"]

# PM2.5 breakpoints. "2013" is the table AQICN documents (Good up to 12.0). The US EPA changed
# its table in 2024 (Good up to 9.0). We do not know which one WAQI uses now, so compare_sources.py
# can try both. Default = the table AQICN documents.
BREAKPOINTS = {
    "2013": [(0, 50, 0.0, 12.0), (51, 100, 12.1, 35.4), (101, 150, 35.5, 55.4), (151, 200, 55.5, 150.4),
             (201, 300, 150.5, 250.4), (301, 400, 250.5, 350.4), (401, 500, 350.5, 500.0)],
    "2024": [(0, 50, 0.0, 9.0), (51, 100, 9.1, 35.4), (101, 150, 35.5, 55.4), (151, 200, 55.5, 125.4),
             (201, 300, 125.5, 225.4), (301, 500, 225.5, 325.4)],
}


def aqi_to_ugm3(aqi, table="2013"):
    """Convert a PM2.5 AQI number to ug/m3 (straight line inside each band)."""
    if aqi is None or (isinstance(aqi, float) and np.isnan(aqi)):
        return None
    for lo_i, hi_i, lo_c, hi_c in BREAKPOINTS[table]:
        if aqi <= hi_i:
            return round(lo_c + (max(aqi, lo_i) - lo_i) / (hi_i - lo_i) * (hi_c - lo_c), 2)
    return float(BREAKPOINTS[table][-1][3])


def _token():
    token = os.environ.get("AQICN_TOKEN")
    env_file = config.ROOT / ".env"
    if not token and env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("AQICN_TOKEN="):
                token = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not token:
        sys.exit("AQICN_TOKEN not found. Add the line AQICN_TOKEN=... to your .env file.")
    return token


def fetch(token, city=CITY, timeout=20):
    """Raw JSON from AQICN. Errors never contain the token."""
    try:
        r = requests.get(URL.format(city=city), params={"token": token}, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except requests.RequestException as e:
        raise RuntimeError(f"AQICN request failed: {type(e).__name__}") from None


def parse_feed(payload, table="2013"):
    """One flat record from the AQICN answer. Raises ValueError if the answer is unusable."""
    if payload.get("status") != "ok":
        raise ValueError(f"AQICN status is {payload.get('status')!r}")
    d = payload["data"]
    iaqi = d.get("iaqi", {})
    if "pm25" not in iaqi:
        raise ValueError("this station reports no PM2.5")
    observed = pd.Timestamp(d["time"]["iso"])
    observed_local = observed.tz_convert(config.TIMEZONE).tz_localize(None)
    v = lambda k: iaqi.get(k, {}).get("v")
    aqi = float(iaqi["pm25"]["v"])

    fc_day = fc_aqi = None                                   # forecast for the day AFTER the reading
    target = (observed_local.normalize() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    for item in d.get("forecast", {}).get("daily", {}).get("pm25", []):
        if item["day"] == target:
            fc_day, fc_aqi = target, float(item["avg"])
    return {"observed_at": observed_local.strftime("%Y-%m-%d %H:%M"),
            "station": d.get("city", {}).get("name"),
            "aqi_pm25": aqi, "pm25_ugm3": aqi_to_ugm3(aqi, table), "aqi_pm10": v("pm10"),
            "temp": v("t"), "humidity": v("h"), "wind": v("w"), "pressure": v("p"),
            "fc_day": fc_day, "fc_aqi_pm25": fc_aqi,
            "fc_ugm3": None if fc_aqi is None else aqi_to_ugm3(fc_aqi, table)}


def append_reading(rec, path=None):
    """Add one row. Returns False (and writes nothing) if this observation time is already logged."""
    path = Path(path or LOG_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = pd.DataFrame([rec], columns=LOG_COLUMNS)
    if path.exists():
        old = pd.read_csv(path, dtype={"observed_at": str})
        if rec["observed_at"] in set(old["observed_at"]):
            return False
        row.to_csv(path, mode="a", header=False, index=False)
    else:
        row.to_csv(path, index=False)
    return True


def collect(path=None, token=None):
    """One fetch + log. For B's scheduler: never raises, returns a short status string."""
    try:
        rec = parse_feed(fetch(token or _token()))
        return "logged" if append_reading(rec, path) else "already logged"
    except (RuntimeError, ValueError, KeyError) as e:
        return f"skipped: {e}"


def read_log(path=None):
    path = Path(path or LOG_PATH)
    if not path.exists():
        return pd.DataFrame(columns=LOG_COLUMNS)
    df = pd.read_csv(path)
    df["observed_at"] = pd.to_datetime(df["observed_at"])
    return df


if __name__ == "__main__":
    status = collect()
    n = len(read_log())
    print(f"{status}. {n} readings in {LOG_PATH}")
