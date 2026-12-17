"""[B] Input check: refuse to forecast from impossible numbers.

If the API sends garbage (humidity 300 %, PM2.5 of -5), a forecast would still be produced and
posted as if it were fine. Better to say "no forecast" honestly. The limits are physical, wide
on purpose: they catch broken data, not unusual weather.
"""
import pandas as pd

import config

LIMITS = {                       # column: (min, max)
    "pm25_today": (0, 1000), "pm25_max_today": (0, 1500), "pm25_last3h": (0, 1500),
    "temp_today": (-45, 60), "humidity_today": (0, 100), "wind_today": (0, 80),
    "pressure_today": (800, 1100), "precip_today": (0, 400),
}


def check_row(row, limits=None) -> list:
    """Return a list of problems (empty list = the row is fine). `row` is a dict or Series."""
    limits = limits or LIMITS
    problems = []
    for col, (lo, hi) in limits.items():
        if col not in row:
            continue
        value = row[col]
        if value is None or pd.isna(value):
            continue                                  # missing values are handled by the model's own rules
        if not (lo <= float(value) <= hi):
            problems.append(f"{col}={value} is outside {lo}..{hi}")
    return problems


# Stale or stuck data (week 15). A broken feed can repeat the last value or stop updating while
# every number still looks plausible, so the range check above would let it through.
# Measured on Open-Meteo PM2.5 for Tashkent, 2023-01-01 to 2026-12-16 (1446 days): the longest run
# of identical hourly values before 20:00 was 4 hours, and the last hour with data was always 19:00.
STUCK_HOURS = 6                  # this many identical PM2.5 hours in a row = the feed is stuck
FRESH_HOURS = 3                  # the newest PM2.5 hour before the cutoff must be at most this old


def check_hourly(hourly, day, cutoff_hour=None, stuck_hours=STUCK_HOURS, fresh_hours=FRESH_HOURS) -> list:
    """Problems with today's hourly PM2.5 before the cutoff (empty list = fine).

    hourly: data_sources.fetch_hourly() table (columns time, pm2_5); day: the evening's date."""
    cutoff = config.CUTOFF_HOUR if cutoff_hour is None else cutoff_hour
    if hourly is None or len(hourly) == 0:
        return ["no hourly data"]
    t = pd.to_datetime(hourly["time"])
    d = pd.Timestamp(day).normalize()
    today = hourly[(t >= d) & (t < d + pd.Timedelta(hours=cutoff))].copy()
    today["time"] = pd.to_datetime(today["time"])
    pm = today.dropna(subset=["pm2_5"]).sort_values("time")
    if pm.empty:
        return [f"no PM2.5 hours before {cutoff}:00"]
    problems = []
    newest = int(pm["time"].iloc[-1].hour)
    if newest < cutoff - fresh_hours:
        problems.append(f"the newest PM2.5 hour is {newest}:00, the data looks stale")
    values = pm["pm2_5"].round(3).tolist()
    run = best = 1
    for a, b in zip(values, values[1:]):
        run = run + 1 if a == b else 1
        best = max(best, run)
    if best >= stuck_hours:
        problems.append(f"PM2.5 stayed at the same value for {best} hours, the feed looks stuck")
    return problems
