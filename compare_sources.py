"""compare_sources.py  [A]  Open-Meteo (model) against AQICN (real station): do they agree?

    python compare_sources.py                 # uses data/aqicn_log.csv, downloads Open-Meteo for the same days
    python compare_sources.py --table 2024    # convert AQICN with the 2024 EPA table instead

For every logged AQICN reading we take the Open-Meteo value of the SAME hour and compare:
  * MAE and average difference (Open-Meteo minus AQICN), in ug/m3
  * correlation
  * how often both say "unhealthy" (>= threshold) or both say "healthy"
Also: how good is AQICN's own forecast for tomorrow, next to ours? (needs a few days of log)
Needs a few days of logged readings first (the free AQICN API has no history).
"""
import argparse

import numpy as np
import pandas as pd

import config
import second_source


def compare(log, hourly, threshold=None, table="2013"):
    """log: second_source.read_log(); hourly: data_sources.fetch_hourly() table (time, pm2_5)."""
    thr = config.UNHEALTHY_THRESHOLD if threshold is None else float(threshold)
    if log.empty:
        return {"n": 0}
    a = log[["observed_at", "aqi_pm25"]].copy()
    a["aqicn"] = a["aqi_pm25"].map(lambda x: second_source.aqi_to_ugm3(x, table))
    a["time"] = pd.to_datetime(a["observed_at"]).dt.floor("h")
    o = hourly[["time", "pm2_5"]].copy()
    o["time"] = pd.to_datetime(o["time"]).dt.floor("h")
    m = a.merge(o, on="time").dropna(subset=["aqicn", "pm2_5"])
    if m.empty:
        return {"n": 0}
    diff = m["pm2_5"] - m["aqicn"]
    both_bad = ((m["pm2_5"] >= thr) & (m["aqicn"] >= thr)).sum()
    both_ok = ((m["pm2_5"] < thr) & (m["aqicn"] < thr)).sum()
    return {"n": int(len(m)), "table": table, "mae": float(diff.abs().mean()), "bias": float(diff.mean()),
            "corr": float(np.corrcoef(m["pm2_5"], m["aqicn"])[0, 1]) if len(m) > 2 else None,
            "agree_share": float((both_bad + both_ok) / len(m)), "threshold": thr}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", choices=list(second_source.BREAKPOINTS), default="2013")
    ap.add_argument("--threshold", type=float, default=None)
    a = ap.parse_args()
    import data_sources
    log = second_source.read_log()
    if log.empty:
        raise SystemExit("data/aqicn_log.csv is empty. Run:  python second_source.py")
    start, end = pd.to_datetime(log["observed_at"]).min().date(), pd.to_datetime(log["observed_at"]).max().date()
    res = compare(log, data_sources.fetch_hourly(start, end), a.threshold, a.table)
    if not res["n"]:
        raise SystemExit("No hour in common yet.")
    print(f"{res['n']} hours compared (AQICN converted with the {res['table']} table)")
    print(f"MAE {res['mae']:.1f} ug/m3; Open-Meteo minus AQICN on average {res['bias']:+.1f}")
    corr = "n/a (need more readings)" if res["corr"] is None else f"{res['corr']:.2f}"
    print(f"Correlation {corr}; both say the same (healthy/unhealthy at {res['threshold']:g}) in {res['agree_share']:.0%} of hours")


if __name__ == "__main__":
    main()
