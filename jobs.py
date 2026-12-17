"""[B] The two scheduled jobs. Both are safe to run twice and to restart at any point.

    python jobs.py evening     # forecast for tomorrow -> log -> post to the channel
    python jobs.py nextday     # fill in real values for yesterday's forecasts

How a forecast is never posted twice: the log has one row per (target_date, model_version),
and `posted_at` is set only after Telegram accepted the message. A rerun sees the row, sees
posted_at, and does nothing. If sending failed, posted_at stays empty and a rerun sends it.
"""
import logging
import os
import sys

import pandas as pd

import config
import data_sources
import db
import input_checks
import telegram_client

log = logging.getLogger(__name__)
LOOKBACK_DAYS = 14   # recent days re-downloaded on every run (also picks up data revisions)


def _today(now=None) -> pd.Timestamp:
    now = now if now is not None else pd.Timestamp.now(tz=config.TIMEZONE).tz_localize(None)
    return pd.Timestamp(now).normalize()


# ----------------------------------------------------------------------------- messages
MIN_DAYS_FOR_TYPICAL_ERROR = 5


def typical_error(min_days=MIN_DAYS_FOR_TYPICAL_ERROR):
    """Average absolute error (ug/m3) of the forecasts whose real value is known, or None while
    there are fewer than `min_days` of them (a number from 2 days would only look precise)."""
    done = db.get_predictions(status="ok", labeled=True)
    done = done[done["prediction"].notna()]
    if len(done) < min_days:
        return None
    return float((done["prediction"] - done["label"]).abs().mean())


def format_forecast(rec: dict, typical=None) -> str:
    day = pd.Timestamp(rec["target_date"]).strftime("%a %d %b %Y")
    threshold = config.UNHEALTHY_THRESHOLD
    lines = [f"PM2.5 forecast for Tashkent, {day}",
             f"Expected daily mean: {rec['pred_pm25']:.0f} \u00b5g/m\u00b3"]
    if rec.get("prob_unhealthy") is not None:
        lines.append(f"Chance of an unhealthy day: {rec['prob_unhealthy']:.0%}")
    if rec.get("is_unhealthy"):
        lines.append(f"\u26a0\ufe0f UNHEALTHY day likely (daily mean of {threshold:.0f} \u00b5g/m\u00b3 or more). "
                     "Consider moving outdoor lessons indoors.")
    else:
        lines.append(f"\u2705 Below the warning level ({threshold:.0f} \u00b5g/m\u00b3).")
    if typical is not None:
        lines.append(f"Typical error so far: about \u00b1{typical:.0f} \u00b5g/m\u00b3. Treat it as a guide, not a measurement.")
    lines.append(f"Model {rec.get('model_version', '?')}. Data: Open-Meteo.")
    return "\n".join(lines)


def format_no_forecast(rec: dict) -> str:
    day = pd.Timestamp(rec["target_date"]).strftime("%a %d %b %Y")
    return (f"No PM2.5 forecast for {day}: {rec.get('reason') or 'not enough recent data'}.\n"
            "Please do not rely on this channel for tomorrow.")


# ----------------------------------------------------------------------------- jobs
class InputProblem(ValueError):
    """The data arrived but failed input_checks (impossible, stuck or stale values)."""


def evening_job(now=None, *, fetch=data_sources.fetch_hourly, to_daily=data_sources.hourly_to_daily,
                predict_fn=None, send=telegram_client.send_or_dry_run) -> dict:
    """Update the data, forecast tomorrow, log it, post it. Returns a short summary dict."""
    today = _today(now)
    target = today + pd.Timedelta(days=1)

    # The model was trained on hours before CUTOFF_HOUR. Running earlier would mean a
    # different input than in training (training-serving skew), so we refuse.
    current = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz=config.TIMEZONE)
    if current.hour < config.CUTOFF_HOUR:
        return {"status": "too_early", "target_date": str(target)[:10]}

    try:
        hourly = fetch(today - pd.Timedelta(days=LOOKBACK_DAYS), today)
        db.upsert_daily(to_daily(hourly))
        window = db.get_daily(today - pd.Timedelta(days=LOOKBACK_DAYS), today)
        problems = input_checks.check_hourly(hourly, today)
        if len(window):
            problems += input_checks.check_row(window.iloc[-1])
        if problems:
            raise InputProblem("; ".join(problems))
        if predict_fn is None:                      # imported here: predict.py is written by A
            import predict
            bundle = predict.load_model(os.getenv("MODEL_VERSION") or None)
            predict_fn = lambda daily: predict.predict_tomorrow(daily, bundle)
        rec = dict(predict_fn(window))
    except InputProblem as exc:                     # data arrived but looks broken, stuck or stale
        log.error("evening job refused the input: %s", exc)
        rec = {"status": "no_forecast", "model_version": "none",
               "reason": "the latest air-quality data looked broken or out of date"}
    except Exception as exc:                        # API down, model missing, ...
        log.error("evening job could not make a forecast: %s", type(exc).__name__)
        rec = {"status": "no_forecast", "model_version": "none",
               "reason": "the data or the model was not available"}
    rec.setdefault("target_date", target)

    db.log_prediction(rec)
    version = rec.get("model_version") or "none"
    row = db.get_predictions(target_date=rec["target_date"], model_version=version).iloc[0]
    if pd.notna(row["posted_at"]):
        return {"status": "already_posted", "target_date": str(rec["target_date"])[:10]}

    stored = row.to_dict()
    text = (format_forecast(rec, typical_error()) if stored["status"] == "ok" else format_no_forecast(rec))
    sent = send(text)
    if sent is None:                                # DRY_RUN: logged, not posted, posted_at stays empty
        return {"status": "dry_run", "forecast": stored["status"], "target_date": str(rec["target_date"])[:10]}
    if sent:
        db.mark_posted(rec["target_date"], version)
        return {"status": "posted", "forecast": stored["status"], "target_date": str(rec["target_date"])[:10]}
    return {"status": "send_failed", "target_date": str(rec["target_date"])[:10]}


def nextday_job(now=None, *, fetch=data_sources.fetch_hourly, to_daily=data_sources.hourly_to_daily) -> int:
    """Write the real value into every forecast whose day is now complete. Returns how many rows."""
    today = _today(now)
    try:
        hourly = fetch(today - pd.Timedelta(days=LOOKBACK_DAYS), today)
        db.upsert_daily(to_daily(hourly))
    except Exception as exc:
        log.error("nextday job could not download data: %s", type(exc).__name__)
        return 0

    daily = db.get_daily(today - pd.Timedelta(days=LOOKBACK_DAYS), today)
    complete = daily[(daily["target_ok"] == 1) & daily["pm25_full"].notna()]
    actual = dict(zip(complete["date"], complete["pm25_full"]))

    filled = 0
    waiting = db.get_predictions(labeled=False, end=today - pd.Timedelta(days=1))
    for day in waiting["target_date"].unique():
        value = actual.get(pd.Timestamp(day))
        if value is not None:
            filled += db.fill_label(day, value)
    return filled


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    job = sys.argv[1] if len(sys.argv) > 1 else ""
    if job == "evening":
        print(evening_job())
    elif job == "nextday":
        print(nextday_job())
    else:
        sys.exit("usage: python jobs.py evening | nextday")
