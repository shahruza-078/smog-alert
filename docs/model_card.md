# Model card: v0 (one page per release)

Status: v0 is the baseline served since week 11. Copy this file to a new section for v1 on release day.

## What the model predicts, and for whom
Tomorrow's daily mean PM2.5 (µg/m³) in Tashkent and a flag "unhealthy day" (forecast at or above 25 µg/m³). For a school director who decides the evening before whether PE lessons move indoors, and for anyone who subscribes to the channel. Missing a bad day matters more than a false alarm.

## Training data
- Source: Open-Meteo air-quality and weather APIs, hourly, grouped into daily rows. PM2.5 is modelled for the grid cell around Tashkent, not measured by a ground sensor.
- Rows and date range: [A: fill from `data/` after `python train.py`; history starts 2023-01-01 or later if the API allows].
- Split by date, test period locked in `split_config.json` (2026-09-25 to 2026-11-23, 7-day gap). The test set is used once, at release.

## Offline results (cross-validation on training data)
| Model | MAE (µg/m³) | Recall | Precision |
|---|---|---|---|
| Dummy (median) | 6.17 | 0.00 | n/a |
| Persistence (v0) | 4.42 | 0.52 | 0.62 |
| Linear regression | 3.64 | 0.64 | 0.66 |

Test-set score: [A: computed once by `release_eval.py` on release day; for v0 not computed].

## Known weaknesses (from error analysis)
- Persistence cannot see sudden changes: after a calm day it forecasts calm, after a smoggy day it forecasts smog.
- Winter live error is much larger than the offline average (see the monitoring report).
- [A: add the main causes from the error worksheet, week 13.]

## What the service logs and who can see it
Each forecast is logged with time, anonymised input summary, forecast, confidence, model version, and later the real value. Only air-quality and weather numbers are stored. Nothing about channel subscribers is collected (Telegram does not reveal who reads the channel). The accuracy numbers are public on the live page; the database itself is private.
