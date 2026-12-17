# Changelog

## Unreleased
- Week 14: ensembles (AdaBoost, bagging, random forest, gradient boosting) and a winter-by-year check. None beats v1 clearly, so no v2.

## v1 (2026-12-12)
- Model v1: linear regression for the number, balanced logistic regression for the unhealthy-day flag (alarm at probability 0.4). Test set opened once: MAE 5.52 (persistence 6.01), flag recall 0.78, precision 0.81.
- Telegram post shows "Chance of an unhealthy day: N%"; the page shows the model version.

## Before v1
- Second data source (AQICN station): the scheduler logs one reading per hour to `/data/aqicn_log.csv`. It is an optional extra: any failure (no token, API down) is shown on the page and never touches the forecast.
- Backup now takes a consistent snapshot on the server (`snapshot_db.py`, SQLite backup API) instead of copying a database file that may be half in the WAL file, checks it, and also downloads the AQICN log.
- Public page: the rule "tomorrow = today" is now computed from the value the service saw when it forecast (stored in `input_json`), so it is compared with the model on identical information. "Typical error" added to the page and, from 5 checked days, to the Telegram message.
- `/status` endpoint for uptime monitors (503 if the evening post or the real values are missing); `/health` stays a plain liveness check for Fly.
- Server hardening: connection time-out, security headers, cache rules, favicon; library version ranges; smaller Docker image.
- Week 11 service: evening and next-day jobs, Telegram posting with retries, public page with accuracy and status, Docker + Fly.io deploy.
- Model v0 = persistence baseline ("tomorrow = today"). Unhealthy threshold 25 µg/m³.

## Model versions
| Version | What it is | Status |
|---|---|---|
| v0 | persistence baseline | served 2026-11-29 to 2026-12-11, kept for rollback |
| v1 | linear regression + logistic flag (cutoff 0.4) | live since 2026-12-12, tag `v1` |
