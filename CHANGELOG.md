# Changelog

## Unreleased
- Public page: the rule "tomorrow = today" is now computed from the value the service saw when it forecast (stored in `input_json`), so it is compared with the model on identical information. "Typical error" added to the page and, from 5 checked days, to the Telegram message.
- `/status` endpoint for uptime monitors (503 if the evening post or the real values are missing); `/health` stays a plain liveness check for Fly.
- Server hardening: connection time-out, security headers, cache rules, favicon; library version ranges; smaller Docker image.
- Week 11 service: evening and next-day jobs, Telegram posting with retries, public page with accuracy and status, Docker + Fly.io deploy.
- Model v0 = persistence baseline ("tomorrow = today"). Unhealthy threshold 25 µg/m³.
- Planned: model v1 (week 13), tagged `v1` on release day and never changed after.

## Model versions
| Version | What it is | Status |
|---|---|---|
| v0 | persistence baseline | live |
| v1 | trained model from A | planned, week 13 |
