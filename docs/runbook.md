# Runbook: what to do when something is wrong

Live page: https://smog-tashkent-b7k2.fly.dev/  ·  Health: `/health` (Fly) · Job status: `/status` (uptime monitor)  ·  Logs: `fly logs` (run in the project folder)

| Symptom | Likely cause | What to do |
|---|---|---|
| No post by 21:00 Tashkent | Open-Meteo down, or the app restarted | `fly status`, `fly logs`. The job retries every 30 min until 23:30. If still nothing, the page shows "Days we posted no forecast". Post a short manual note in the channel. |
| Page does not open | Machine stopped or crashed | `fly status`; `fly machine restart <id>`. Data is on the volume and survives. |
| Two posts for one day | Should not happen (`posted_at` guard) | `fly ssh console`, check the `predictions` table, tell A. Delete the extra message in Telegram. |
| Telegram 401 / 403 in logs | Token revoked, or bot not admin of the channel | Check the bot is admin. New token from @BotFather, then `fly secrets set TELEGRAM_BOT_TOKEN=...` (type it yourself, never paste it in chat). |
| Token leaked (chat, log, git) | Human error | `/revoke` in @BotFather, set the new token as a Fly secret, remove it from wherever it leaked. |
| Bad new model | Release mistake | `fly secrets set MODEL_VERSION=v0` brings back the previous model in one step. See `docs/deployment.md` for full rollback. |
| Weird forecast values | Bad input data | `input_checks.py` refuses impossible values and the bot says "no forecast". Check the hourly data for that day. |

Backup (weekly): `python backup_db.py` in the project folder saves `backups/smog-<date>.db`.

## Uptime monitor (UptimeRobot, free)
Two different questions need two different URLs:
- `/health` answers "is the process alive?". Fly uses it. Never point a monitor that can restart or hide the site at anything stricter.
- `/status` answers "did the jobs do their work?". It returns 503 with the reason when, after 21:00, tomorrow's forecast is missing or not posted, or when, after 10:00, forecasts older than 2 days still have no real value. **Point UptimeRobot (HTTP keyword monitor, 5 minutes) at `https://smog-tashkent-b7k2.fly.dev/status`, keyword `ok`**, and switch on e-mail alerts.
- A 503 from `/status` right after a deploy at 20:30 is not possible: the grace time is until 21:00.

## Known limits of the posting guarantee
- **Rare second message.** The post is marked as sent only after Telegram says yes. If the process dies in the few milliseconds between Telegram's yes and the database write, the next run posts the same forecast again. This cannot be removed completely without Telegram idempotency keys; delete the extra message by hand.
- **"No forecast" followed by a forecast.** If the data were missing at 20:15 and came back at 20:45, the channel shows the honest "no forecast" message and then the real one. We prefer that to silence.

## Second source says "skipped"
- `skipped: AQICN_TOKEN is not set`: run `fly secrets set AQICN_TOKEN=...` (you type the token; it restarts the machine).
- `skipped: AQICN request failed: ...`: AQICN is down or slow. Nothing to do; the forecast does not depend on it.
- `skipped: this station reports no PM2.5`: AQICN changed the station. Tell A.
