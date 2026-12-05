# Swap-and-break report (week 14 lab)

The attacking pair fills the first four columns; we (the owners) fill the last.

| # | Input we tried | Expected answer | Model's answer | Why we think it failed | Owners' response |
|---|---|---|---|---|---|
| 1 | | | | | |

## Before the lab: what we expect to hold up
- Impossible numbers (humidity 400%, negative PM2.5): `input_checks.py` refuses them and the bot posts "no forecast".
- API down or missing hours: no crash; retries every 30 minutes until 23:30, then a "no forecast" notice.
- Restart or second deploy after posting: no second message (`posted_at`).
- Possible weak points to be honest about: a stuck-but-plausible API value, a one-day time shift, a very rare spike.

## Our own attack before the lab (2026-12-05)
The service has no user input: the only doors are the public page and its JSON/health endpoints, so we attacked those with a script (about 18 requests, plus 100 quick page loads) and fed the page a broken database row. Failures we found and fixed in the same pull request:

| # | Input we tried | Expected | What happened | Fix |
|---|---|---|---|---|
| 1 | `GET /?utm_source=telegram` (a shared link with a tracking parameter) | the page | 404 | the query string is now ignored |
| 2 | `HEAD /` (uptime monitors use it) | 200 without body | 501 | `do_HEAD` added |
| 3 | A forecast row saved with no number (NaN) | page still opens | page crashed (500) | rows without a number are not shown as the latest forecast |
| 4 | `GET /api/latest/../../etc/passwd`, `/healthz` | 404 | answered like `/api/latest` and `/health` (harmless, but sloppy) | paths must match exactly |
| 5 | Any 404 or 501 page | no software details | the Server header named Python and its version | header shortened to `smog-alert` |

Held up without changes: path traversal (`/../app.py`, `/%2e%2e/app.py`, `/.env`, `/data/smog.db` all 404), a 5000-character URL, POST/PUT/DELETE/OPTIONS (501, no change to data), 100 rapid page loads (all 200 in about half a second).

Still open (honest limits): a plausible but stale value from Open-Meteo (the check only refuses impossible numbers and does not compare the last data day with today), and no rate limiting on the public page (the host is small; the page is cheap). Added after review: a 15 s time-out per connection (silent clients cannot hold threads), security headers (CSP, nosniff, no framing) and a `/status` check that turns "the evening job did not post" into an alert.
