"""[B] The service that runs on the server: one process, two jobs.

  * a tiny web server: "/" public page (latest forecast, accuracy, what we log), "/health" for Fly, "/status" for an uptime monitor, "/api/latest" JSON
  * a scheduler thread: evening forecast after 20:15 Tashkent time (retry every 30 min until 23:30),
    next-day labels after 07:05.

Everything is safe to restart at any moment: the database (on the persistent volume) remembers
what was already posted, so a restart never posts twice and never loses a forecast.
"""
import html
import json
import logging
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import pandas as pd

import config
import db
import jobs

log = logging.getLogger("app")
STATE = {"last_evening": None, "last_nextday": None, "last_second_source": None}      # what the scheduler did last (for the page)
EVENING_FROM, EVENING_UNTIL = (20, 15), (23, 30)
NEXTDAY_FROM = (7, 5)
RETRY_SECONDS = 30 * 60
SECOND_SOURCE_SECONDS = 60 * 60      # AQICN station reading: once an hour (the free API has no history)


def _now() -> pd.Timestamp:
    return pd.Timestamp.now(tz=config.TIMEZONE).tz_localize(None)


# ----------------------------------------------------------------------------- accuracy
def accuracy() -> dict:
    """Honest numbers computed only from forecasts whose real value is already known."""
    df = db.get_predictions(status="ok", labeled=True)
    if df.empty:
        return {"n": 0}
    err = (df["prediction"] - df["label"]).abs()
    out = {"n": int(len(df)), "mae": float(err.mean())}
    threshold = config.UNHEALTHY_THRESHOLD
    actual_bad = df["label"] >= threshold
    out["bad_days"] = int(actual_bad.sum())
    out["caught"] = int((actual_bad & (df["is_unhealthy"] == 1)).sum())
    out["false_alarms"] = int((~actual_bad & (df["is_unhealthy"] == 1)).sum())
    # Smart baseline "tomorrow = today". It uses the "today" value the service SAW when it made
    # the forecast (stored in input_json), not a later, revised download, so the rule and our
    # model are compared on exactly the same information. Older rows without it fall back to
    # the daily table.
    daily = db.get_daily()
    fallback = dict(zip(daily["date"], daily["pm25_today"])) if "pm25_today" in daily.columns else {}
    base = []
    for _, r in df.iterrows():
        seen = _seen_today(r.get("input"))
        if seen is None:
            seen = fallback.get(pd.Timestamp(r["target_date"]) - pd.Timedelta(days=1))
        if seen is not None and pd.notna(seen):
            base.append(abs(float(seen) - float(r["label"])))
    if base:
        out["baseline_mae"] = float(sum(base) / len(base))
    return out


def _seen_today(input_json):
    """pm25_today stored with the forecast (column `input`), or None if it is missing or unreadable."""
    try:
        value = json.loads(input_json)["pm25_today"] if isinstance(input_json, str) else None
        return None if value is None else float(value)
    except (ValueError, KeyError, TypeError):
        return None


# ----------------------------------------------------------------------------- page
def _typical_line() -> str:
    typical = jobs.typical_error()
    if typical is None:
        return "<p class='meta'>Too few checked days to state a typical error yet.</p>"
    return (f"<p class='meta'>Typical error so far: about &plusmn;{typical:.0f} &micro;g/m&sup3;. "
            "A forecast near the warning level can land on either side.</p>")


def _alarm_cutoff(version):
    """The probability from which the model raises the warning (model_vN.json), or None."""
    try:
        meta = json.loads((config.ROOT / "models" / f"model_{version}.json").read_text(encoding="utf-8"))
        cut = meta.get("decision_probability_threshold")
        return None if cut is None else float(cut)
    except (OSError, ValueError, TypeError):
        return None


def _chance_line(r) -> str:
    chance = _chance(r)
    if chance is None:
        return ""
    cut = _alarm_cutoff(str(r["model_version"]))
    why = (f" The warning is given from {cut:.0%}, because a missed smoggy day costs more than a lesson "
           "moved indoors." if cut is not None else "")
    return (f"<p class='meta'>Chance of an unhealthy day (daily mean of {config.UNHEALTHY_THRESHOLD:.0f} "
            f"&micro;g/m&sup3; or more): <b>{chance:.0%}</b>.{why}</p>")


def latest_json() -> dict:
    """Machine-readable copy of the newest posted forecast (public numbers only)."""
    preds = db.get_predictions()
    ok = preds[(preds["status"] == "ok") & preds["prediction"].notna()].sort_values(["target_date", "time"], ascending=False).head(1)
    if not len(ok):
        return {"forecast": None, "unhealthy_threshold": config.UNHEALTHY_THRESHOLD}
    r = ok.iloc[0]
    real = None if pd.isna(r["label"]) else float(r["label"])
    return {"forecast": {"target_date": str(r["target_date"]), "pm25": round(float(r["prediction"]), 1),
                         "unhealthy": bool(r["is_unhealthy"] == 1), "chance_unhealthy": _chance(r),
                         "model_version": str(r["model_version"]), "real_pm25": real},
            "unhealthy_threshold": config.UNHEALTHY_THRESHOLD, "unit": "ug/m3"}


def _chance(r):
    """Probability of an unhealthy day from the flag model (None for v0, which has no flag model)."""
    p = r.get("prob_unhealthy") if hasattr(r, "get") else None
    return None if p is None or pd.isna(p) else round(float(p), 2)


# ----------------------------------------------------------------------------- ground station
STATION_MIN_READINGS = 8          # a day needs this many hourly station readings to be compared


def station_check(days=14) -> dict:
    """Open-Meteo (modelled, what we forecast) against the AQICN ground station, day by day.

    Only for the page: the station is not used by the model. Days need STATION_MIN_READINGS
    readings and a complete Open-Meteo day. Never raises: no log or no overlap gives n=0."""
    try:
        import second_source
        log_df = second_source.read_log()
        if log_df.empty:
            return {"n": 0}
        st = log_df.dropna(subset=["pm25_ugm3"]).copy()
        st["date"] = pd.to_datetime(st["observed_at"]).dt.normalize()
        per_day = st.groupby("date")["pm25_ugm3"].agg(["mean", "count"])
        per_day = per_day[per_day["count"] >= STATION_MIN_READINGS]
        daily = db.get_daily()
        model = daily[daily["target_ok"] == 1].assign(date=lambda d: pd.to_datetime(d["date"])).set_index("date")["pm25_full"]
        both = per_day.join(model.rename("model"), how="inner").dropna().sort_index().tail(days)
        if both.empty:
            return {"n": 0}
        thr = config.UNHEALTHY_THRESHOLD
        agree = ((both["mean"] >= thr) == (both["model"] >= thr)).sum()
        return {"n": int(len(both)), "agree": int(agree), "bias": float((both["mean"] - both["model"]).mean()),
                "rows": [(d.strftime("%Y-%m-%d"), float(r["mean"]), float(r["model"]), int(r["count"]))
                         for d, r in both.iloc[::-1].iterrows()]}
    except Exception as exc:
        log.error("station check failed: %s", type(exc).__name__)
        return {"n": 0}


def chart_svg(rows: pd.DataFrame) -> str:
    """Forecast vs real value per day, with the warning level. Plain SVG, no scripts. '' if < 2 days."""
    d = rows[rows["status"] == "ok"].sort_values("target_date").drop_duplicates("target_date", keep="last").tail(14)
    if len(d) < 2:
        return ""
    w, h, left, right, top, bottom = 600, 220, 40, 10, 15, 30
    vals = list(d["prediction"].dropna()) + list(d["label"].dropna()) + [config.UNHEALTHY_THRESHOLD]
    ymax = max(vals) * 1.15
    n = len(d)

    def x(i):
        return left + (w - left - right) * i / (n - 1)

    def y(v):
        return top + (h - top - bottom) * (1 - v / ymax)

    def line(col, cls, dash=""):
        pts = [(x(i), y(v)) for i, v in enumerate(d[col]) if not pd.isna(v)]
        if not pts:
            return ""
        path = " ".join(f"{px:.1f},{py:.1f}" for px, py in pts)
        dots = "".join(f"<circle cx='{px:.1f}' cy='{py:.1f}' r='3.5' class='{cls}-f'/>" for px, py in pts)
        return f"<polyline points='{path}' fill='none' class='{cls}' stroke-width='2.5'{dash}/>{dots}"

    ty = y(config.UNHEALTHY_THRESHOLD)
    first, last = html.escape(str(d["target_date"].iloc[0])), html.escape(str(d["target_date"].iloc[-1]))
    return (f"<svg viewBox='0 0 {w} {h}' width='100%' role='img' aria-label='Forecast and real PM2.5 by day'>"
            f"<line x1='{left}' y1='{ty:.1f}' x2='{w - right}' y2='{ty:.1f}' class='c-th' "
            f"stroke-dasharray='5 4'/><text x='{left + 4}' y='{ty - 4:.1f}' font-size='11' class='c-th-t'>"
            f"warning level {config.UNHEALTHY_THRESHOLD:.0f}</text>"
            + line("prediction", "c-fc") + line("label", "c-real", " stroke-dasharray='2 3'")
            + f"<text x='{left}' y='{h - 10}' font-size='11'>{first}</text>"
            f"<text x='{w - right}' y='{h - 10}' font-size='11' text-anchor='end'>{last}</text>"
            f"<text x='4' y='{top + 8}' font-size='11'>&micro;g/m&sup3;</text></svg>"
            "<p class='legend'><span class='k-fc'>&#9632;</span> forecast &nbsp; "
            "<span class='k-real'>&#9632;</span> real value &nbsp; "
            "<span class='k-th'>- -</span> warning level</p>")


CSS = """
:root{--bg:#f6f8fa;--card:#fff;--text:#1f2328;--muted:#59636e;--line:#d8dee4;--ok:#1a7f37;--okbg:#dafbe1;
--bad:#cf222e;--badbg:#ffebe9;--blue:#0969da}
@media(prefers-color-scheme:dark){:root{--bg:#0d1117;--card:#161b22;--text:#e6edf3;--muted:#9198a1;--line:#30363d;
--ok:#3fb950;--okbg:#12261e;--bad:#ff7b72;--badbg:#2d1214;--blue:#58a6ff}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:16px/1.5 system-ui,-apple-system,'Segoe UI',Roboto,sans-serif}
main{max-width:44rem;margin:0 auto;padding:1.25rem 1rem 3rem}
.eyebrow{color:var(--muted);font-size:.85rem;letter-spacing:.06em;text-transform:uppercase;margin:0}
h1{font-size:1.6rem;margin:.1rem 0 1.2rem}
h2{font-size:1.05rem;margin:2rem 0 .6rem}
.card{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:1.25rem 1.4rem}
.hero.bad{background:var(--badbg);border-color:var(--bad)}
.hero.ok{background:var(--okbg);border-color:var(--ok)}
.hero .when{color:var(--muted);margin:0}
.big{font-size:3.6rem;font-weight:700;line-height:1.1;margin:.2rem 0}
.big small{font-size:1rem;font-weight:500;color:var(--muted);margin-left:.3rem}
.badge{display:inline-block;font-weight:600;padding:.15rem .7rem;border-radius:99px;color:#fff}
.hero.bad .badge{background:var(--bad)}.hero.ok .badge{background:var(--ok)}
.hero .advice{margin:.7rem 0 0}.hero .meta{color:var(--muted);font-size:.85rem;margin:.5rem 0 0}
.tiles{display:grid;grid-template-columns:repeat(3,1fr);gap:.7rem;margin:.6rem 0}
.tile{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:.8rem 1rem}
.tile b{display:block;font-size:1.6rem;line-height:1.2}.tile span{color:var(--muted);font-size:.8rem}
.note{color:var(--muted);font-size:.9rem;margin:.4rem 0 0}
table{width:100%;border-collapse:collapse;font-size:.92rem}
th,td{text-align:left;padding:.5rem .6rem;border-bottom:1px solid var(--line)}
th{color:var(--muted);font-weight:600;font-size:.8rem;text-transform:uppercase;letter-spacing:.04em}
tr:last-child td{border-bottom:0}
.tablewrap{overflow-x:auto}
.c-fc{stroke:var(--blue)}.c-fc-f{fill:var(--blue)}.c-real{stroke:var(--text)}.c-real-f{fill:var(--text)}
.c-th{stroke:var(--bad)}.c-th-t{fill:var(--bad)}svg text{fill:var(--muted)}svg text.c-th-t{fill:var(--bad)}
.legend{font-size:.85rem;color:var(--muted)}.k-fc{color:var(--blue)}.k-real{color:var(--text)}.k-th{color:var(--bad)}
dl{display:grid;grid-template-columns:auto 1fr;gap:.35rem 1rem;margin:0}dt{color:var(--muted)}dd{margin:0}
footer{color:var(--muted);font-size:.85rem;margin-top:2.2rem}
a{color:var(--blue)}
@media(max-width:30rem){.tiles{grid-template-columns:1fr}.big{font-size:3rem}}
"""


def render_page() -> str:
    e = html.escape
    preds = db.get_predictions()
    # show only what subscribers could have seen: real forecasts, and no-forecast notices that were posted.
    # Unposted no_forecast rows (rehearsals, or replaced later by a real forecast) are internal noise.
    shown = preds[(preds["status"] == "ok") | preds["posted_at"].notna()]
    rows = shown.sort_values(["target_date", "time"], ascending=False).head(14)
    latest = rows[(rows["status"] == "ok") & rows["prediction"].notna()].head(1)
    parts = ["<p class='eyebrow'>Tashkent &middot; air quality</p><h1>PM2.5 forecast</h1>"]
    if len(latest):
        r = latest.iloc[0]
        bad = r["is_unhealthy"] == 1
        advice = ("Consider moving outdoor lessons indoors." if bad
                  else f"Below the warning level of {config.UNHEALTHY_THRESHOLD:.0f} &micro;g/m&sup3;.")
        parts.append(
            f"<section class='card hero {'bad' if bad else 'ok'}'><p class='when'>Forecast for "
            f"<b>{e(str(r['target_date']))}</b></p>"
            f"<div class='big'>{r['prediction']:.0f}<small>&micro;g/m&sup3;</small></div>"
            f"<span class='badge'>{'Unhealthy day likely' if bad else 'Looks fine'}</span>"
            f"{_chance_line(r)}"
            f"<p class='advice'>{advice}</p>"
            f"{_typical_line()}"
            f"<p class='meta'>Warning level {config.UNHEALTHY_THRESHOLD:.0f} &micro;g/m&sup3; &middot; "
            f"model {e(str(r['model_version']))} &middot; data: Open-Meteo</p></section>")
    else:
        parts.append("<section class='card'><p>No forecast yet.</p></section>")

    acc = accuracy()
    parts.append("<h2>How accurate are we? (public)</h2>")
    if acc["n"] == 0:
        parts.append("<div class='card'><p>Not enough finished days yet.</p></div>")
    else:
        base = f"{acc['baseline_mae']:.1f}" if "baseline_mae" in acc else "&ndash;"
        parts.append(
            "<div class='tiles'>"
            f"<div class='tile'><b>{acc['mae']:.1f}</b><span>our average error, &micro;g/m&sup3;</span></div>"
            f"<div class='tile'><b>{base}</b><span>rule &ldquo;tomorrow = today&rdquo;</span></div>"
            f"<div class='tile'><b>{acc['caught']}/{acc['bad_days']}</b><span>unhealthy days caught</span></div></div>")
        line = f"<p class='note'>{acc['n']} forecasts checked. Average error: {acc['mae']:.1f} &micro;g/m&sup3;."
        if "baseline_mae" in acc:
            line += f" Simple rule &ldquo;tomorrow = today&rdquo;: {acc['baseline_mae']:.1f}."
        line += (f" Unhealthy days: {acc['bad_days']}, caught {acc['caught']}, "
                 f"false alarms {acc['false_alarms']}.</p>")
        parts.append(line)

    chart = chart_svg(shown)
    if chart:
        parts.append("<h2>Forecast and real value</h2><div class='card'>" + chart + "</div>")

    parts.append("<h2>Last forecasts</h2><div class='card tablewrap'><table><tr><th>day</th><th>forecast</th>"
                 "<th>real</th><th>status</th><th>model</th></tr>")
    for _, r in rows.iterrows():
        pred = "-" if pd.isna(r["prediction"]) else f"{r['prediction']:.0f}"
        real = "-" if pd.isna(r["label"]) else f"{r['label']:.0f}"
        parts.append(f"<tr><td>{e(str(r['target_date']))}</td><td>{pred}</td><td>{real}</td>"
                     f"<td>{e(str(r['status']))}</td><td>{e(str(r['model_version']))}</td></tr>")
    parts.append("</table></div>")

    sc = station_check()
    parts.append("<h2>Check against a ground station</h2><div class='card'>")
    if sc["n"] == 0:
        parts.append("<p style='margin:0'>Our numbers are modelled by Open-Meteo for the grid cell around Tashkent. "
                     "We log a real station (AQICN, Tashkent Chilanzar) every hour to check them; "
                     "the comparison appears once full days are collected.</p></div>")
    else:
        parts.append(f"<p style='margin-top:0'>Open-Meteo (what we forecast) against the real station AQICN "
                     f"Tashkent Chilanzar, last {sc['n']} day(s): both sides of the warning level agree on "
                     f"<b>{sc['agree']} of {sc['n']}</b> days; the station reads {sc['bias']:+.1f} &micro;g/m&sup3; "
                     "on average. One station is not a city average, so some difference is expected.</p>"
                     "<div class='tablewrap'><table><tr><th>day</th><th>station</th><th>Open-Meteo</th><th>readings</th></tr>")
        for day, station, model_value, count in sc["rows"]:
            parts.append(f"<tr><td>{day}</td><td>{station:.0f}</td><td>{model_value:.0f}</td><td>{count}</td></tr>")
        parts.append("</table></div></div>")

    parts.append("<h2>Service status</h2>")
    posted = preds[preds["posted_at"].notna()]
    labeled = preds[preds["label_time"].notna()]
    no_fc = posted[posted["status"] == "no_forecast"]
    none = "none yet"
    parts.append("<div class='card'><p style='margin:0'>"
                 f"Last post to the channel: {e(str(posted['posted_at'].max())) if len(posted) else none}.<br>"
                 f"Last forecast made: {e(str(preds['time'].max())) if len(preds) else none}.<br>"
                 f"Last real value filled in: {e(str(labeled['label_time'].max())) if len(labeled) else none}.<br>"
                 f"Days we posted &ldquo;no forecast&rdquo;: {len(no_fc)}.<br>"
                 f"Second data source (AQICN station), last attempt: {e(STATE['last_second_source'] or 'not run since the last restart')}."
                 "</p></div>")

    parts.append("<h2>What we store</h2><div class='card'><p style='margin:0'>This service stores only air-quality "
                 "and weather numbers, our forecasts and the real values. We do not collect or store anything about "
                 "channel subscribers. Telegram does not tell us who reads the channel. To stop floods of requests, "
                 "the server counts page loads per network address for one minute, in memory only; addresses are "
                 "never written to disk or logged.</p></div>")
    parts.append("<footer>Forecasts are not medical advice. PM2.5 is modelled data for the grid cell around "
                 "Tashkent, not a ground sensor. Channel: "
                 "<a href='https://t.me/tashkent_smog_alert'>t.me/tashkent_smog_alert</a> &middot; "
                 "<a href='/api/latest'>JSON</a></footer>")
    return ("<!doctype html><html lang=en><meta charset=utf-8>"
            "<meta name=viewport content='width=device-width,initial-scale=1'>"
            "<meta name=color-scheme content='light dark'>"
            "<title>Tashkent PM2.5 forecast</title>"
            "<meta name=description content='Daily PM2.5 forecast for Tashkent with a public accuracy record'>"
            "<link rel=icon href=\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E"
            "%3Ccircle cx='8' cy='8' r='7' fill='%230969DA'/%3E%3C/svg%3E\"><style>" + CSS + "</style><body><main>" + "".join(parts)
            + "</main></body></html>")


# ----------------------------------------------------------------------------- rate limit
class RateLimiter:
    """At most `limit` requests per `window` seconds per network address. Memory only, nothing logged.

    Fly's proxy puts the visitor's address in the Fly-Client-IP header; locally the socket address
    is used. /health is never limited (Fly's own checks must always get through)."""

    def __init__(self, limit=120, window=60.0, max_keys=10000, clock=time.monotonic):
        self.limit, self.window, self.max_keys, self.clock = limit, window, max_keys, clock
        self.hits = {}
        self.lock = threading.Lock()

    def allow(self, key) -> bool:
        now = self.clock()
        with self.lock:
            if len(self.hits) >= self.max_keys:               # forget old addresses, never grow without bound
                self.hits = {k: v for k, v in self.hits.items() if v and now - v[-1] < self.window}
            recent = [t for t in self.hits.get(key, []) if now - t < self.window]
            if len(recent) >= self.limit:
                self.hits[key] = recent
                return False
            recent.append(now)
            self.hits[key] = recent
            return True


LIMITER = RateLimiter()


class Handler(BaseHTTPRequestHandler):
    server_version = "smog-alert"          # do not advertise the Python / library version
    sys_version = ""
    timeout = 15                           # drop connections that stay silent (slow-client attack)
    SECURITY_HEADERS = {
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "Referrer-Policy": "no-referrer",
        "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; img-src data:; "
                                   "base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
    }

    def _respond(self, send_body=True):
        path = urlsplit(self.path).path    # "/?utm_source=x" is still the page; the query is ignored
        status = 200
        client = self.headers.get("Fly-Client-IP") or self.client_address[0]
        if path != "/health" and not LIMITER.allow(client):
            self.send_response(429)
            self.send_header("Retry-After", str(int(LIMITER.window)))
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", "17")
            self.end_headers()
            if send_body:
                self.wfile.write(b"too many requests")
            return
        try:
            if path == "/health":
                db.init_db()
                body, ctype = b"ok", "text/plain"
            elif path == "/status":                  # for an uptime monitor: 503 when a job did not run
                problems = status_problems(_now())
                body, ctype = (("problem: " + "; ".join(problems)) if problems else "ok").encode(), "text/plain"
                status = 503 if problems else 200
            elif path == "/api/latest":
                body, ctype = json.dumps(latest_json()).encode("utf-8"), "application/json"
            elif path in ("/", "/index.html"):
                body, ctype = render_page().encode("utf-8"), "text/html; charset=utf-8"
            else:
                self.send_error(404)
                return
        except Exception as exc:
            log.error("page failed: %s", type(exc).__name__)
            self.send_error(500)
            return
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store" if path in ("/health", "/status") else "public, max-age=60")
        for name, value in self.SECURITY_HEADERS.items():
            self.send_header(name, value)
        self.end_headers()
        if send_body:
            self.wfile.write(body)

    def do_GET(self):
        self._respond()

    def do_HEAD(self):                     # uptime monitors often use HEAD
        self._respond(send_body=False)

    def log_message(self, *args):          # no access log: nothing about visitors is stored
        pass


# ----------------------------------------------------------------------------- status
STATUS_GRACE = (21, 0)         # the evening job gets until 21:00 (first try 20:15, retry 20:45)
NEXTDAY_GRACE_HOUR = 10        # labels are expected by 10:00 (job starts 07:05)


def status_problems(now: pd.Timestamp) -> list:
    """What is wrong with the SERVICE (not the weather). Empty list = every job did its work.

    /health only says "the process answers". This says "the process did what it is for": after
    21:00 tomorrow's forecast must be logged and posted, and after 10:00 yesterday's real value
    must be in. DRY_RUN rehearsals are not reported (nothing is meant to be posted then)."""
    problems = []
    dry = os.getenv("DRY_RUN", "").strip().lower() in ("1", "true", "yes")
    if (now.hour, now.minute) >= STATUS_GRACE and not dry:
        target = now.normalize() + pd.Timedelta(days=1)
        rows = db.get_predictions(target_date=target)
        if rows.empty:
            problems.append("no forecast logged for tomorrow")
        elif rows["posted_at"].isna().all():
            problems.append("tomorrow's forecast was not posted")
    if now.hour >= NEXTDAY_GRACE_HOUR:
        waiting = db.get_predictions(labeled=False, status="ok", end=now.normalize() - pd.Timedelta(days=2))
        if len(waiting):
            problems.append(f"{len(waiting)} forecast(s) older than 2 days still without a real value")
    return problems


# ----------------------------------------------------------------------------- scheduler
def evening_due(now: pd.Timestamp) -> bool:
    """True if it is evening-post time and tomorrow's forecast has not been posted yet."""
    if not ((now.hour, now.minute) >= EVENING_FROM and (now.hour, now.minute) <= EVENING_UNTIL):
        return False
    target = now.normalize() + pd.Timedelta(days=1)
    done = db.get_predictions(target_date=target, status="ok")
    return not (len(done) and done["posted_at"].notna().any())


def nextday_due(now: pd.Timestamp) -> bool:
    if (now.hour, now.minute) < NEXTDAY_FROM or now.hour >= 12:
        return False
    return len(db.get_predictions(labeled=False, status="ok", end=now.normalize() - pd.Timedelta(days=1))) > 0


def collect_second_source() -> str:
    """Log one AQICN reading. Never raises and never takes the scheduler down with it.

    second_source.collect() is written to never raise, but when AQICN_TOKEN is missing its token
    lookup calls sys.exit(). SystemExit is not an Exception, so the scheduler's own safety net
    would not catch it and the evening job would stop for good. We catch it here."""
    try:
        import second_source               # written by A; imported late so an old deploy still starts
        return str(second_source.collect())
    except SystemExit:
        return "skipped: AQICN_TOKEN is not set"
    except Exception as exc:
        return f"skipped: {type(exc).__name__}"


def scheduler_loop(stop: threading.Event, tick=60, clock=_now, second=collect_second_source):
    last = {"evening": 0.0, "nextday": 0.0, "second": 0.0}
    while not stop.is_set():
        now = clock()
        if time.time() - last["second"] >= SECOND_SOURCE_SECONDS:      # optional extra: its own safety net,
            last["second"] = time.time()                              # so it can never delay the forecast
            try:
                STATE["last_second_source"] = f"{now:%Y-%m-%d %H:%M} -> {second()}"
            except Exception as exc:
                STATE["last_second_source"] = f"{now:%Y-%m-%d %H:%M} -> skipped: {type(exc).__name__}"
            log.info("second source: %s", STATE["last_second_source"])
        try:
            for name, due, job in (("evening", evening_due, jobs.evening_job),
                                   ("nextday", nextday_due, jobs.nextday_job)):
                if due(now) and time.time() - last[name] >= RETRY_SECONDS:
                    last[name] = time.time()
                    result = job()
                    STATE["last_" + name] = f"{now:%Y-%m-%d %H:%M} -> {result}"
                    log.info("%s job: %s", name, result)
        except Exception as exc:               # the loop must never die
            log.error("scheduler error: %s", type(exc).__name__)
        stop.wait(tick)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    db.init_db()
    stop = threading.Event()
    threading.Thread(target=scheduler_loop, args=(stop,), daemon=True).start()
    port = int(os.getenv("PORT", "8080"))
    log.info("listening on %s", port)
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
