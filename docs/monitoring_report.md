# Monitoring report (week 14, one page)

Fill the numbers from the live page and the database on the report day. The values below were checked on 2026-12-04 and are only a first snapshot.

## Users and predictions per day
- Predictions: one forecast per evening, posted once (no duplicates since 2026-11-29).
- Days with "no forecast": 0 so far.
- Users: Telegram shows about 3 to 5 views per post (as of 2026-12-04). [B: update when more subscribers join; the service does not store who reads.]

## Live metric next to the offline metric
- Offline (cross-validation, persistence): MAE 4.42 µg/m³.
- Live (first 4 checked days, 30 Nov to 3 Dec 2026): MAE 16.5 µg/m³; the rule "tomorrow = today" had 15.4 on the same days; unhealthy days caught 3 of 3, false alarms 1.
- Why they differ: [A and B: explain]. Candidate reasons to check: only 4 days (very noisy); winter smog changes quickly (forecast 39 then real 9); live rows use features up to 20:00 while the rule uses the full-day value; the training average covers all seasons.

## Inputs unlike the training data
[B: list days where `input_checks.py` refused a value or Open-Meteo hours were missing; none seen so far.]

## The v2 decision
- v1 and v2 scores on the same held-out recent days: [A: fill].
- Promoted: [v1 or v2, and why]. A v2 that fails the promotion gate is not released and that is fine.
