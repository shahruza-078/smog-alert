# Release checklist (first day of week 13)

Status on 2026-12-04. Tick each box in the pull request that releases v1.

- [ ] `train.py` rebuilds the model from the database and saves `model_v1.joblib` and `model_v1.json` (A)
- [ ] The test-set score is computed once and written into `model_v1.json` (A, `release_eval.py`)
- [x] The app loads the model file and shows its version (page shows "model v0")
- [x] Every prediction is logged with time, input, prediction, confidence, model_version and later the label
- [x] Bad inputs get a clear message, not a crash (`input_checks.py`, "no forecast")
- [x] Users are told what the service logs and why (pinned message and "What we store" on the page)
- [ ] Git tag `v1` is pushed; the service is live and works from a phone (tag only on release day, together)
- [ ] The experiment log is up to date (4 runs so far; the week 12 checkpoint asks for at least 5)
