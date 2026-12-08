# Release v1: steps on release day [A + B]

**Release model v1** = linear regression for the number + balanced logistic regression for the flag (alarm at probability 0.4). Rule for the cutoff, set on the TRAINING data only: the highest cutoff that still catches at least 80% of the unhealthy days (cross-validation: 0.4 gives recall 0.82, precision 0.54; 0.5 gives 0.79).

## A (Data & ML)
1. `git checkout main`, `git pull`, `git checkout -b week13-release`
2. `python -m pytest -q`
3. `python train.py --save --version 1 --model linear_regression --classifier logistic_balanced --cutoff 0.4`
4. `python release_eval.py --version 1`  (opens the test period **once**; never run it again)
5. Paste the output into the chat, fill `docs/model_card.md` (v1 section), tick the boxes in `docs/release_checklist.md`.
6. `git add .`, commit, push, open the release PR; B reviews.

## B (Service)
7. After the merge: `fly deploy`. The app loads the newest model (`MODEL_VERSION` not set) and the page shows "model v1". If `MODEL_VERSION=v0` is set as a secret, change it to v1 or remove it.
8. Check one evening post: it must show "Chance of an unhealthy day: N%" and the model name v1.
9. Rollback if something is wrong: `fly secrets set MODEL_VERSION=v0` (v0 stays in `models/`).

## Together
10. `git checkout main`, `git pull`, `git tag v1`, `git push origin v1`
11. Phone check: open the live page and the channel.

## Rules
- The test period is opened once. If the result is bad, we report it as it is.
- `models/model_v1.*` is never overwritten. A change means v2.
