# How we work

- Never push to `main`. One branch per task, then a pull request.
- The partner reviews every pull request. Tests must pass (CI runs `python -m pytest -q`).
- Small commits with clear messages. Each person commits under their own name.
- Secrets only in `.env` (git-ignored) locally and Fly secrets on the server.
- `config.py`, `split_config.json` and `docs/CONTRACTS.md` change only together, in a PR both approve.
- The `v1` tag is set only on release day, together, and is never moved.
