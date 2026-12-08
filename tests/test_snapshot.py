"""Tests for snapshot_db.py [B]: the backup copy must be complete and readable."""
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
import db
import snapshot_db


def test_snapshot_contains_rows_that_are_still_in_the_wal_file(tmp_path, monkeypatch):
    path = tmp_path / "live.db"
    monkeypatch.setattr(config, "DATABASE_PATH", str(path), raising=False)
    db.init_db()
    db.log_prediction({"target_date": "2026-12-06", "pred_pm25": 20.0, "prob_unhealthy": None,
                       "is_unhealthy": False, "confidence": None, "model_version": "v0",
                       "input_json": {}, "status": "ok"})
    keep_open = sqlite3.connect(path)                       # a reader keeps the WAL from being merged
    keep_open.execute("SELECT * FROM predictions").fetchall()
    target = tmp_path / "snapshot.db"
    try:
        assert snapshot_db.snapshot(str(path), str(target)) == 1
    finally:
        keep_open.close()
    copy = sqlite3.connect(target)
    assert copy.execute("SELECT prediction FROM predictions").fetchone()[0] == 20.0
    copy.close()


def test_snapshot_replaces_an_older_snapshot(tmp_path, monkeypatch):
    path = tmp_path / "live.db"
    monkeypatch.setattr(config, "DATABASE_PATH", str(path), raising=False)
    db.init_db()
    target = tmp_path / "snapshot.db"
    target.write_bytes(b"old junk")
    assert snapshot_db.snapshot(str(path), str(target)) == 0
