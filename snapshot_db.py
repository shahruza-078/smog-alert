"""[B] Make a consistent copy of the live database on the server (runs ON the Fly machine).

    fly ssh console -C "python snapshot_db.py"

Why not just download smog.db? The database runs in WAL mode: the newest rows may still sit in
smog.db-wal, so a plain file copy can be old or inconsistent. SQLite's backup API takes a
consistent snapshot while the service keeps running. backup_db.py calls this and downloads the result.
"""
import os
import sqlite3
import sys

SOURCE = os.environ.get("DATABASE_PATH", "/data/smog.db")
TARGET = os.path.join(os.path.dirname(SOURCE), "snapshot.db")


def snapshot(source=SOURCE, target=TARGET) -> int:
    """Copy `source` to `target` with the SQLite backup API. Returns the number of forecast rows."""
    if os.path.exists(target):
        os.remove(target)
    src, dst = sqlite3.connect(source), sqlite3.connect(target)
    try:
        src.backup(dst)
        if dst.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise RuntimeError("integrity_check failed on the snapshot")
        return dst.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
    finally:
        dst.close()
        src.close()


if __name__ == "__main__":
    try:
        print(f"snapshot ok: {snapshot()} forecast rows -> {TARGET}")
    except Exception as exc:
        sys.exit(f"snapshot failed: {type(exc).__name__}: {exc}")
