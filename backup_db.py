"""[B] Weekly backup of the production data to your laptop.

Run from the project folder (needs the `fly` command and a login):
    python backup_db.py
Saves backups/smog-YYYY-MM-DD.db (a consistent snapshot, checked with SQLite's integrity_check)
and backups/aqicn-YYYY-MM-DD.csv (the second-source log, if it exists yet).
The backups folder is git-ignored (the data is not for git).
"""
import datetime
import pathlib
import sqlite3
import subprocess
import sys

day = datetime.date.today().isoformat()
target = pathlib.Path("backups")
target.mkdir(exist_ok=True)
out_db = target / f"smog-{day}.db"
out_csv = target / f"aqicn-{day}.csv"


def run(cmd):
    print("running:", " ".join(cmd))
    return subprocess.run(cmd).returncode == 0


if not run(["fly", "ssh", "console", "-C", "python snapshot_db.py"]):
    sys.exit("Could not snapshot the database. Check `fly status` and `fly auth whoami`.")
out_db.unlink(missing_ok=True)
if not run(["fly", "ssh", "sftp", "get", "/data/snapshot.db", str(out_db)]) or not out_db.exists():
    sys.exit("Download failed. Check `fly status` and that you are logged in (`fly auth whoami`).")

check = sqlite3.connect(out_db)
try:
    ok = check.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    rows = check.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
finally:
    check.close()
if not ok:
    sys.exit(f"{out_db} is damaged (integrity_check failed). Run the backup again.")
print(f"Saved {out_db} ({out_db.stat().st_size} bytes, {rows} forecast rows, integrity ok)")

out_csv.unlink(missing_ok=True)
if run(["fly", "ssh", "sftp", "get", "/data/aqicn_log.csv", str(out_csv)]) and out_csv.exists():
    print(f"Saved {out_csv}")
else:
    print("No aqicn_log.csv on the server yet (the second source has not logged anything). Fine for now.")
