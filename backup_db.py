"""[B] Weekly backup of the production database to your laptop.

Run from the project folder (needs the `fly` command and a login):
    python backup_db.py
Saves backups/smog-YYYY-MM-DD.db. The backups folder is git-ignored (the data is not for git).
"""
import datetime
import pathlib
import subprocess
import sys

target = pathlib.Path("backups")
target.mkdir(exist_ok=True)
out = target / f"smog-{datetime.date.today().isoformat()}.db"
cmd = ["fly", "ssh", "sftp", "get", "/data/smog.db", str(out)]
print("running:", " ".join(cmd))
if subprocess.run(cmd).returncode != 0 or not out.exists():
    sys.exit("Backup failed. Check `fly status` and that you are logged in (`fly auth whoami`).")
print(f"Saved {out} ({out.stat().st_size} bytes)")
