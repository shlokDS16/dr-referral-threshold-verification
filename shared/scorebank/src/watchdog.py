"""FR score bank: machine watchdog (operations only; not part of the frozen pipeline). DRR-S01 all-clear conditions, 2026-11-24:
auto-HOLD when free disk on C: < 20 GB, or free RAM < 2 GB for more than 5 minutes. On a trigger it writes shared/scorebank/HOLD
(the queue stops before its next chunk) and, for the RAM trigger, also ends the running train/score child (train_grader saves
last.pt every 5 min and resumes exactly), so memory is released at once. Exits when the queue process (pid argument) ends.

Run (detached): python ".../shared/scorebank/src/watchdog.py" <queue_pid>
"""
import datetime as dt
import shutil
import sys
import time
from pathlib import Path

import psutil

SB = Path(__file__).resolve().parents[1]
OPS = SB / "logs" / "queue_ops.log"
DISK_GB, RAM_GB, RAM_SECONDS = 20.0, 2.0, 300


def log(msg):
    with open(OPS, "a", encoding="utf-8") as f:
        f.write(f"{dt.datetime.now().isoformat(timespec='seconds')} WATCHDOG {msg}\n")


def children_to_stop():
    out = []
    for p in psutil.process_iter(["cmdline"]):
        cl = " ".join(p.info["cmdline"] or [])
        if "scorebank" in cl and ("train_grader.py" in cl or "score_bank.py" in cl):
            out.append(p)
    return out


def main():
    qpid = int(sys.argv[1])
    low_since = None
    log(f"start: watching queue pid {qpid}; HOLD if disk < {DISK_GB} GB or RAM < {RAM_GB} GB for {RAM_SECONDS} s")
    while psutil.pid_exists(qpid):
        disk = shutil.disk_usage("C:/").free / 2**30
        ram = psutil.virtual_memory().available / 2**30
        if disk < DISK_GB and not (SB / "HOLD").exists():
            (SB / "HOLD").write_text(f"watchdog: disk {disk:.1f} GB free < {DISK_GB} GB\n", encoding="utf-8")
            log(f"DISK {disk:.1f} GB < {DISK_GB}: HOLD written")
        if ram < RAM_GB:
            low_since = low_since or time.time()
            if time.time() - low_since > RAM_SECONDS and not (SB / "HOLD").exists():
                (SB / "HOLD").write_text(f"watchdog: free RAM {ram:.1f} GB < {RAM_GB} GB for > {RAM_SECONDS} s\n", encoding="utf-8")
                kids = children_to_stop()
                for p in kids:
                    try:
                        p.terminate()
                    except psutil.Error:
                        pass
                log(f"RAM {ram:.1f} GB < {RAM_GB} for > {RAM_SECONDS} s: HOLD written, stopped {len(kids)} child process(es)")
        else:
            low_since = None
        time.sleep(30)
    log("queue process ended: watchdog exits")


if __name__ == "__main__":
    main()
