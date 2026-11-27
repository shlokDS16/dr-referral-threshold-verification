"""FR score bank: guarded GPU queue. Trains and scores every run in `queue` order of scorebank_config.json, in chunks.

Start (detached, from PowerShell; see shared/scorebank/RUNBOOK.md):
  python "<PROJECT_ROOT>/shared/scorebank/src/run_queue.py"
Pause: create the file shared/scorebank/HOLD (the queue stops before its next chunk). Resume: delete HOLD and start again.
Every chunk runs under the skill's guard (telemetry CSV, stop at 85 C for 3 readings, hard time limit):
  <TOOLS>/skills/q1-research-forge/scripts/machine/gpu_guard.py
Rules (amendment A2): GPU work runs in TURNS of at most chunk_minutes of wall time; consecutive short items (LR checks,
scoring, run ends) share one turn under one cross-project lock; at the end of a turn the lock is released and the queue
idles cooldown_seconds so another project's queue can take the GPU; a temperature stop (guard exit 90) halts the queue and writes HOLD; a run that
fails twice is marked failed and skipped; before each chunk free RAM >= min_free_gb and other processes' GPU memory
< 2 GB, else wait. Amendment A3 (OI-012): while shared/scorebank/PRIORITY_UNTIL holds a future ISO time, a turn end renews
the turn and keeps the cross-project lock (no release, no cool-down); after that time A2 applies again. GPU lock: shared/GPU_LOCK.md (holder written at start, set back to none at the end).
"""
from __future__ import annotations

import datetime as dt
import os
import json
import subprocess
import sys
import time
from pathlib import Path

SB = Path(__file__).resolve().parents[1]
FR = SB.parents[1]
GUARD = Path(r"<TOOLS>/skills\q1-research-forge\scripts\machine\gpu_guard.py")
PY = sys.executable
LOCK = FR / "shared" / "GPU_LOCK.md"
OPS = SB / "logs" / "queue_ops.log"
STATE = SB / "runs" / "queue_state.json"


def log(msg):
    line = f"{dt.datetime.now().isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with open(OPS, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def free_ram_gb():
    r = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory"],
                       capture_output=True, text=True, timeout=60)
    try:
        return int(r.stdout.strip()) / 1024 / 1024
    except ValueError:
        return 99.0


def gpu_used_mib():
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
    try:
        return int(r.stdout.strip().splitlines()[0])
    except (ValueError, IndexError):
        return 0


def set_lock(holder, job, end):
    LOCK.write_text(f"# GPU lock (FR family)\n\nholder: {holder}\njob: {job}\nstart: {dt.datetime.now().strftime('%Y-%m-%d %H:%M IST')}\n"
                    f"expected end: {end}\n\nRule: write your session name, job and times here before starting a GPU job; "
                    f"set holder back to none when done.\n", encoding="utf-8")


GLOCKS = Path("<TOOLS>/gpu-locks")
MYLOCK = GLOCKS / "fr_scorebank.lock"


def other_locks():
    return [p.name for p in GLOCKS.glob("*.lock") if p.name != MYLOCK.name] if GLOCKS.exists() else []


def take_glock(tag):
    GLOCKS.mkdir(parents=True, exist_ok=True)
    MYLOCK.write_text(f"{tag} {dt.datetime.now().astimezone().isoformat(timespec='seconds')} pid {os.getpid()}", encoding="utf-8")


def drop_glock():
    if MYLOCK.exists():
        MYLOCK.unlink()


PRIORITY = SB / "PRIORITY_UNTIL"  # amendment A3 (OI-012): ISO time; until then the lock is held continuously


def priority_active():
    """A3: True while shared/scorebank/PRIORITY_UNTIL holds an ISO time in the future (owner decision OI-012)."""
    try:
        until = dt.datetime.fromisoformat(PRIORITY.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return False
    return dt.datetime.now().astimezone() < until


TURN = {"t0": None}  # amendment A2: start of the current GPU turn (None = no turn; cross-project lock not held)


def turn_left_min(qc):
    if TURN["t0"] is None:
        return float(qc.get("chunk_minutes", 30))
    return qc.get("chunk_minutes", 30) - (time.time() - TURN["t0"]) / 60


def end_turn(qc, reason, cool=True):
    if TURN["t0"] is None:
        return
    if priority_active():  # A3: renew the turn, keep the cross-project lock, no cool-down
        TURN["t0"] = time.time()
        log(f"turn renewed ({reason}; priority OI-012 until {PRIORITY.read_text(encoding='utf-8').strip()}): lock kept")
        return
    drop_glock()
    TURN["t0"] = None
    log(f"turn end ({reason}): lock released" + (f", cool-down {qc.get('cooldown_seconds', 120)} s" if cool else ""))
    if cool:
        time.sleep(qc.get("cooldown_seconds", 120))


def guarded(args, tag, minutes):
    tel = SB / "logs" / "telemetry" / f"{tag}.csv"
    cmd = [PY, str(GUARD), "--log", str(tel), "--max-temp", "85", "--strikes", "3", "--max-minutes", str(minutes), "--", PY, *args]
    take_glock(tag)  # cross-project lock (<TOOLS>/gpu-locks), held for the whole turn (A2)
    if TURN["t0"] is None:
        TURN["t0"] = time.time()
    with open(SB / "logs" / f"{tag}.log", "a", encoding="utf-8") as fh:
        return subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=str(SB)).returncode


_last_wait_log = 0.0


def free_disk_gb():
    import shutil
    return shutil.disk_usage(str(SB)).free / 2**30


def wait_resources(min_free, min_disk):
    while True:
        if (SB / "HOLD").exists():
            return False
        ram, gpu, disk = free_ram_gb(), gpu_used_mib(), free_disk_gb()
        if disk < min_disk:
            (SB / "HOLD").write_text(f"disk low: {disk:.1f} GB free on C:\n", encoding="utf-8")
            log(f"DISK LOW {disk:.1f} GB: HOLD written")
            return False
        locks = other_locks()
        if locks and TURN["t0"] is not None:  # another project took the GPU during our turn: yield at once
            drop_glock()
            TURN["t0"] = None
            log(f"other lock {locks} appeared during our turn: lock released")
        if ram >= min_free and gpu <= 2500 and not locks:
            return True
        global _last_wait_log
        if time.time() - _last_wait_log > 300:  # log every 5 min, check every 30 s (fair share with 1-min pollers)
            log(f"waiting: free RAM {ram:.1f} GB, GPU used {gpu} MiB, other GPU locks {locks}")
            _last_wait_log = time.time()
        time.sleep(30)


def gate(qc):
    """A2: end the turn when less than 3 minutes of it are left, then the usual resource wait."""
    if TURN["t0"] is not None and turn_left_min(qc) < 3:
        end_turn(qc, "turn budget spent")
    return wait_resources(qc.get("min_free_gb", 3.0), qc.get("min_free_disk_gb", 12))


def run_to_done(args, rd, tag, qc, state):
    """Chunks of train_grader.py until done.json exists. Returns False when the queue must stop."""
    while not (rd / "done.json").exists():
        if not gate(qc):
            log("HOLD present or disk low: queue stops")
            return False
        mins = max(3.0, turn_left_min(qc))
        log(f"chunk start {tag} ({mins:.1f} min left in turn)")
        code = guarded([str(SB / "src" / "train_grader.py"), *args, "--max-minutes", f"{mins:.1f}"], tag, int(mins) + 10)
        log(f"chunk end {tag} code {code}")
        if code == 90:
            end_turn(qc, "temperature stop", cool=False)
            state["temp_stops"] = state.get("temp_stops", 0) + 1
            if state["temp_stops"] >= 3:
                (SB / "HOLD").write_text("3 consecutive temperature stops by gpu_guard; owner decides before resuming\n", encoding="utf-8")
                log("TEMPERATURE STOP x3: HOLD written, queue halted")
                return False
            log("temperature stop: 5-minute pause")
            time.sleep(300)
            continue
        state["temp_stops"] = 0
        if code not in (0, 3, 91):
            state["failed"][tag] = state["failed"].get(tag, 0) + 1
            STATE.write_text(json.dumps(state, indent=1), encoding="utf-8")
            log(f"run error {tag} (count {state['failed'][tag]})")
            end_turn(qc, "run error")
            if state["failed"][tag] >= 2:
                return True
        elif code in (3, 91):
            end_turn(qc, "chunk reached the turn limit")
    return True


def known_answer_ok(run_id):
    """SCOREBANK-SPEC s.0 known-answer check (a): D1 cnx_t s0 AUC (grade >= 2) on DeepDRiD internal_test >= 0.85, else HOLD."""
    import pandas as pd
    d = pd.read_parquet(SB / "runs" / run_id / "scores_open.parquet")
    t = d[(d.dataset == "deepdrid") & (d.split_role == "internal_test") & d.icdr_grade.notna()]
    y, sc = (t.icdr_grade >= 2).to_numpy(), t.score.to_numpy()
    r = pd.Series(sc).rank().to_numpy()
    n1, n0 = y.sum(), (~y).sum()
    auc = (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    (SB / "runs" / "known_answer_D1.json").write_text(json.dumps({"run_id": run_id, "deepdrid_internal_test_auc_ge2": float(auc),
                                                                "threshold": 0.85, "pass": bool(auc >= 0.85)}, indent=1), encoding="utf-8")
    log(f"known-answer check {run_id}: AUC {auc:.4f} ({'PASS' if auc >= 0.85 else 'FAIL'})")
    if auc < 0.85:
        (SB / "HOLD").write_text("known-answer check failed: debug the pipeline before any release", encoding="utf-8")
        return False
    return True


def lr_check(bb, cfg, qc, state):
    choice_f = SB / "runs" / "lr_choice.json"
    choice = json.loads(choice_f.read_text(encoding="utf-8")) if choice_f.exists() else {}
    if bb in choice:
        return True
    grid = list(cfg["backbones"][bb]["lr_grid"])
    res = {}

    def one(lr):
        tag = f"{bb}__lrcheck__lr{lr:g}"
        ok = run_to_done(["--backbone", bb, "--design", "pooled_public", "--seed", "0", "--lr-check", f"{lr:g}"], SB / "runs" / tag, tag, qc, state)
        if ok and (SB / "runs" / tag / "done.json").exists():
            res[lr] = json.loads((SB / "runs" / tag / "done.json").read_text(encoding="utf-8"))["best_m_sel"]
        return ok

    for lr in grid:
        if not one(lr):
            return False
    best = max(res, key=res.get)
    if best in (grid[0], grid[-1]):  # edge: exactly one more value beyond that edge (SCOREBANK-SPEC s.6)
        extra = best / 2 if best == grid[0] else best * 2
        log(f"LR check {bb}: best {best:g} at grid edge, running {extra:g}")
        if not one(extra):
            return False
        best = max(res, key=res.get)
    choice[bb] = best
    choice_f.write_text(json.dumps(choice, indent=1), encoding="utf-8")
    (SB / "runs" / f"lrcheck_{bb}.json").write_text(json.dumps({f"{k:g}": v for k, v in res.items()}, indent=1), encoding="utf-8")
    log(f"LR chosen {bb}: {best:g} from {res}")
    return True


def main():
    cfg = json.loads((SB / "scorebank_config.json").read_text(encoding="utf-8"))
    q, qc = cfg["queue"], cfg.get("queue_rules", {})
    state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {"failed": {}}
    if not (SB / "data_restricted" / "train_exclusions.csv").exists():
        log("no duplicate-screen exclusion file: run src/dup_screen.py first (SCOREBANK-SPEC s.0)")
        return
    cur = LOCK.read_text(encoding="utf-8") if LOCK.exists() else "holder: none"
    holder = next((ln.split(":", 1)[1].strip() for ln in cur.splitlines() if ln.startswith("holder:")), "none")
    if holder not in ("none", "FR-SB-S01", "FR-SB-S02"):
        log(f"GPU lock held by {holder}: queue does not start")
        return
    set_lock("FR-SB-S02", "score-bank training queue (shared/scorebank/src/run_queue.py)",
             "Thu 2026-11-26 12:00 IST (OI-012 priority, continuous lock; released earlier if the bank completes)" if priority_active()
             else "Thu 2026-11-26 ~12:00 IST")
    log(f"queue start: {len(q)} items")
    try:
        for item in q:
            if item.get("type") == "lrcheck":
                if not lr_check(item["backbone"], cfg, qc, state):
                    return
                continue
            bb, design, seed, fold = item["backbone"], item["design"], item["seed"], item.get("fold")
            folds = range(cfg["designs"][design]["cv"]["n_folds"]) if (design in cfg["designs"] and "cv" in cfg["designs"][design] and fold is None) else [fold]
            for f in folds:
                run_id = f"{bb}__{design}__s{seed}" + (f"f{f}" if f is not None else "")
                rd = SB / "runs" / run_id
                if (rd / "scored.json").exists() or state["failed"].get(run_id, 0) >= 2:
                    continue
                args = ["--backbone", bb, "--design", design, "--seed", str(seed)] + (["--fold", str(f)] if f is not None else [])
                if not run_to_done(args, rd, run_id, qc, state):
                    return
                if (rd / "done.json").exists():
                    if not gate(qc):
                        log("HOLD present or disk low: queue stops before scoring")
                        return
                    sargs = [str(SB / "src" / "score_bank.py"), "--run-id", run_id] + (["--embed"] if item.get("embed") else [])
                    code = guarded(sargs, run_id + "__score", qc.get("guard_minutes", 22))
                    log(f"scored {run_id} code {code}")
                    if code != 0:
                        end_turn(qc, "scoring error")
                    if code == 0 and run_id == "convnext_tiny__deepdrid_src__s0" and not known_answer_ok(run_id):
                        return
                    if code == 0:
                        subprocess.run([PY, str(SB / "src" / "score_bank.py"), "--assemble"], cwd=str(SB),
                                       stdout=open(SB / "logs" / "assemble.log", "a"), stderr=subprocess.STDOUT)
        log("queue finished")
    finally:
        drop_glock()
        set_lock("none", "-", "-")


if __name__ == "__main__":
    main()
