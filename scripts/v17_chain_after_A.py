"""Wait until the Experiment A process has exited, then run the B1 GPU jobs one after the other.

Keeps Windows awake while it runs (SetThreadExecutionState, released when the process exits).
  .venv/Scripts/python.exe scripts/v17_chain_after_A.py --wait-pid 33364
Logs: results_v17/B/b1_export.log, results_v17/B/b1_qnet.log, results_v17/B/chain.log
"""
from __future__ import annotations

import argparse
import ctypes
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTB = ROOT / "results_v17" / "B"
PY = sys.executable


def alive(pid: int) -> bool:
    h = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return False
    code = ctypes.c_ulong()
    ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
    ctypes.windll.kernel32.CloseHandle(h)
    return code.value == 259  # STILL_ACTIVE


def log(msg: str):
    with open(OUTB / "chain.log", "a", encoding="utf-8") as f:
        f.write(f"{datetime.now().isoformat(timespec='seconds')} {msg}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait-pid", type=int, required=True)
    ap.add_argument("--steps", nargs="+", default=["b1_export", "b1_qnet"])
    a = ap.parse_args()
    OUTB.mkdir(parents=True, exist_ok=True)
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    log(f"waiting for PID {a.wait_pid}")
    while alive(a.wait_pid):
        time.sleep(60)
    log(f"PID {a.wait_pid} has exited; starting {a.steps}")
    steps = {"b1_export": ["scripts/v17_expB1_export.py"], "b1_qnet": ["scripts/v17_expB1_qnet.py"],
             "b2": ["scripts/v17_expB2_evanyseg.py", "--net-device", "cpu"],
             # one-shot D test with the locked routers (refuses a second run; log goes to results_v17/B/d_run.log)
             "d_run": ["scripts/v17_expD_test.py", "--run"],
             "b3_dl": ["scripts/v17_expB3_sam3.py", "--download"],
             "b3_gen": ["scripts/v17_expB3_sam3.py", "--generate"],
             "b3_an": ["scripts/v17_expB3_sam3.py", "--analyze"]}
    for name, args in ((n, steps[n]) for n in a.steps):
        with open(OUTB / f"{name}.log", "a", encoding="utf-8") as f:
            rc = subprocess.call([PY, *args], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        log(f"{name} exit code {rc}")
        if rc != 0:
            log("stopped: a step failed (the export stops on any IoU mismatch by design)")
            return
    log(f"finished {a.steps}")


if __name__ == "__main__":
    main()
