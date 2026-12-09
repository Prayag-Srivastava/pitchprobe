"""Ctrl+C stops a run immediately, keeps the checkpoint, and the run resumes."""

import os
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

TARGET = Path(__file__).with_name("ctrl_c_target.py")

pytestmark = pytest.mark.skipif(os.name == "nt", reason="sends POSIX SIGINT")


def _start(db, tid, *extra, slow="60"):
    env = {**os.environ, "SLOW_SECONDS": slow, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    return subprocess.Popen([sys.executable, str(TARGET), str(db), tid, *extra],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)


def _wait_for(proc, marker, timeout=30):
    lines, end = [], time.time() + timeout
    while time.time() < end:
        line = proc.stdout.readline()
        if not line:
            break
        lines.append(line)
        if marker in line:
            return lines
    raise AssertionError(f"never saw {marker!r}; output:\n{''.join(lines)}")


def test_ctrl_c_stops_now_and_run_resumes(tmp_path):
    db = tmp_path / "cp.db"
    proc = _start(db, "t-ctrl-c")
    _wait_for(proc, "SLOW_STARTED")
    t0 = time.time()
    proc.send_signal(signal.SIGINT)
    out, _ = proc.communicate(timeout=20)
    elapsed = time.time() - t0

    assert proc.returncode == 130, out
    assert elapsed < 5, f"took {elapsed:.1f}s to stop (worker threads sleep 60s)"
    assert "Stopped (Ctrl+C)" in out and "t-ctrl-c" in out

    # The finished step is in the checkpoint; the run is resumable.
    conn = sqlite3.connect(db)
    assert conn.execute("select count(*) from checkpoints where thread_id='t-ctrl-c'").fetchone()[0] > 0
    conn.close()

    resumed = _start(db, "t-ctrl-c", "resume", slow="0")
    out, _ = resumed.communicate(timeout=60)
    assert resumed.returncode == 0, out
    assert "Resuming 't-ctrl-c' from its checkpoint" in out
    assert "FINAL_STEPS ['a', 'b', 'first']" in out
