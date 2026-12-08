"""Tiny in-process background jobs (graph build, eval runs) with progress polling."""

import threading
import traceback
import uuid
from typing import Callable

JOBS: dict[str, dict] = {}


def start(kind: str, fn: Callable[[Callable[[str, float], None]], object]) -> dict:
    jid = uuid.uuid4().hex[:10]
    job = {"id": jid, "kind": kind, "status": "running", "message": "Starting", "progress": 0.0,
           "result": None, "error": None}
    JOBS[jid] = job

    def progress(msg: str, frac: float) -> None:
        job["message"], job["progress"] = msg, round(min(max(frac, 0.0), 1.0), 3)

    def target() -> None:
        try:
            job["result"] = fn(progress)
            job["status"], job["progress"] = "done", 1.0
        except Exception as err:  # noqa: BLE001
            traceback.print_exc()
            job["status"], job["error"] = "error", str(err)

    threading.Thread(target=target, daemon=True).start()
    return job


def running(kind: str) -> dict | None:
    return next((j for j in JOBS.values() if j["kind"] == kind and j["status"] == "running"), None)
