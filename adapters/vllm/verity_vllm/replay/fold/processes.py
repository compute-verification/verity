"""Processes: whether one is alive (`alive`), and folds run in processes of their own, a bounded number at a time, each
stopped past its time (`bounded`)."""
from __future__ import annotations

import os
import time
from collections.abc import Callable
from typing import Any

__all__ = ["alive", "bounded"]


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:     # another user's process, alive
        return True
    return True


def _send(job: Callable[[dict[str, Any]], dict[str, Any]], arg: dict[str, Any], to: Any) -> None:
    import faulthandler
    import traceback

    faulthandler.enable()   # a process that a signal ends says where it was: files, lines and names, no value
    try:
        to.send((True, job(arg)))
    except Exception:
        to.send((False, traceback.format_exc()))   # raised again in the process that started this one
        raise
    finally:
        to.close()


def bounded(job: Callable[[dict[str, Any]], dict[str, Any]], jobs: list[dict[str, Any]], workers: int,
            limit_s: float | None, context: str = "spawn") -> list[dict[str, Any]]:
    """``job`` on each of ``jobs``, a process each and ``workers`` at a time, in the jobs' order: a job's result, or,
    of one that took over ``limit_s`` seconds (None: no limit) or whose process ended without one (killed for its
    memory, say), ``unread`` with why. A job that raises is raised here."""
    import multiprocessing
    from multiprocessing.connection import wait

    ctx = multiprocessing.get_context(context)
    out: list[Any] = [None] * len(jobs)
    waiting, running = list(range(len(jobs)))[::-1], {}
    while waiting or running:
        while waiting and len(running) < workers:
            i = waiting.pop()
            here, there = ctx.Pipe(duplex=False)
            process = ctx.Process(target=_send, args=(job, jobs[i], there), daemon=True)
            process.start()
            there.close()
            running[here] = (i, process, time.monotonic())
        now = time.monotonic()
        left = None if limit_s is None else max(0.0, min(t + limit_s - now for _, _, t in running.values()))
        for conn in wait(list(running), timeout=left):
            i, process, t = running.pop(conn)
            try:
                ok, got = conn.recv()
            except EOFError:
                process.join()
                ok, got = True, {"unread": f"the fold's process ended with code {process.exitcode} and no result",
                                 "fold_s": time.monotonic() - t}
            process.join()
            conn.close()
            if not ok:
                for _, other, _ in running.values():
                    other.kill()
                raise RuntimeError(f"a fold raised:\n{got}")
            out[i] = got
        now = time.monotonic()
        for conn, (i, process, t) in list(running.items()):
            if limit_s is not None and now - t >= limit_s:
                process.kill()
                process.join()
                conn.close()
                del running[conn]
                out[i] = {"unread": f"the fold was stopped after {limit_s:.0f} s", "fold_s": now - t}
    return out
