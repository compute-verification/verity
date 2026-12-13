"""How fast a card's memory is copied to host memory and back on this machine: what copying the carried pool out at a
window edge, and loading it into a rerun's engine, costs in engine time.

    python benchmarks/serve_tax/copy_rate.py [GIB_PER_CARD]

On every visible card, one contiguous range of GIB_PER_CARD GiB (8 by default) is copied to pageable and to pinned host
memory and back: one card alone, then 2, 4 and all of them at once (a thread a card), and one card's range in 2, 4 and 8
slices by as many threads. It prints each rate in GB/s and, last, one JSON object of them all. A tensor-parallel engine's
ranks hold equal K/V, so the cards' rates together are the rate a pool split across the ranks is copied at.
"""
from __future__ import annotations

import json
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

GIB = 1 << 30


def timed(jobs: list[Callable[[], None]], settle: Callable[[], None]) -> float:
    """The seconds ``jobs`` take run at once, a thread each, between two calls of ``settle``."""
    threads = [threading.Thread(target=job) for job in jobs]
    settle()
    start = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    settle()
    return time.perf_counter() - start


def rates(size: int, pinned: bool, gpus: list[Any]) -> dict[str, Any]:
    """Each rate, in GB/s, of copying ``size`` bytes a card between ``gpus`` and host memory, pinned or pageable."""
    import torch

    start = time.perf_counter()
    hosts = [torch.zeros(size, dtype=torch.int8, pin_memory=pinned) for _ in gpus]
    out: dict[str, Any] = {"host_alloc_s_per_card": round((time.perf_counter() - start) / len(gpus), 2)}

    def settle() -> None:
        for i in range(len(gpus)):
            torch.cuda.synchronize(i)

    def gbps(n: int, seconds: float) -> float:
        return round(n * size / seconds / 1e9, 2)

    for n in sorted({1, min(2, len(gpus)), min(4, len(gpus)), len(gpus)}):
        to_host = [lambda i=i: hosts[i].copy_(gpus[i]) for i in range(n)]
        to_card = [lambda i=i: gpus[i].copy_(hosts[i]) for i in range(n)]
        out[f"out_{n}_cards"] = gbps(n, min(timed(to_host, settle) for _ in range(3)))
        out[f"in_{n}_cards"] = gbps(n, min(timed(to_card, settle) for _ in range(3)))
        print("pinned" if pinned else "pageable", n, "cards: out", out[f"out_{n}_cards"], "in", out[f"in_{n}_cards"],
              "GB/s", flush=True)
    for k in (2, 4, 8):
        step = size // k
        slices = [lambda j=j: hosts[0][j * step:(j + 1) * step].copy_(gpus[0][j * step:(j + 1) * step]) for j in range(k)]
        out[f"out_1_card_{k}_threads"] = gbps(1, min(timed(slices, settle) for _ in range(2)))
        print("pinned" if pinned else "pageable", "1 card,", k, "threads: out", out[f"out_1_card_{k}_threads"], "GB/s",
              flush=True)
    out["equal"] = bool(torch.equal(hosts[0][:GIB], gpus[0][:GIB].cpu()))
    return out


def main(argv: list[str]) -> int:
    import torch

    size = (int(argv[0]) if argv else 8) * GIB
    cards = torch.cuda.device_count()
    print("cards", cards, torch.cuda.get_device_name(0), "bytes a card", size, flush=True)
    gpus = [torch.empty(size, dtype=torch.int8, device=f"cuda:{i}").random_(-100, 100) for i in range(cards)]
    out: dict[str, Any] = {"cards": cards, "bytes_per_card": size}
    for pinned in (False, True):
        try:
            out["pinned" if pinned else "pageable"] = rates(size, pinned, gpus)
        except RuntimeError as e:
            out["pinned" if pinned else "pageable"] = f"{type(e).__name__}: {str(e)[:300]}"
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
