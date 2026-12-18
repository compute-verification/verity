"""What the GPU capture scripts in this directory share.  torch is imported where a helper runs, so the CPU tests and the
compare phases import this module without it."""
from __future__ import annotations

import hashlib
import os
import platform
import re
import subprocess
import traceback
from pathlib import Path
from typing import Any

import numpy as np


def error(e: BaseException) -> str:
    """A caught exception for a record's `errors`: its last line and the end of its traceback."""
    return "".join(traceback.format_exception_only(type(e), e)).strip()[-600:] + " | " + traceback.format_exc(limit=-3)[-900:]


def save(d: Path, **arrays: np.ndarray) -> dict[str, str]:
    """Each array as `<d>/<name>.npy`, and its path by name, which `load` reads back."""
    d.mkdir(parents=True, exist_ok=True)
    out = {}
    for k, a in arrays.items():
        np.save(d / f"{k}.npy", np.ascontiguousarray(a))
        out[k] = str(d / f"{k}.npy")
    return out


def load(paths: dict[str, str]) -> dict[str, np.ndarray]:
    return {k: np.load(p, mmap_mode="r") for k, p in paths.items()}


def u16(t) -> np.ndarray:
    """A tensor's 2-byte words as uint16 (CPU)."""
    import torch

    return t.contiguous().view(torch.int16).cpu().numpy().view(np.uint16)


def u32(t) -> np.ndarray:
    import torch

    return t.contiguous().view(torch.int32).cpu().numpy().view(np.uint32)


def u8(t) -> np.ndarray:
    import torch

    return t.contiguous().view(torch.uint8).cpu().numpy()


def bf16_words(x: np.ndarray) -> np.ndarray:
    """f32 values as bf16 words, rounded to nearest even."""
    b = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)


def sha256_file(p: str | Path) -> str:
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def cpu_workers() -> int:
    """CPUs this container may use: the cgroup v2 quota when one is set (RunPod pods see the host's CPUs), else the affinity mask."""
    n = len(os.sched_getaffinity(0))
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            n = min(n, max(1, int(quota) // int(period)))
    except (OSError, ValueError):
        pass
    return max(1, n - 1)


def cc_major() -> int:
    import torch

    return torch.cuda.get_device_capability()[0]


def gate(min_driver: int, want_cc: str, want_sms: int) -> dict[str, Any]:
    """The device gate: the driver, compute capability and SM count against what the script wants, and torch built for the card."""
    import torch

    q = run(["nvidia-smi", "--query-gpu=driver_version,name,compute_cap", "--format=csv,noheader"]).stdout.strip().splitlines()
    driver, name, cc = (x.strip() for x in q[0].split(","))
    p = torch.cuda.get_device_properties(0)
    rec = {"driver": driver, "name": name, "compute_cap": cc, "torch_capability": f"{p.major}.{p.minor}", "sms": int(p.multi_processor_count),
           "torch_arch_list": torch.cuda.get_arch_list(), "want": {"min_driver": min_driver, "cc": want_cc, "sms": want_sms}}
    # a card runs kernels built for an earlier minor of its own major (a 10.3 card runs torch's sm_100 build)
    minors = [int(m.group(1)) for a in rec["torch_arch_list"] if (m := re.fullmatch(rf"sm_{p.major}(\d)", a))]
    rec["checks"] = {"driver": int(driver.split(".")[0]) >= min_driver, "cc": cc == want_cc and rec["torch_capability"] == want_cc,
                     "sms": rec["sms"] == want_sms, "torch_kernels": any(m <= p.minor for m in minors)}
    rec["ok"] = all(rec["checks"].values())
    return rec


def environment() -> dict[str, Any]:
    """The record's `environment`: Python, torch, CUDA, the device, and vLLM's and Triton's versions."""
    import torch

    env = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(0),
           "capability": ".".join(map(str, torch.cuda.get_device_capability(0)))}
    for mod in ("vllm", "triton"):
        try:
            env[mod] = __import__(mod).__version__
        except Exception as e:  # noqa: BLE001
            env[mod] = f"unavailable: {e}"[:160]
    return env
