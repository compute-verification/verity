"""What the GPU capture scripts in this directory share.  torch is imported where a helper runs, so the CPU tests and the
compare phases import this module without it."""
from __future__ import annotations

import traceback
from pathlib import Path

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
