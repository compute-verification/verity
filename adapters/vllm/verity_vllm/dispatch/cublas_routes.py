"""cuBLAS's route at each GEMM shape on this GPU (`probe_routes`) and the conditions those routes were read under
(`cublas_facts`): what a device pin (`device_pin`) records."""
from __future__ import annotations

import ctypes
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from verity_vllm.base import settings

__all__ = ["CUBLAS_ENV", "Unmodelled", "cublas_facts", "probe_routes"]


class Unmodelled(ValueError):
    """A shape whose cuBLAS route no one route of the catalog models."""


#: the workspace variables cuBLAS and cuBLASLt size their workspaces by, which move their routes
CUBLAS_ENV = ("CUBLAS_WORKSPACE_CONFIG", "CUBLASLT_WORKSPACE_SIZE")


def _unavailable(e: BaseException) -> str:
    return f"unavailable: {type(e).__name__}: {e}"[:200]


def _mapped_library(prefix: str, maps: str) -> str:
    """The one file named `prefix`* that `maps` (a /proc/<pid>/maps) lists: the library torch loaded, never the linker's search order,
    which can name another CUDA install's library than the one the GEMMs run."""
    files = {f[-1] for f in (ln.split() for ln in Path(maps).read_text().splitlines()) if len(f) >= 6}
    got = sorted(f for f in files if f.rsplit("/", 1)[-1].startswith(prefix))
    if len(got) != 1:
        raise LookupError(f"{len(got)} {prefix}* mapped {got}")
    return got[0]


def cublas_versions(maps: str = "/proc/self/maps") -> dict[str, Any]:
    """The cuBLAS and cuBLASLt this process maps, by their public API (`cublasGetProperty`'s major, minor and patch level, the
    number `cublasGetVersion` returns; `cublasLtGetVersion`), without a handle or a device."""
    out: dict[str, Any] = {}
    try:
        path = _mapped_library("libcublas.so", maps)
        lib = ctypes.CDLL(path)
        lib.cublasGetProperty.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        parts = [ctypes.c_int() for _ in range(3)]                                  # MAJOR_VERSION, MINOR_VERSION, PATCH_LEVEL
        if any(lib.cublasGetProperty(i, ctypes.byref(p)) for i, p in enumerate(parts)):
            raise RuntimeError("cublasGetProperty returned an error status")
        out["cublas_library"], out["cublas_version"] = path, parts[0].value * 10000 + parts[1].value * 100 + parts[2].value
    except Exception as e:                                                          # noqa: BLE001 -- named, never guessed
        out["cublas_library"] = out["cublas_version"] = _unavailable(e)
    try:
        lt = ctypes.CDLL(_mapped_library("libcublasLt.so", maps))
        lt.cublasLtGetVersion.restype = ctypes.c_size_t
        out["cublaslt_version"] = int(lt.cublasLtGetVersion())
    except Exception as e:                                                          # noqa: BLE001
        out["cublaslt_version"] = _unavailable(e)
    return out


def _cublas_facts(env: dict[str, Any]) -> dict[str, Any]:
    """What decides this process's cuBLAS routes beside the launch's shape, each read as the route pin's scan read it (the keys of
    `bf16_gemm_check.ROUTE_CONDITIONS`), with the cuBLASLt version and the library's path beside them."""
    out: dict[str, Any] = {}
    try:
        import torch  # type: ignore
    except Exception as e:                                                          # noqa: BLE001
        return {"torch": _unavailable(e)} | cublas_versions() | {"env": env}
    m = torch.backends.cuda.matmul
    reads: dict[str, Callable[[], Any]] = {
        "device": torch.cuda.get_device_name, "compute_capability": lambda: list(torch.cuda.get_device_capability()),
        "multiprocessors": lambda: int(torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count),
        "torch": lambda: str(torch.__version__),
        "allow_fp16_reduced_precision_reduction": lambda: repr(m.allow_fp16_reduced_precision_reduction),
        "allow_bf16_reduced_precision_reduction": lambda: repr(m.allow_bf16_reduced_precision_reduction),
        "preferred_blas_library": lambda: str(torch.backends.cuda.preferred_blas_library())}
    for k, read in reads.items():
        try:
            out[k] = read()
        except Exception as e:                                                      # noqa: BLE001
            out[k] = _unavailable(e)
    return out | cublas_versions() | {"env": env}


def probe_routes(shapes: list[list[int]], out_dtype: str = "bf16") -> dict[str, Any]:
    """cuBLAS's route at each (M, K, N) on this GPU, read from the words of `torch.mm(x, w.t(), out=y)` as the served wrapper calls
    it (W rows past the probe's zero): x all ones against `bf16_gemm_check.splitk_count_probe`'s rows reads the split counts a
    partition could have (`fit_cublas_split_k`); of the routes those leave (`cublas_routes_at`), the one whose twin
    (`cublas_route_rows`) computes every word of `route_probe_rows`' spread and cancelling rows (sampled from the generator of
    seed (M, K, N)) is the route, and none or more than one is refused, naming each route's missed words.  A shape
    `splitk_count_probe` builds no rows for is refused with the builder's reason.  ``out_dtype="f32"`` probes the f32-output launch
    the router gate runs (`torch.mm(x, w.t(), out_dtype=torch.float32)`), whose routes are the unsplit chain and the f32
    split-K."""
    import torch

    from op_circuits.registry import bf16_gemm_check as BC

    def to(a: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(a.view(np.int16)).view(torch.bfloat16).cuda()

    def mm(M: int, K: int, N: int, x: np.ndarray, rows: np.ndarray) -> np.ndarray:
        w = torch.zeros((N, K), dtype=torch.bfloat16, device="cuda")
        w[:len(rows)] = to(rows)
        if f32:
            return torch.mm(to(x), w.t(), out_dtype=torch.float32)[:, :len(rows)].cpu().numpy().view(np.uint32)
        y = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")
        torch.mm(to(x), w.t(), out=y)
        return y[:, :len(rows)].cpu().view(torch.int16).numpy().view(np.uint16)

    def twin(r: dict[str, Any], a: np.ndarray, w: np.ndarray) -> np.ndarray:
        if not f32:
            return BC.cublas_route_rows(r, a, w)
        return BC.f32out_rows(a, w) if r["kernel"] == "nosplit" else BC.cublas_splitk_rows(a, w, int(r["SPLIT_K"]), out="f32")

    if out_dtype not in ("bf16", "f32"):
        raise ValueError(f"out_dtype {out_dtype!r}: bf16 or f32")
    f32 = out_dtype == "f32"

    out: dict[str, Any] = {}
    for M, K, N in shapes:
        try:
            probe = BC.splitk_count_probe(K, N)
        except ValueError as e:
            raise Unmodelled(f"cuBLAS at M={M} K={K} N={N}: {e}") from e
        x = np.full((M, K), 0x3F80, np.uint16)
        fits = BC.fit_cublas_split_k(x[:1], probe, mm(M, K, N, x, probe)[:1], out=out_dtype)
        rows = sorted({0, M // 2, M - 1})
        tests = [(xr[rows], w, mm(M, K, N, xr, w)[rows])
                 for xr, w in BC.route_probe_rows(M, K, min(N, 256), np.random.default_rng([M, K, N]))]
        routes = [{"kernel": "nosplit"}, *({"kernel": "splitk", "SPLIT_K": s} for s in fits)] if f32 else BC.cublas_routes_at(fits)
        missed = {json.dumps(r): sum(int(np.count_nonzero(np.asarray(twin(r, a, w)).view(y.dtype) != y)) for a, w, y in tests)
                  for r in routes}
        exact = [r for r, n in missed.items() if n == 0]
        if len(exact) != 1:
            raise Unmodelled(f"cuBLAS at M={M} K={K} N={N}: words missed by each route {missed}: no one route models it")
        out[f"{M},{K},{N}"] = json.loads(exact[0])
    return {"device": torch.cuda.get_device_name(), "versions": {"torch": torch.__version__, "cuda": torch.version.cuda},
            "routes": out}


def cublas_facts() -> dict[str, Any]:
    """This process's cuBLAS route conditions (`_cublas_facts`) under its workspace variables."""
    return _cublas_facts({k: settings.raw(k) for k in CUBLAS_ENV})
