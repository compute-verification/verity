"""The served CUDA RMSNorm kernels on cc 9.0 or cc 10.3, word-for-word against their registered models.

Runs vLLM d9105ea80's default (non-batch-invariant) BF16 ``rms_norm_kernel`` and width-8
``fused_add_rms_norm_kernel`` at M in {1,42,43,64,256,2048}, hidden widths 6144 and 7168.
Every normed and residual word is checked twice for determinism and against the numpy twins.
Each launch's block size comes from `--launch`: `profiler`, the CUDA profiler trace's grid/block and kernel symbol; or `words`,
where the profiler has no launch events (a B300 under confidential computing): the dispatch rule (`M.launch_block`) names the
block and the words decide it, the registered block's model exact on every row and every other `candidate_blocks` model missing
some (`dispatch`).  vLLM runs at its defaults, as it serves:
`engine.env.served_defaults` clears every switch the process inherited, and `served` reads back the two vLLM's RMSNorm reads,
both of which the verdict needs off.  The SASS comes from `--sass`: `build`, the reproduction (`cuda_rmsnorm_sass.cu`, `sass`)
compiled for sm_90 with a served engine's toolchain (`toolchain`); or `served`, the cubin of the installed vLLM library the
driver loads on this device (`served_sass`).

Exit 0 is GO, 1 is NO-GO, and 3 is a device-gate failure.

    cd adapters/vllm
    python tests/properties/glm53_cuda_rmsnorm_capture_gpu.py --out DIR --scratch /tmp \\
      --want-cc 9.0 --want-sms 132 --min-driver 575
    python tests/properties/glm53_cuda_rmsnorm_capture_gpu.py --out DIR --scratch /tmp \\
      --want-cc 10.3 --want-sms 148 --launch words --sass served
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from tests.properties import fa2_target_capture_gpu as C
from verity_vllm.definitions.numerics import cuda_rmsnorm_rows as R
from verity_vllm.definitions.numerics import derived_rows as D
from verity_vllm.definitions.registry import cuda_rmsnorm as M
from verity_vllm.definitions.registry import prims as P
from verity_vllm.engine.env import served_defaults
from verity_vllm import settings
from verity_vllm.records.property_record import seal as seal_record

SCHEMA = "verity-vllm/glm53-cuda-rmsnorm-capture/v2"
RECORD = "glm53_cuda_rmsnorm_capture.json"
MS = (1, 42, 43, 64, 256, 2048)
WIDTHS = (6144, 7168)
EPS_BY_WIDTH = {6144: 1e-5, 7168: 1e-6}
KINDS = ("rms_norm", "fused_add_rms_norm")
SASS_SOURCE = Path(__file__).with_name("cuda_rmsnorm_sass.cu")


def _u16(t) -> np.ndarray:
    import torch

    return t.detach().view(torch.int16).cpu().numpy().view(np.uint16).copy()


def _tensor(words: np.ndarray):
    import torch

    return torch.from_numpy(np.ascontiguousarray(words, dtype=np.uint16).view(np.int16)).view(torch.bfloat16).cuda()


def _bf16(a: np.ndarray) -> np.ndarray:
    return (np.ascontiguousarray(a, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)


def special_rows(n: int, seed: int) -> np.ndarray:
    """Rows covering zero, subnormal, overflow, infinity, NaN, cancellation and reduction-sensitive magnitudes."""
    rng = np.random.default_rng(seed)
    rows = [
        np.zeros(n, np.uint16),
        np.full(n, 0x0001, np.uint16),
        np.full(n, 0x0080, np.uint16),
        np.full(n, 0x7F7F, np.uint16),
        np.tile(np.array([0x0000, 0x8000, 0x3F80, 0xBF80], np.uint16), n // 4),
    ]
    for word in (0x7F80, 0xFF80, 0x7FC1):
        row = _bf16(rng.standard_normal(n).astype(np.float32))
        row[17] = word
        rows.append(row)
    # Dynamic-range rows distinguish reduction trees; alternating signs do not change squares but vary the epilogue.
    for lo, hi in ((-20, 20), (-60, 30), (-12, 8), (-3, 3)):
        x = rng.standard_normal(n).astype(np.float32) * np.exp2(rng.integers(lo, hi + 1, n)).astype(np.float32)
        rows.append(_bf16(x))
    return np.stack(rows)


def operands(m: int, n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = _bf16(rng.standard_normal((m, n)).astype(np.float32) *
              np.exp2(rng.integers(-8, 9, (m, 1))).astype(np.float32))
    res = _bf16(rng.standard_normal((m, n)).astype(np.float32) *
                np.exp2(rng.integers(-8, 9, (m, 1))).astype(np.float32))
    planted = special_rows(n, seed + 1)
    k = min(m, len(planted))
    x[:k], res[:k] = planted[:k], planted[::-1][:k]
    w = _bf16((1.0 + 0.1 * rng.standard_normal(n)).astype(np.float32))
    w[:8] = np.array([0x0000, 0x8000, 0x0001, 0x0080, 0x3F80, 0xBF80, 0x7F80, 0x7FC1], np.uint16)
    return x, res, w


def _profiler_launch(trace: Path, needle: str) -> dict[str, Any]:
    events = json.loads(trace.read_text()).get("traceEvents", [])
    found = [e for e in events if needle in str(e.get("name", "")) and
             ("kernel" in str(e.get("cat", "")).lower() or "block" in (e.get("args") or {}))]
    if not found:
        return {"found": False, "kernel": None, "grid": None, "block": None}
    event = found[-1]
    args = event.get("args") or {}

    def dim(name: str):
        value = next((v for k, v in args.items() if k.lower().replace(" ", "") == name), None)
        if isinstance(value, str):
            value = [int(x) for x in value.strip("[]()").replace(",", " ").split() if x.isdigit()]
        if isinstance(value, (list, tuple)):
            return [int(x) for x in value]
        return value

    return {"found": True, "kernel": event.get("name"), "grid": dim("grid"), "block": dim("block"),
            "args": {k: v for k, v in args.items() if any(q in k.lower() for q in ("grid", "block", "stream", "device"))}}


def sass(out: Path) -> dict[str, Any]:
    """Compile the pinned width-8 arithmetic for sm_90 and retain its SASS and operation census."""
    nvcc = shutil.which("nvcc") or os.path.join(settings.cuda_home(), "bin", "nvcc")
    cuobjdump = shutil.which("cuobjdump") or str(Path(nvcc).with_name("cuobjdump"))
    cubin, text = out / "cuda_rmsnorm_sm90.cubin", out / "cuda_rmsnorm_sm90.sass"
    flags = ["-O3", "-DNDEBUG", "-std=c++17", "-lineinfo", "--expt-relaxed-constexpr", "--expt-extended-lambda",
             "-gencode", "arch=compute_90,code=sm_90"]
    version = subprocess.run([nvcc, "--version"], capture_output=True, text=True)
    build = subprocess.run([nvcc, *flags, "-cubin", str(SASS_SOURCE), "-o", str(cubin)], capture_output=True, text=True)
    if build.returncode:
        return {"ok": False, "nvcc": version.stdout.strip().splitlines()[-1:], "flags": flags,
                "error": (build.stdout + build.stderr)[-2000:]}
    dump = subprocess.run([cuobjdump, "--dump-sass", str(cubin)], capture_output=True, text=True)
    text.write_text(dump.stdout)
    op_names = ("FFMA", "FADD", "SHFL", "MUFU.RSQ", "F2FP", "HADD2")
    ops = {op: len(re.findall(rf"\b{re.escape(op)}", dump.stdout)) for op in op_names}
    matches = list(re.finditer(r"Function\s*:\s*(\S+)", dump.stdout))
    kernels = sorted({match.group(1) for match in matches})
    ops_by_kernel = {}
    for i, match in enumerate(matches):
        body = dump.stdout[match.start() : matches[i + 1].start() if i + 1 < len(matches) else None]
        ops_by_kernel[match.group(1)] = {
            op: len(re.findall(rf"\b{re.escape(op)}", body)) for op in op_names
        }
    common = ("FFMA", "FADD", "SHFL", "MUFU.RSQ", "F2FP")
    return {"ok": dump.returncode == 0 and len(kernels) == 2 and
                  all(all(ops_by_kernel[k][op] > 0 for op in common) for k in kernels) and
                  ops_by_kernel.get("fused_add_rms_norm_bf16_v8", {}).get("HADD2", 0) > 0,
            "nvcc": version.stdout.strip().splitlines()[-1:], "flags": flags, "kernels": kernels, "ops": ops,
            "ops_by_kernel": ops_by_kernel,
            "cubin_sha256": hashlib.sha256(cubin.read_bytes()).hexdigest(), "sass": text.name,
            "error": dump.stderr[-1000:]}


SASS_OPS = ("FFMA", "FADD", "FMUL", "SHFL", "MUFU.RSQ", "F2FP", "HADD2")


def pick_elf(names: list[str], cc: str) -> str | None:
    """The cubin of `cuobjdump --list-elf` the driver loads on a cc `cc` device: sm_XY, sm_XYa or sm_XYf exactly, else the
    highest sm_XZ or sm_XZf of the same major with Z <= Y (an `a` cubin runs only on its own cc); None leaves the driver to JIT
    the PTX."""
    major, minor = (int(v) for v in cc.split("."))
    fits = []
    for name in names:
        m = re.search(r"\.sm_(\d+?)(\d)([af]?)\.cubin$", name)
        if not m or int(m.group(1)) != major or int(m.group(2)) > minor:
            continue
        if m.group(3) == "a" and int(m.group(2)) != minor:
            continue
        fits.append(((int(m.group(2)), {"a": 2, "": 1, "f": 0}[m.group(3)]), name))
    return max(fits)[1] if fits else None


def _arch(elf: str) -> str:
    return elf.rsplit(".", 2)[-2]


def sass_functions(text: str, keep: str) -> dict[str, str]:
    """The SASS body of each function of a listing whose mangled name matches the regex `keep`."""
    matches = list(re.finditer(r"Function\s*:\s*(\S+)", text))
    return {m.group(1): text[m.start(): matches[i + 1].start() if i + 1 < len(matches) else None]
            for i, m in enumerate(matches) if re.search(keep, m.group(1))}


def op_counts(body: str, ops: tuple[str, ...] = SASS_OPS) -> dict[str, int]:
    """Each op's count in a SASS body, and its FTZ forms (`ftz`)."""
    out = {op: len(re.findall(rf"\b{re.escape(op)}\b", body)) for op in ops}
    out["ftz"] = len(re.findall(r"\b(?:FFMA|FADD|FMUL|MUFU\.\w+)\.FTZ\b|\b(?:FFMA|FADD|FMUL)\.\w*FTZ", body))
    return out


#: the bf16 instantiations of vLLM's two RMSNorm kernels, by mangled name
RMSNORM_KERNELS = r"(?:15rms_norm_kernel|25fused_add_rms_norm_kernel)I.*BFloat16"


def _rmsnorm_functions(text: str) -> dict[str, dict[str, int]]:
    """Each bf16 `rms_norm_kernel` / `fused_add_rms_norm_kernel` instantiation of a SASS listing: its op counts and FTZ forms."""
    return {name: op_counts(body) for name, body in sass_functions(text, RMSNORM_KERNELS).items()}


def library_sass(library: str, cc: str, keep: str, work: Path) -> tuple[dict[str, Any], dict[str, str]]:
    """The SASS of the functions matching `keep` in the installed vLLM library `library` (``_C.abi3.so``) as a cc `cc` device
    runs them: the cubins of the arch `pick_elf` names, or, with none, the library's PTX through `ptxas` for sm_<cc> (the
    driver's JIT of the same PTX)."""
    import importlib.util

    spec = importlib.util.find_spec("vllm")
    lib = Path(spec.origin).with_name(library) if spec and spec.origin else None
    if lib is None or not lib.exists():
        return {"ok": False, "error": f"no vllm/{library} ({lib})"}, {}
    nvcc = shutil.which("nvcc") or os.path.join(settings.cuda_home(), "bin", "nvcc")
    cuobjdump = shutil.which("cuobjdump") or str(Path(nvcc).with_name("cuobjdump"))
    listing = subprocess.run([cuobjdump, "--list-elf", str(lib)], capture_output=True, text=True)
    elves = re.findall(r"(\S+\.cubin)\s*$", listing.stdout, re.M)
    chosen = pick_elf(elves, cc)
    rec: dict[str, Any] = {"library": str(lib), "library_sha256": hashlib.sha256(lib.read_bytes()).hexdigest(),
                           "elves": sorted({_arch(e) for e in elves}), "elf": chosen}
    work.mkdir(parents=True, exist_ok=True)
    found: dict[str, str] = {}
    if chosen:
        rec["source"] = "cubin"
        for e in [e for e in elves if _arch(e) == _arch(chosen)]:
            subprocess.run([cuobjdump, "-xelf", e, str(lib)], cwd=work, capture_output=True, text=True)
            found.update(sass_functions(subprocess.run([cuobjdump, "-sass", str(work / e)], capture_output=True,
                                                       text=True).stdout, keep))
            (work / e).unlink(missing_ok=True)
    else:
        rec["source"] = "ptx-jit-ptxas"
        ptxas = str(Path(nvcc).with_name("ptxas"))
        subprocess.run([cuobjdump, "-xptx", "all", str(lib)], cwd=work, capture_output=True, text=True)
        for ptx in sorted(work.glob("*.ptx")):
            if re.search(keep, ptx.read_text(errors="ignore")):
                cubin = ptx.with_suffix(".cubin")
                subprocess.run([ptxas, f"-arch=sm_{cc.replace('.', '')}", "-O3", str(ptx), "-o", str(cubin)],
                               capture_output=True, text=True)
                found.update(sass_functions(subprocess.run([cuobjdump, "-sass", str(cubin)], capture_output=True,
                                                           text=True).stdout, keep))
                cubin.unlink(missing_ok=True)
            ptx.unlink()
    rec["ok"] = bool(found)
    return rec, found


#: the IEEE `div.rn.f32` slow path ptxas calls: MUFU.RCP, then a subnormal result rounded three ways; its FTZ forms act only on
#: operands it has scaled into the normal range, on infinity tests and on a NaN operand, so they change no word
DIV_RN_SLOW_PATH = ("MUFU.RCP", "FFMA.RZ", "FFMA.RM", "FFMA.RP", "RET.REL")


def split_calls(body: str) -> tuple[str, list[str]]:
    """A SASS body's own code, and each subroutine its CALL.REL instructions reach (from each target to the next one)."""
    def addr(line: str) -> int | None:
        m = re.match(r"\s+/\*([0-9a-f]{4,})\*/", line)
        return int(m.group(1), 16) if m else None

    lines = body.splitlines(keepends=True)
    targets = sorted({int(t, 16) for t in re.findall(r"CALL\.REL(?:\.NOINC)?\s+(0x[0-9a-f]+)", body)})
    if not targets:
        return body, []
    main = "".join(line for line in lines if (a := addr(line)) is None or a < targets[0])
    ends = [*targets[1:], 1 << 62]
    return main, ["".join(line for line in lines if (a := addr(line)) is not None and t <= a < e) for t, e in zip(targets, ends)]


def served_sass(out: Path, cc: str) -> dict[str, Any]:
    """The installed vLLM's bf16 RMSNorm kernels as this cc runs them (`library_sass` of ``_C.abi3.so``, else of
    ``_C_stable_libtorch.abi3.so``, where a stable-ABI build puts them): GO needs both kernels, each with its square chain
    fused (FFMA), MUFU.RSQ and F2FP and no FTZ form in its own code, and each subroutine it calls free of FTZ forms (the 64-bit
    integer division) or the `div.rn.f32` slow path (`DIV_RN_SLOW_PATH`)."""
    for library in ("_C.abi3.so", "_C_stable_libtorch.abi3.so"):
        rec, found = library_sass(library, cc, RMSNORM_KERNELS, out / "served_sass")
        if found:
            break
    (out / "served_sass").mkdir(parents=True, exist_ok=True)
    (out / "served_sass" / "rmsnorm.sass").write_text("".join(found.values()))
    functions: dict[str, dict[str, Any]] = {}
    for name, body in found.items():
        main, callees = split_calls(body)
        functions[name] = {**op_counts(main), "callees": [{**op_counts(c), "div_rn_slow_path": all(t in c for t in DIV_RN_SLOW_PATH)}
                                                          for c in callees]}
    pure = {k: v for k, v in functions.items() if "25fused_add" not in k}
    fused = {k: v for k, v in functions.items() if "25fused_add" in k}
    rec.update({"functions": functions, "sass": "served_sass/rmsnorm.sass"})
    rec["ok"] = bool(pure and fused and all(v["FFMA"] > 0 and v["MUFU.RSQ"] > 0 and v["F2FP"] > 0 and v["ftz"] == 0
                                            and all(c["ftz"] == 0 or c["div_rn_slow_path"] for c in v["callees"])
                                            for v in functions.values()))
    return rec


def candidate_blocks(n: int, *, fused: bool) -> list[int]:
    """The block sizes the words must tell apart: powers of two from 32 and the row's own limit, each within the kernel's limit."""
    limit = min(n if fused else n // M.VECTOR, M.LARGE_BLOCK)
    return sorted({b for b in (32, 64, 128, 256, 512, 1024, limit) if b <= limit})


#: the probe rows' words: 2^10, whose square's half ulp each SMALL square stays under, so where a SMALL joins a sum holding a BIG
#: (the block's thread and tree) decides whether it counts
BIG, SMALL = 0x4480, 0x3E78


def _probe_row(n: int, rng: np.random.Generator) -> np.ndarray:
    x = np.where(rng.random(n) < rng.random(), SMALL, 0).astype(np.uint16)
    x[rng.choice(n, int(rng.integers(8, 64)), replace=False)] = BIG
    return x


def _scales(kind: str, x: np.ndarray, eps: float, blocks: list[int]) -> dict[int, np.ndarray]:
    w = np.full(x.shape[1], 0x3F80, np.uint16)
    if kind == "rms_norm":
        return {b: R.rms_norm_rows(x, w, eps, b)["scale"] for b in blocks}
    return {b: R.fused_add_rms_norm_rows(x, np.zeros_like(x), w, eps, b)["scale"] for b in blocks}


#: x words at 2^-60 (each mantissa) and w words in [1, 2): a TINY's square joins the sum only beside a BIG or SMALL square, which
#: absorbs it, so it moves no block's scale, while its output word can round apart under two scales
TINY: np.ndarray = (0x43 << 7) + np.arange(128, dtype=np.uint16)
W1: np.ndarray = 0x3F80 + np.arange(128, dtype=np.uint16)


def _apart(sa: int, sb: int) -> tuple[int, int] | None:
    """A (TINY, W1) pair whose output word differs under scales sa and sb, or None."""
    xf: np.ndarray = np.repeat(D.bf16_to_f32_words(TINY), len(W1))
    wf: np.ndarray = np.tile(D.bf16_to_f32_words(W1), len(TINY))

    def out(s: int) -> np.ndarray:
        return D.f2fp_bf16(D.mul_rn(D.mul_rn(xf, np.full(len(xf), s, np.uint32)), wf))

    hit = np.flatnonzero(out(sa) != out(sb))
    return (int(TINY[hit[0] // len(W1)]), int(W1[hit[0] % len(W1)])) if len(hit) else None


def dispatch_operands(kind: str, m: int, n: int, seed: int, rows: int = 64) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """x, residual (zero) and w of `rows` probe rows at which every candidate block's model but the dispatch rule's
    (`M.launch_block` at M = m) gives some other word: row 0 redrawn from the generator until each other block's f32 scale differs from the rule's
    and, per other block, a TINY at one of its zeros with a w word rounds apart under the two scales."""
    fused = kind != "rms_norm"
    eps, reg = EPS_BY_WIDTH[n], M.launch_block(m, n, fused=fused)
    blocks = candidate_blocks(n, fused=fused)
    others = [b for b in blocks if b != reg]
    rng = np.random.default_rng(seed)
    for _ in range(2000):
        x0 = _probe_row(n, rng)
        s = {b: int(v[0]) for b, v in _scales(kind, x0[None], eps, blocks).items()}
        if any(s[b] == s[reg] for b in others):
            continue
        pairs = {b: _apart(s[reg], s[b]) for b in others}
        if any(p is None for p in pairs.values()):
            continue
        w: np.ndarray = np.full(n, 0x3F80, np.uint16)
        at = rng.choice(np.flatnonzero(x0 == 0), len(others), replace=False)
        for i, b in zip(at, others):
            pair = pairs[b]
            assert pair is not None
            x0[i], w[i] = pair
        if all(int(v[0]) == s[b] for b, v in _scales(kind, x0[None], eps, blocks).items()):
            break
    else:
        raise RuntimeError(f"no probe row separates block {reg} at {kind} N={n}")
    x = np.stack([x0, *(_probe_row(n, rng) for _ in range(min(m, rows) - 1))])
    return x, np.zeros_like(x), w


def dispatch(kind: str, x: np.ndarray, res: np.ndarray, w: np.ndarray, eps: float, got: np.ndarray) -> dict[str, int]:
    """Missed words of each candidate block's model on probe rows x of a launch whose first len(x) rows' words are `got`."""
    fused = kind != "rms_norm"
    got = got[:len(x)]
    model = (lambda b: R.fused_add_rms_norm_rows(x, res, w, eps, b)["out"]) if fused else (
        lambda b: R.rms_norm_rows(x, w, eps, b)["out"])
    return {str(b): int(np.count_nonzero(model(b) != got)) for b in candidate_blocks(x.shape[1], fused=fused)}


def _profiled(kind: str, xw: np.ndarray, rw: np.ndarray, ww: np.ndarray, eps: float, trace: Path):
    import torch
    import vllm._custom_ops  # noqa: F401 -- registers torch.ops._C

    x, res, w = _tensor(xw), _tensor(rw), _tensor(ww)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
        if kind == "rms_norm":
            out = torch.empty_like(x)
            torch.ops._C.rms_norm(out, x, w, eps)
        else:
            out = x
            torch.ops._C.fused_add_rms_norm(out, res, w, eps)
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(trace))
    return _u16(out), _u16(res)


def _plain(kind: str, xw: np.ndarray, rw: np.ndarray, ww: np.ndarray, eps: float):
    import torch

    x, res, w = _tensor(xw), _tensor(rw), _tensor(ww)
    if kind == "rms_norm":
        out = torch.empty_like(x)
        torch.ops._C.rms_norm(out, x, w, eps)
    else:
        out = x
        torch.ops._C.fused_add_rms_norm(out, res, w, eps)
    torch.cuda.synchronize()
    return _u16(out), _u16(res)


def _alt_words(x: np.ndarray, w: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return D.f2fp_bf16(D.mul_rn(D.mul_rn(D.bf16_to_f32_words(x), scale[:, None]), D.bf16_to_f32_words(w)))


def alternatives(kind: str, x: np.ndarray, res: np.ndarray, w: np.ndarray, eps: float, block: int,
                 model: dict[str, np.ndarray]) -> dict[str, int]:
    """Word mismatches to the three nearby models the planted rows are required to refute."""
    n = x.shape[1]
    row = x if kind == "rms_norm" else model["residual"]
    # The batch-invariant block choice.  For fused this is still the width-8 tree, a conservative nearby alternative;
    # the actual BI generic kernel differs even earlier, at each thread's scalar ownership.
    bi_block = min(n // M.VECTOR if kind == "rms_norm" else n, M.LARGE_BLOCK)
    bi = (R.rms_norm_rows(x, w, eps, bi_block)["out"] if kind == "rms_norm" else
          R.fused_add_rms_norm_rows(x, res, w, eps, bi_block)["out"])

    xf = D.as_f32(D.bf16_to_f32_words(row)).astype(np.float64)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        linear_scale = D.as_u32((1.0 / np.sqrt((np.sum(xf * xf, axis=1) / n + eps).astype(np.float32))).astype(np.float32))
    linear = _alt_words(row, w, linear_scale)

    arg = D.add_rn(D.div_rn(R.cub_sum(
        R._pure_partials(D.bf16_to_f32_words(x), block) if kind == "rms_norm" else
        R._fused_partials(D.bf16_to_f32_words(model["residual"]), block)),
        np.full(len(x), P.bits_of(float(n)), np.uint32)), np.full(len(x), P.bits_of(eps), np.uint32))
    with np.errstate(invalid="ignore", divide="ignore"):
        sqrt_scale = D.as_u32((np.float32(1.0) / np.sqrt(D.as_f32(arg))).astype(np.float32))
    sqrt_div = _alt_words(row, w, sqrt_scale)
    return {"batch_invariant_block": int(np.count_nonzero(bi != model["out"])),
            "linear_f64_reduction": int(np.count_nonzero(linear != model["out"])),
            "sqrt_div_epilogue": int(np.count_nonzero(sqrt_div != model["out"]))}


def one_case(work: Path, kind: str, m: int, n: int, launch_from: str = "profiler") -> dict[str, Any]:
    eps = EPS_BY_WIDTH[n]
    x, res, w = operands(m, n, 100000 * n + 10 * m + (kind != "rms_norm"))
    block = M.launch_block(m, n, fused=kind != "rms_norm")
    trace = work / f"{kind}-m{m}-n{n}.json"
    got, got_res = _profiled(kind, x, res, w, eps, trace) if launch_from == "profiler" else _plain(kind, x, res, w, eps)
    again, again_res = _plain(kind, x, res, w, eps)
    model = (R.rms_norm_rows(x, w, eps, block) if kind == "rms_norm" else
             R.fused_add_rms_norm_rows(x, res, w, eps, block))
    if launch_from == "profiler":
        launch = _profiler_launch(trace, "rms_norm_kernel" if kind == "rms_norm" else "fused_add_rms_norm_kernel")
        block_x = launch["block"][0] if isinstance(launch.get("block"), list) and launch["block"] else launch.get("block")
        grid_x = launch["grid"][0] if isinstance(launch.get("grid"), list) and launch["grid"] else launch.get("grid")
        launch_ok = launch["found"] and block_x == block and grid_x == m
    else:
        px, pres, pw = dispatch_operands(kind, m, n, 7 * m + n)
        pgot, _ = _plain(kind, np.concatenate([px, x[len(px):]]), np.concatenate([pres, res[len(pres):]]), pw, eps)
        missed = dispatch(kind, px, pres, pw, eps, pgot)
        launch = {"from": "words", "rule": "launch_block", "missed_by_block": missed}
        launch_ok = missed.get(str(block)) == 0 and all(v > 0 for b, v in missed.items() if b != str(block))
    alt = alternatives(kind, x, res, w, eps, block, model)
    residual_ok = True if kind == "rms_norm" else np.array_equal(got_res, model["residual"])
    return {"kind": kind, "M": m, "N": n, "eps": eps, "block": block, "vector": M.VECTOR, "launch": launch,
            "launch_ok": bool(launch_ok),
            "words": int(got.size + (got_res.size if kind != "rms_norm" else 0)),
            "mismatch": int(np.count_nonzero(got != model["out"])),
            "residual_mismatch": 0 if residual_ok else int(np.count_nonzero(got_res != model["residual"])),
            "deterministic": np.array_equal(got, again) and
                             (kind == "rms_norm" or np.array_equal(got_res, again_res)),
            "alternatives": alt,
            "output_sha256": hashlib.sha256(got.tobytes()).hexdigest(),
            "residual_sha256": hashlib.sha256(got_res.tobytes()).hexdigest() if kind != "rms_norm" else None}


def toolchain() -> dict[str, str]:
    """A served engine's toolchain, which `sass` compiles with: `CUDA_HOME` and its `bin` on
    `PATH` after the interpreter's directory, as `pipeline.row_driver` sets them."""
    env = {"CUDA_HOME": settings.cuda_home(),
           "PATH": f"{os.path.dirname(sys.executable)}:{os.path.join(settings.cuda_home(), 'bin')}:{os.environ.get('PATH', '')}"}
    os.environ.update(env)
    return env


def served() -> dict[str, Any]:
    """The switches vLLM's RMSNorm reads, as vLLM read them: batch invariance (`RMSNorm.forward_cuda` takes
    `rms_norm_batch_invariant` under it, layernorm.py:96-115) and Oink (first in the circuit ops' priority under it, platforms/cuda.py:
    736-745), both off at vLLM's defaults."""
    import vllm.envs as envs

    rec: dict[str, Any] = {k: bool(getattr(envs, k)) for k in ("VLLM_BATCH_INVARIANT", "VLLM_USE_OINK_OPS")}
    rec["ok"] = not rec["VLLM_BATCH_INVARIANT"] and not rec["VLLM_USE_OINK_OPS"]
    return rec


def _verdict(doc: dict[str, Any]) -> bool:
    cases = doc.get("cases") or []
    refuted = {name: sum(c["alternatives"][name] for c in cases) for name in (
        "batch_invariant_block", "linear_f64_reduction", "sqrt_div_epilogue")}
    return bool(doc.get("gate", {}).get("ok") and doc.get("served", {}).get("ok") is True and doc.get("sass", {}).get("ok") and
                len(cases) == len(KINDS) * len(MS) * len(WIDTHS) and
                all(c["launch_ok"] and c["mismatch"] == c["residual_mismatch"] == 0 and c["deterministic"] and
                    all(v >= 0 for v in c["alternatives"].values()) for c in cases) and
                all(v > 0 for v in refuted.values()) and not doc.get("errors"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--scratch", default=None)
    ap.add_argument("--want-cc", default="9.0")
    ap.add_argument("--want-sms", type=int, default=132)
    ap.add_argument("--min-driver", type=int, default=575)
    ap.add_argument("--launch", choices=("profiler", "words"), default="profiler",
                    help="launch evidence: the profiler trace, or the dispatch rule decided by the words")
    ap.add_argument("--sass", choices=("build", "served"), default="build",
                    help="SASS: the sm_90 reproduction build, or the installed vllm/_C.abi3.so's cubin for this device")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cleared = served_defaults()
    gate = C.gate(a.min_driver, a.want_cc, a.want_sms)
    if not gate["ok"]:
        print(f"GLM53-CUDA-RMSNORM GATE-FAIL {gate}")
        return 3
    doc: dict[str, Any] = {"schema": SCHEMA, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                           "argv": sys.argv, "gate": gate, "env": toolchain(), "env_cleared": cleared, "served": served(),
                           "launch_from": a.launch, "cases": [], "errors": {}}
    doc["sass"] = sass(out) if a.sass == "build" else served_sass(out, a.want_cc)
    print(f"[cuda-rmsnorm] served {json.dumps(doc['served'])} cleared {sorted(cleared)} sass ok={doc['sass']['ok']} "
          f"nvcc={doc['sass'].get('nvcc')} error={doc['sass'].get('error', '')[:600]}")
    with tempfile.TemporaryDirectory(dir=a.scratch) as td:
        work = Path(td)
        for n in WIDTHS:
            for m in MS:
                for kind in KINDS:
                    key = f"{kind}/M{m}/N{n}"
                    try:
                        case = one_case(work, kind, m, n, a.launch)
                        doc["cases"].append(case)
                        print(f"[cuda-rmsnorm] {key} block={case['block']} mismatch={case['mismatch']} "
                              f"residual={case['residual_mismatch']} deterministic={case['deterministic']} launch={case['launch_ok']}")
                    except Exception as e:  # noqa: BLE001 -- preserve every case error in the record
                        doc["errors"][key] = f"{type(e).__name__}: {e}"
                        print(f"[cuda-rmsnorm] {key}: {doc['errors'][key]}", file=sys.stderr)
    sealed = seal_record(doc, _verdict(doc))
    (out / RECORD).write_text(json.dumps(sealed, indent=1) + "\n")
    verdict = "GO" if sealed["ok"] else "NO-GO"
    print(f"GLM53-CUDA-RMSNORM {verdict} served={doc['served']['ok']} sass={doc['sass']['ok']} cases={len(doc['cases'])} "
          f"errors={len(doc['errors'])} digest={sealed['digest']}")
    return 0 if sealed["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
