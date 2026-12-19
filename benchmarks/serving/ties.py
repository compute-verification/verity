"""The canonical DSA top-k selectors (`dsa_topk.extension`, through the plugin's wrappers) on logits full of ties, at
GLM-5.3's indexer's k = 2048: serving's ``ties`` phase.

    python ties.py --out DIR --ext BUILD [--tag T] [--dists LIST]

Each case runs `RUNS` times eagerly and as often replayed from a CUDA graph, every output against
`dsa_topk.reference_rows`, and the pin's own op beside it. Writes ``DIR/ties.TAG.json`` with each case's digest and whether
every other ``ties.*.json`` in DIR has the same digests; exits 1 unless every output is the reference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import zlib
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "adapters" / "vllm" / "serving_kernels" / "dsa_topk"))
import dsa_topk

K = 2048
WS = 1024 * 1024  # vLLM's RADIX_TOPK_WORKSPACE_SIZE
DEV = torch.device("cuda")


def real_ops() -> SimpleNamespace:
    """vLLM's ops, ``cooperative_topk`` on a device with no image of it the ``persistent_topk`` call the plugin makes
    in its place (`dsa_topk.cooperative_built`)."""
    real = SimpleNamespace(**{op: getattr(torch.ops._C, op) for op in dsa_topk.OPS})
    if not dsa_topk.cooperative_built(DEV):
        p = real.persistent_topk
        real.cooperative_topk = lambda x, ln, o, ws, k, msl: p(x, ln, o, ws, k, x.shape[1])
    return real


def _gen(seed: int) -> torch.Generator:
    g = torch.Generator(device=DEV)
    g.manual_seed(seed)
    return g


def logits(dist: str, rows: int, cols: int, seed: int) -> torch.Tensor:
    """The case's logits: ``randn`` (no ties), ``bf16`` (randn rounded to bf16: ties in the tail), ``int`` (32 values:
    a tie at the k-th of thousands of keys), ``relu`` (relu(randn - 2), the indexer's ReLU: under k keys above zero, so
    the k-th is a zero tied with most of the row), ``signed`` (relu's, with half its values negated, so its zeros are
    +0 and -0, and +-inf mixed in), ``edge`` (randn with NaN, +-0 and +-inf mixed in)."""
    g = _gen(seed)
    x = torch.randn(rows, cols, generator=g, device=DEV)
    if dist == "bf16":
        x = x.to(torch.bfloat16).float()
    elif dist == "int":
        x = torch.randint(0, 32, (rows, cols), generator=g, device=DEV).float()
    elif dist == "relu":
        x = torch.relu(x - 2.0)
    elif dist == "signed":
        u = torch.rand(rows, cols, generator=g, device=DEV)
        x = torch.relu(x - 2.0)
        x = torch.where(u < 0.5, -x, x)
        x = torch.where((u >= 0.9) & (u < 0.901), float("inf"), x)
        x = torch.where((u >= 0.901) & (u < 0.902), float("-inf"), x)
    elif dist == "edge":
        u = torch.rand(rows, cols, generator=g, device=DEV)
        x = torch.where(u < 0.01, float("nan"), x)
        x = torch.where((u >= 0.01) & (u < 0.03), 0.0, x)
        x = torch.where((u >= 0.03) & (u < 0.05), -0.0, x)
        x = torch.where((u >= 0.05) & (u < 0.051), float("inf"), x)
        x = torch.where((u >= 0.051) & (u < 0.052), float("-inf"), x)
    elif dist == "flat":
        x = torch.ones_like(x)
    elif dist == "steps":
        x = torch.randint(0, 4, (rows, cols), generator=g, device=DEV).float()
    elif dist == "near":
        x = torch.round(x * 4) / 4
    elif dist != "randn":
        raise ValueError(dist)
    return x


def lens(rows: int, lo: int, hi: int, seed: int) -> torch.Tensor:
    return torch.randint(lo, hi + 1, (rows,), generator=_gen(seed), device=DEV, dtype=torch.int32)


class Case:
    """One call of one op: ``call(ns, out)`` runs it from namespace ``ns``; ``lo``/``n`` are each row's keys."""

    def __init__(self, name: str, op: str, x: torch.Tensor, lo: torch.Tensor, n: torch.Tensor, call) -> None:
        self.name, self.op, self.x, self.lo, self.n, self.call = name, op, x, lo, n, call

    def run(self, ns) -> torch.Tensor:
        out = torch.full((self.x.shape[0], K), -7, dtype=torch.int32, device=DEV)
        self.call(ns, out)
        return out


def prefill(name: str, x: torch.Tensor, ks: torch.Tensor, ke: torch.Tensor) -> Case:
    def call(ns, out):
        ns.top_k_per_row_prefill(x, ks, ke, out, x.shape[0], x.stride(0), x.stride(1), K)
    return Case(name, "top_k_per_row_prefill", x, ks, ke - ks, call)


def causal(rows: int, prefix: int) -> tuple[torch.Tensor, torch.Tensor]:
    ke = prefix + 1 + torch.arange(rows, device=DEV, dtype=torch.int32)
    return torch.zeros_like(ke), ke


def length_op(name: str, op: str, x: torch.Tensor, ln: torch.Tensor) -> Case:
    ws = torch.zeros(WS, dtype=torch.uint8, device=DEV)
    msl = int(ln.max()) if op == "cooperative_topk" else x.shape[1]

    def call(ns, out):
        getattr(ns, op)(x, ln, out, ws, K, msl)
    n = ln.clamp(0, min(x.shape[1], msl) if op == "persistent_topk" else x.shape[1])
    return Case(name, op, x, torch.zeros_like(ln), n, call)


def digest(t: torch.Tensor) -> str:
    return hashlib.sha256(t.cpu().numpy().tobytes()).hexdigest()[:16]


def ext_ops(d: str):
    """The canonical selectors (`dsa_topk.extension`) of build directory ``d`` for this device; refused where none is built."""
    if not d:
        raise SystemExit(f"the canonical selectors: give --ext DIR or set {dsa_topk.EXT_ENV} (build_ext.py --out DIR)")
    ext = dsa_topk.extension(d)
    if ext(DEV) is None:
        raise SystemExit(f"{d}/manifest.json holds no build for compute capability {torch.cuda.get_device_capability(DEV)}")
    return ext


SHAPES = (("prefill", 256, 4096), ("prefill", 256, 16384), ("prefill", 256, 65536), ("prefill", 8, 200000),
          ("prefill", 4, 300000), ("persistent", 8, 4000), ("persistent", 8, 8192), ("persistent", 16, 20000),
          ("persistent", 16, 32768), ("persistent", 4, 65536), ("persistent", 4, 262144),
          ("persistent", 64, 20000), ("persistent", 128, 100000), ("persistent", 512, 32768),
          ("cooperative", 10, 50000))
DISTS = "flat,int,steps,near,bf16,relu,signed,edge"
RUNS = 3


def _graph(fn) -> torch.cuda.CUDAGraph:
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g


def ties(args) -> None:
    """The canonical selectors (`dsa_topk.extension`, through the plugin's wrappers) on `SHAPES` over logits full of
    ties: each case `RUNS` times eagerly and as often replayed from a CUDA graph, every output against
    `dsa_topk.reference_rows`, and the pin's own op beside it. Writes ``OUT/ties.TAG.json`` with each case's digest and
    whether every other ``ties.*.json`` in OUT has the same digests; exits 1 unless every output is the reference."""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    real = real_ops()
    ns = SimpleNamespace(**vars(real))
    canon = dsa_topk.install(ns, dsa_topk.Canon(fast=False), ext=ext_ops(args.ext))
    rows_out = []
    for di, dist in enumerate(args.dists.split(",")):
        for op, rows, n in SHAPES:
            seed = zlib.crc32(f"{dist}/{op}/{rows}/{n}".encode())
            x = logits(dist, rows, n, seed)
            if op == "prefill":
                case = prefill(f"prefill-{rows}x{n}", x, *causal(rows, n - rows))
            else:
                case = length_op(f"{op}-{rows}x{n}", f"{op}_topk", x, lens(rows, n // 2, n, seed))
            ref = dsa_topk.reference_rows(case.x, case.lo, case.n, K)
            o = torch.empty((rows, K), dtype=torch.int32, device=DEV)
            got = []
            for _ in range(RUNS):
                o.fill_(-7)
                case.call(ns, o)
                got.append(o.clone())
            g = _graph(lambda c=case: c.call(ns, o))
            for _ in range(RUNS):
                o.fill_(-7)
                g.replay()
                got.append(o.clone())
            pin = [case.run(real) for _ in range(RUNS)]
            torch.cuda.synchronize()
            r = {"case": case.name, "dist": dist, "long_rows": int((case.n > K).sum()),
                 "ref": all(torch.equal(t, ref) for t in got), "distinct": len({digest(t) for t in got}),
                 "digest": digest(got[0]), "pin_distinct": len({digest(t) for t in pin}),
                 "pin_ref": all(torch.equal(t, ref) for t in pin)}
            rows_out.append(r)
            print(json.dumps(r), flush=True)
            del g, x, case, ref, got, pin
        torch.cuda.empty_cache()
    digests = {f"{r['dist']}/{r['case']}": r["digest"] for r in rows_out}
    others = {f.name: json.loads(f.read_text())["digests"] == digests for f in sorted(out.glob("ties.*.json"))
              if f.name != f"ties.{args.tag}.json"}
    rec = {"tag": args.tag, "pid": os.getpid(), "device": torch.cuda.get_device_name(), "runs": RUNS,
           "canon": canon.record(), "rows": rows_out, "digests": digests, "same_as": others,
           "ok": all(r["ref"] and r["distinct"] == 1 for r in rows_out) and all(others.values())
           and all(canon.ext.values())}
    (out / f"ties.{args.tag}.json").write_text(json.dumps(rec, indent=1) + "\n")
    bad = [f"{r['dist']}/{r['case']}" for r in rows_out if not (r["ref"] and r["distinct"] == 1)]
    print(f"TIES {'OK' if rec['ok'] else 'FAIL'} {len(rows_out) - len(bad)} of {len(rows_out)} cases the reference, "
          f"{RUNS} eager and {RUNS} graph runs each; pin's op off the reference in "
          f"{sum(not r['pin_ref'] for r in rows_out)}, varying in {sum(r['pin_distinct'] > 1 for r in rows_out)}; "
          f"same as {others}; bad {bad[:20]}", flush=True)
    if not rec["ok"]:
        raise SystemExit(1)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", required=True)
    p.add_argument("--tag", default="0")
    p.add_argument("--dists", default=DISTS)
    p.add_argument("--ext", default=dsa_topk.ext_setting(),
                   help=f"the canonical selectors' build directory (build_ext.py --out; default ${dsa_topk.EXT_ENV})")
    args = p.parse_args()
    import vllm._custom_ops  # noqa: F401
    ties(args)


if __name__ == "__main__":
    main()
