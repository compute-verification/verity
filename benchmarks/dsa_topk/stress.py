"""The DSA top-k stress and timing on one GPU, at GLM-5.3's indexer shapes (k = 2048).

``stress.py check --out DIR --tag T [--reps R]`` runs each case (an op, its shape, a distribution of logits) R times
unpatched (vLLM's op) and R times canonical (the op under `dsa_topk.install`), every other repetition beside a GEMM on a
second stream, and writes ``DIR/check.T.json``: each repetition's output digest; whether the canonical output equals
`dsa_topk.reference_rows`; whether each unpatched output selects the reference's set up to keys tied at the k-th (the
keys above it all, and the rest from the tied keys, each once); whether the rows of at most k keys are byte for byte the
unpatched ones; and the pass's counters. ``stress.py compare DIR`` reads every ``check.*.json`` and writes
``DIR/summary.json``: per case the distinct digests unpatched and canonical across all processes and repetitions.
``stress.py time --out DIR`` writes ``DIR/time.json``: the median time of the op, the pass alone and both, by CUDA
events, at decode and prefill shapes. ``stress.py plugin --out DIR``, in a process whose ``PYTHONPATH`` holds the site
`dsa_topk.site` wrote and with ``VERITY_DSA_TOPK=canonical``, loads the plugin as vLLM does (``load_general_plugins``)
and runs each case through the indexer's own entry points (``vllm._custom_ops`` for the prefill and decode selectors,
``torch.ops._C`` for the other two), writing ``DIR/plugin.json``: which ops the plugin wrapped, the wrapper's calls per
op, and per case whether its outputs agree with each other and with the reference. ``stress.py nondet --out DIR`` runs
each unpatched selector many times on one input and writes ``DIR/nondet.json``: per case the rows whose set, or only
whose order, varies between runs, and whether a varying set has a tie across the k-th key (`nondet`). ``stress.py
share --out DIR`` writes ``DIR/share.json``: the pass's added time beside the indexer's logits and selector at served
prefill and decode shapes (`share`). On a device the pin built no ``cooperative_topk`` for, every mode's
``cooperative_topk`` is the ``persistent_topk`` call the plugin makes there (`real_ops`).
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import platform
import sys
import zlib
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "adapters" / "vllm" / "serving_kernels" / "dsa_topk"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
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


def decode(name: str, x: torch.Tensor, seq_lens: torch.Tensor, next_n: int) -> Case:
    rows = x.shape[0]

    def call(ns, out):
        ns.top_k_per_row_decode(x, next_n, seq_lens, out, rows, x.stride(0), x.stride(1), K)
    if seq_lens.dim() == 2:
        n = seq_lens.reshape(-1).clamp(min=0)
    else:
        r = torch.arange(rows, device=DEV)
        n = (seq_lens[r // next_n] - next_n + r % next_n + 1).clamp(min=0)
    return Case(name, "top_k_per_row_decode", x, torch.zeros_like(n), n.clamp(max=x.shape[1]), call)


def cases(dist: str, seed: int) -> list[Case]:
    """GLM-5.3's: k = 2048 of up to about 33K keys a row; prefill calls of up to about 8K rows."""
    out = []
    x = logits(dist, 8192, 32768, seed)
    out.append(prefill("prefill-8192x32768-causal", x, *causal(8192, 32768 - 8192)))
    x = logits(dist, 4096, 4096, seed + 1)
    out.append(prefill("prefill-4096-causal-from-0", x, *causal(4096, 0)))
    # two sequences packed in one call: the second's keys start at column 3000
    x = logits(dist, 8000, 8000, seed + 2)
    ks, ke = causal(8000, 0)
    ks[3000:] = 3000
    ke[3000:] = 3000 + torch.arange(1, 5001, device=DEV, dtype=torch.int32)
    out.append(prefill("prefill-packed-3000+5000", x, ks, ke))
    for rows in (1, 16, 64):
        x = logits(dist, rows, 65536, seed + 10 + rows)
        out.append(length_op(f"cooperative-{rows}", "cooperative_topk", x, lens(rows, 1000, 33000, seed + rows)))
    for rows in (128, 512):
        x = logits(dist, rows, 65536, seed + 20 + rows)
        out.append(length_op(f"persistent-{rows}", "persistent_topk", x, lens(rows, 1000, 33000, seed + rows)))
    x = logits(dist, 32, 65536, seed + 30)
    out.append(decode("decode-32-2d", x, lens(32, 1000, 33000, seed + 31).reshape(32, 1), 1))
    x = logits(dist, 32, 65536, seed + 40)
    out.append(decode("decode-16x2-1d", x, lens(16, 1000, 33000, seed + 41), 2))
    return out


class Busy:
    """A GEMM on a second stream, overlapping the next op on the current one."""

    def __init__(self) -> None:
        self.stream = torch.cuda.Stream()
        self.a = torch.randn(8192, 8192, device=DEV, dtype=torch.bfloat16)

    def __enter__(self):
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            for _ in range(3):
                self.a @ self.a
        return self

    def __exit__(self, *exc):
        torch.cuda.current_stream().wait_stream(self.stream)


def digest(t: torch.Tensor) -> str:
    return hashlib.sha256(t.cpu().numpy().tobytes()).hexdigest()[:16]


def up_to_ties(case: Case, got: torch.Tensor, ref: torch.Tensor) -> dict:
    """Whether each long row of ``got`` selects the reference's keys above the k-th all, and the rest from the keys
    tied at the k-th, each index once; and whether the short rows equal ``ref``."""
    long = case.n > K
    short_ok = bool((got[~long] == ref[~long]).all())
    if not bool(long.any()):
        return {"long_rows": 0, "set_ok": True, "short_ok": short_ok}
    x, lo, n = case.x[long], case.lo[long].long(), case.n[long].long()
    g, r = got[long].long(), ref[long].long()
    in_range = bool(((g >= 0) & (g < n[:, None])).all())
    gs = g.clamp(min=0).sort(dim=1).values
    unique = bool((gs[:, 1:] != gs[:, :-1]).all())
    key = dsa_topk.keys(x)
    kg = key.gather(1, (lo[:, None] + g.clamp(min=0)).clamp(max=x.shape[1] - 1))
    kr = key.gather(1, lo[:, None] + r)
    tau = kr.min(dim=1, keepdim=True).values
    rel = torch.arange(x.shape[1], device=DEV)[None, :] - lo[:, None]
    tied = ((key == tau) & (rel >= 0) & (rel < n[:, None])).sum(1)
    above = (kg > tau).sum(1) == (kr > tau).sum(1)
    at_least = (kg >= tau).all(1)
    rows_in = ((g >= 0) & (g < n[:, None])).all(1)
    rows_unique = (gs[:, 1:] != gs[:, :-1]).all(1)
    bad = ~(above & at_least & rows_in & rows_unique)
    return {"long_rows": int(long.sum()), "set_ok": in_range and unique and bool(above.all()) and bool(at_least.all()),
            "short_ok": short_ok, "rows_order_differs": int((g != gs).any(1).sum()),
            "rows_bad": {"out_of_range": int((~rows_in).sum()), "repeated": int((~rows_unique).sum()),
                         "missing_above": int((~above).sum()), "below_kth": int((~at_least).sum())},
            "bad_rows_n": n[bad][:8].tolist(), "rows_tie_straddles_kth": int(((kr == tau).sum(1) < tied).sum())}


def check(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    real = real_ops()
    canon_ns = SimpleNamespace(**vars(real))
    canon = dsa_topk.install(canon_ns)
    busy = Busy()
    record = {"tag": args.tag, "pid": os.getpid(), "host": platform.node(), "device": torch.cuda.get_device_name(),
              "torch": torch.__version__, "reps": args.reps, "cases": []}
    for di, dist in enumerate(args.dists.split(",")):
        for case in cases(dist, 1000 * di):
            ref = dsa_topk.reference_rows(case.x, case.lo, case.n, K)
            row = {"case": case.name, "op": case.op, "dist": dist, "rows": case.x.shape[0], "cols": case.x.shape[1],
                   "long_rows": int((case.n > K).sum()), "unpatched": [], "canonical": [], "canonical_ref": [],
                   "unpatched_vs_ref": []}
            before = canon.stats(case.x.device).clone()
            for rep in range(args.reps):
                for which, ns in (("unpatched", real), ("canonical", canon_ns)):
                    if rep % 2:
                        with busy:
                            got = case.run(ns)
                    else:
                        got = case.run(ns)
                    torch.cuda.synchronize()
                    row[which].append(digest(got))
                    if which == "canonical":
                        row["canonical_ref"].append(bool(torch.equal(got, ref)))
                    else:
                        row["unpatched_vs_ref"].append(up_to_ties(case, got, ref))
            row["counters"] = dict(zip(dsa_topk.STATS, (canon.stats(case.x.device) - before).tolist()))
            # a garbage fast selection: the pass must bisect every long row and still write the reference
            junk = torch.randint(-3, case.x.shape[1] + 3, (case.x.shape[0], K), generator=_gen(di), device=DEV,
                                 dtype=torch.int32)
            mode = {"top_k_per_row_prefill": 0, "top_k_per_row_decode": 1}.get(case.op, 1)
            a, b = (case.lo, case.lo + case.n) if mode == 0 else (case.n, None)
            canon.run("garbage", case.x, junk, K, mode, a.to(torch.int32), None if b is None else b.to(torch.int32),
                      rows=case.x.shape[0], ncols=case.x.shape[1], ls0=case.x.stride(0), ls1=case.x.stride(1))
            long = case.n > K
            row["garbage_hint_ref"] = bool(torch.equal(junk[long], ref[long]))
            record["cases"].append(row)
            print(json.dumps({k: row[k] for k in ("case", "dist", "long_rows", "counters")}),
                  "unpatched", len(set(row["unpatched"])), "canonical", len(set(row["canonical"])),
                  "ref", all(row["canonical_ref"]), "garbage", row["garbage_hint_ref"],
                  "ties", all(u["set_ok"] for u in row["unpatched_vs_ref"]),
                  [u.get("rows_bad") for u in row["unpatched_vs_ref"] if not u["set_ok"]][:2], flush=True)
            del case
        torch.cuda.empty_cache()
    record["canon"] = canon.record()
    (out / f"check.{args.tag}.json").write_text(json.dumps(record, indent=1) + "\n")


def compare(args) -> None:
    d = Path(args.out)
    runs = [json.loads(p.read_text()) for p in sorted(d.glob("check.*.json"))]
    by: dict[tuple[str, str], dict] = {}
    for run in runs:
        for row in run["cases"]:
            s = by.setdefault((row["case"], row["dist"]), {"case": row["case"], "dist": row["dist"], "op": row["op"],
                                                           "long_rows": row["long_rows"], "unpatched": [],
                                                           "canonical": [], "canonical_ref": True, "set_ok": True,
                                                           "short_ok": True, "counters": row["counters"],
                                                           "unpatched_rows_bad": {}, "unpatched_outputs_bad": 0})
            for u in row["unpatched_vs_ref"]:
                s["unpatched_outputs_bad"] += not u["set_ok"]
                for k, v in u.get("rows_bad", {}).items():
                    s["unpatched_rows_bad"][k] = s["unpatched_rows_bad"].get(k, 0) + v
            s["unpatched"] += row["unpatched"]
            s["canonical"] += row["canonical"]
            s["canonical_ref"] &= all(row["canonical_ref"]) and row["garbage_hint_ref"]
            s["set_ok"] &= all(u["set_ok"] for u in row["unpatched_vs_ref"])
            s["short_ok"] &= all(u["short_ok"] for u in row["unpatched_vs_ref"])
    table = []
    for s in by.values():
        s["unpatched_distinct"] = len(set(s.pop("unpatched")))
        s["canonical_distinct"] = len(set(s.pop("canonical")))
        table.append(s)
    total = sum(len(r["cases"][0]["unpatched"]) for r in runs) if runs else 0
    verdict = {
        "processes": len(runs), "outputs_per_case": total, "cases": len(table),
        "canonical_identical": all(s["canonical_distinct"] == 1 for s in table),
        "canonical_is_reference": all(s["canonical_ref"] for s in table),
        "unpatched_set_up_to_ties": {d: all(s["set_ok"] for s in table if s["dist"] == d)
                                     for d in dict.fromkeys(s["dist"] for s in table)},
        "short_rows_unchanged": all(s["short_ok"] for s in table),
        "unpatched_varies_in": sum(s["unpatched_distinct"] > 1 for s in table),
    }
    (d / "summary.json").write_text(json.dumps({"verdict": verdict, "cases": table}, indent=1) + "\n")
    print(json.dumps(verdict, indent=1))
    for s in table:
        print(f"{s['case']:28s} {s['dist']:6s} long={s['long_rows']:5d} unpatched_distinct={s['unpatched_distinct']:2d}"
              f" canonical_distinct={s['canonical_distinct']} ref={s['canonical_ref']} ties={s['set_ok']}"
              f" short={s['short_ok']} {s['counters']} bad_outputs={s['unpatched_outputs_bad']}"
              f" {s['unpatched_rows_bad']}")


#: `nondet`'s keys a row, and the decode selectors' logits width (GLM-5.3's max_model_len)
NONDET_KEYS = (2049, 4096, 16384, 65536)
DECODE_WIDTH = 131072


def nondet(args) -> None:
    """Each unpatched selector `--reps` times on one input, its output filled with another word before each run:
    per row, whether its set or only its order differs from the first run's, whether every run's set is a top-k set up
    to keys tied at the k-th (`up_to_ties`) and is the canonical one, and whether a row whose set varies has a tie
    across the k-th. Writes ``OUT/nondet.json``."""
    real = real_ops()
    ws = torch.zeros(WS, dtype=torch.uint8, device=DEV)
    rows_out = []
    for di, dist in enumerate(args.dists.split(",")):
        for n in NONDET_KEYS:
            for op, rows in (("top_k_per_row_prefill", 64), ("persistent_topk", 16), ("persistent_topk", 64),
                             ("persistent_topk", 128), ("top_k_per_row_decode", 16)):
                x = logits(dist, rows, n if op == "top_k_per_row_prefill" else DECODE_WIDTH, 100 * di + n % 97)
                ln = torch.full((rows,), n, dtype=torch.int32, device=DEV)
                if op == "top_k_per_row_prefill":
                    case = prefill(op, x, torch.zeros_like(ln), ln)
                elif op == "persistent_topk":
                    case = Case(op, op, x, torch.zeros_like(ln), ln,
                                lambda ns, out, x=x, ln=ln: ns.persistent_topk(x, ln, out, ws, K, x.shape[1]))
                else:
                    case = decode(op, x, ln.reshape(rows, 1), 1)
                ref = dsa_topk.reference_rows(case.x, case.lo, case.n, K)
                outs = []
                for rep in range(args.reps):
                    out = torch.full((rows, K), -7 - rep, dtype=torch.int32, device=DEV)
                    case.call(real, out)
                    outs.append(out)
                torch.cuda.synchronize()
                o = torch.stack(outs)
                s = o.sort(dim=2).values
                set_var = (s != s[:1]).any(2).any(0)
                order_var = (o != o[:1]).any(2).any(0) & ~set_var
                ties = [up_to_ties(case, g, ref) for g in outs]
                key = dsa_topk.keys(x)[:, :n]
                tau = key.gather(1, ref.long()).min(1, keepdim=True).values
                straddles = (key == tau).sum(1) > (key.gather(1, ref.long()) == tau).sum(1)
                row = {"op": op, "rows": rows, "keys": n, "dist": dist, "reps": args.reps,
                       "distinct_outputs": len({digest(g) for g in outs}),
                       "rows_set_varies": int(set_var.sum()), "rows_only_order_varies": int(order_var.sum()),
                       "rows_set_varies_without_tie": int((set_var & ~straddles).sum()),
                       "rows_tie_straddles_kth": int(straddles.sum()),
                       "rows_set_not_canonical_any_run": int((s != ref[None]).any(2).any(0).sum()),
                       "rows_ascending_any_run": int((o[:, :, 1:] > o[:, :, :-1]).all(2).any(0).sum()),
                       "every_run_up_to_ties": all(t["set_ok"] and t["short_ok"] for t in ties)}
                rows_out.append(row)
                print(json.dumps(row), flush=True)
                del x, case, outs, o, s
            torch.cuda.empty_cache()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "nondet.json").write_text(json.dumps({"device": torch.cuda.get_device_name(), "rows": rows_out},
                                                           indent=1) + "\n")


def device_us(fn, iters: int, trials: int = 7) -> float:
    """The device's time a call, the median of ``trials`` batches of ``iters`` calls queued behind a sleep (so the
    host's launch time stays off the device's timeline)."""
    for _ in range(3):
        fn()
    t = []
    for _ in range(trials):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda._sleep(200_000_000)
        a.record()
        for _ in range(iters):
            fn()
        b.record()
        torch.cuda.synchronize()
        t.append(a.elapsed_time(b) * 1000 / iters)
    return sorted(t)[len(t) // 2]


def host_us(fn, iters: int) -> float:
    """The host's time to issue a call, queued behind a sleep so no call waits on the device."""
    import time

    torch.cuda.synchronize()
    torch.cuda._sleep(200_000_000)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    t1 = time.perf_counter()
    torch.cuda.synchronize()
    return (t1 - t0) * 1e6 / iters


def time_cases() -> list[Case]:
    out = []
    for rows, prefix in ((8192, 32768 - 8192), (8192, 0), (2048, 32768 - 2048)):
        x = logits("randn", rows, prefix + rows, 7)
        out.append(prefill(f"prefill-{rows}x{prefix + rows}", x, *causal(rows, prefix)))
    for op, rows_list in (("cooperative_topk", (1, 4, 16, 64)), ("persistent_topk", (128, 512))):
        for rows in rows_list:
            for n in (8192, 32768):
                x = logits("randn", rows, 65536, 8)
                out.append(length_op(f"{op}-{rows}x{n}", op, x, torch.full((rows,), n, dtype=torch.int32,
                                                                            device=DEV)))
            x = logits("randn", rows, 65536, 9)
            out.append(length_op(f"{op}-{rows}x1500-short", op, x, torch.full((rows,), 1500, dtype=torch.int32,
                                                                               device=DEV)))
    for n in (16384, 65536):
        ln = torch.full((SERVED_ROWS,), n, dtype=torch.int32, device=DEV)
        x = logits("randn", SERVED_ROWS, 65536, 10)
        out.append(length_op(f"persistent_topk-{SERVED_ROWS}x{n}", "persistent_topk", x, ln))
        tied = x.clone()
        tied[0] = logits("int", 1, 65536, 11)[0]
        out.append(length_op(f"persistent_topk-{SERVED_ROWS}x{n}-onetied", "persistent_topk", tied, ln))
        out.append(length_op(f"persistent_topk-{SERVED_ROWS}x{n}-alltied", "persistent_topk",
                             logits("int", SERVED_ROWS, 65536, 12), ln))
    return out


#: a served decode call's rows; ``-onetied`` gives one of them a tie across the k-th key, ``-alltied`` every one
SERVED_ROWS = 277


#: GLM-5.3's indexer (32 heads of 128) and cache block, and the served prefill chunk of a long prompt
# (engine_classes.CLASS_G_SERVED's long_prefill_token_threshold)
IDX_H, IDX_D, BLOCK_TOKENS, CHUNK = 32, 128, 64, 256


def _e4m3(*shape: int, seed: int) -> torch.Tensor:
    return (torch.randn(*shape, generator=_gen(seed), device=DEV) * 0.5).to(torch.float8_e4m3fn)


def share(args) -> None:
    """The canonical pass's device time against the indexer's own at GLM-5.3's served shapes: a prompt of ``P`` tokens
    prefilled in chunks of `CHUNK` (each chunk's `fp8_fp4_mqa_logits` and `top_k_per_row_prefill`), and a decode step of
    ``B`` rows at a context of ``n`` keys (`fp8_fp4_paged_mqa_logits` at max_model_len `DECODE_WIDTH`, then the selector
    vLLM calls: ``cooperative_topk`` at most 64 rows, else ``persistent_topk``). Writes ``OUT/share.json``: per shape the
    logits, the unpatched selector and each of ``--variants``' canonical ones (`variant`), a call each (the prefill: the
    whole prompt), and each pass's added time as a share of the indexer's (logits and unpatched selector)."""
    from vllm.utils.deep_gemm import fp8_fp4_mqa_logits, fp8_fp4_paged_mqa_logits, get_paged_mqa_logits_metadata
    from vllm.utils.platform_utils import num_compute_units

    real = real_ops()
    arms = {spec: arm(real, spec, args.ext) for spec in args.variants.split(",")}
    ws = torch.zeros(WS, dtype=torch.uint8, device=DEV)
    sms = num_compute_units(torch.cuda.current_device())
    rows = []

    def measure(name: str, logit_fn, topk_fn, iters: int, **info) -> None:
        o = topk_fn.out
        t = {"logits_us": device_us(logit_fn, iters), "unpatched_us": device_us(lambda: topk_fn(real, o), iters),
             "canonical_us": {spec: device_us(lambda: topk_fn(ns, o), iters) for spec, (ns, _) in arms.items()}}
        t["added_us"] = {spec: us - t["unpatched_us"] for spec, us in t["canonical_us"].items()}
        t["share_of_indexer"] = {spec: us / (t["logits_us"] + t["unpatched_us"]) for spec, us in t["added_us"].items()}
        rows.append({"case": name, **info, **t})
        print(json.dumps(rows[-1]), flush=True)

    def prefill(prompt: int) -> None:
        k = _e4m3(prompt, IDX_D, seed=prompt)
        kscale = torch.rand(prompt, generator=_gen(prompt + 1), device=DEV) + 0.5
        q = _e4m3(CHUNK, IDX_H, IDX_D, seed=prompt + 2)
        w = torch.randn(CHUNK, IDX_H, generator=_gen(prompt + 3), device=DEV)
        chunks = []
        for c0 in range(0, prompt, CHUNK):
            ks = torch.zeros(CHUNK, dtype=torch.int32, device=DEV)
            ke = torch.arange(c0 + 1, c0 + CHUNK + 1, dtype=torch.int32, device=DEV)
            n = c0 + CHUNK
            chunks.append((n, ks, ke, fp8_fp4_mqa_logits((q, None), (k[:n], kscale[:n]), w, ks, ke, clean_logits=False)))
        out = torch.empty((CHUNK, K), dtype=torch.int32, device=DEV)

        def logit_fn() -> None:
            for n, ks, ke, _ in chunks:
                fp8_fp4_mqa_logits((q, None), (k[:n], kscale[:n]), w, ks, ke, clean_logits=False)

        def topk_fn(ns, o) -> None:
            for _, ks, ke, x in chunks:
                ns.top_k_per_row_prefill(x, ks, ke, o, CHUNK, x.stride(0), x.stride(1), K)
        topk_fn.out = out
        measure(f"prefill-{prompt}", logit_fn, topk_fn, max(2, args.iters // max(1, prompt // 4096)), prompt=prompt,
                chunk=CHUNK, calls=len(chunks))

    for prompt in (4096, 16384, 65536):
        prefill(prompt)
        torch.cuda.empty_cache()
    blocks = DECODE_WIDTH // BLOCK_TOKENS
    # A block holds its tokens' fp8 keys, then one fp32 scale a token; keys of one constant byte would tie every logit.
    cache = torch.cat([_e4m3(blocks, BLOCK_TOKENS * IDX_D, seed=5).view(torch.uint8),
                       (torch.rand(blocks, BLOCK_TOKENS, generator=_gen(6), device=DEV) + 0.5).view(torch.uint8)],
                      dim=1).view(blocks, BLOCK_TOKENS, 1, IDX_D + 4)
    for b in (1, 8, 64, 128, 512):
        for n in (16384, 65536):
            q = _e4m3(b, 1, IDX_H, IDX_D, seed=b)
            w = torch.randn(b, IDX_H, generator=_gen(b + 1), device=DEV)
            sl = torch.full((b, 1), n, dtype=torch.int32, device=DEV)
            bt = torch.arange(blocks, dtype=torch.int32, device=DEV).repeat(b, 1).contiguous()
            sched = get_paged_mqa_logits_metadata(sl, BLOCK_TOKENS, sms)

            def logit_fn() -> torch.Tensor:
                return fp8_fp4_paged_mqa_logits((q, None), cache, w, sl, bt, sched, max_model_len=DECODE_WIDTH,
                                                clean_logits=False)
            x = logit_fn()
            op = "cooperative_topk" if b <= 64 else "persistent_topk"
            msl = n if op == "cooperative_topk" else x.shape[1]

            def topk_fn(ns, o, x=x, op=op, msl=msl, sl=sl) -> None:
                getattr(ns, op)(x, sl, o, ws, K, msl)
            topk_fn.out = torch.empty((b, K), dtype=torch.int32, device=DEV)
            measure(f"decode-{b}x{n}", logit_fn, topk_fn, args.iters, rows=b, keys=n, op=op,
                    rerouted=not dsa_topk.cooperative_built(DEV) and op == "cooperative_topk")
            del x
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "share.json").write_text(json.dumps({"device": torch.cuda.get_device_name(), "sms": sms,
                                                          "rows": rows, "canon": {spec: canon.record()
                                                                                  for spec, (_, canon) in arms.items()}},
                                                         indent=1) + "\n")


def ext_ops(d: str):
    """The canonical selectors (`dsa_topk.extension`) of build directory ``d`` for this device; refused where none is built."""
    if not d:
        raise SystemExit(f"the canonical selectors: give --ext DIR or set {dsa_topk.EXT_ENV} (build_ext.py --out DIR)")
    ext = dsa_topk.extension(d)
    if ext(DEV) is None:
        raise SystemExit(f"{d}/manifest.json holds no build for compute capability {torch.cuda.get_device_capability(DEV)}")
    return ext


def arm(real: SimpleNamespace, spec: str, ext_dir: str = "") -> tuple[SimpleNamespace, dsa_topk.Canon]:
    """vLLM's ops under the plugin's wrappers with `variant` ``spec``'s pass, or for ``ext`` the canonical selectors."""
    ns = SimpleNamespace(**vars(real))
    return ns, dsa_topk.install(ns, variant(spec), ext=ext_ops(ext_dir) if spec == "ext" else None)


def variant(spec: str) -> dsa_topk.Canon:
    """``[exact:]BLOCK:WARPS:SEG_MIN_KEYS[:FILL[:COUNT_BLOCK[:EXACT_KEYS]]]`` (``SEG_MIN_KEYS`` ``off``: one program a
    row; ``exact:``: every row the exact pass, `dsa_topk.Canon`'s ``fast=False``), ``default``, ``present`` (the
    default with ``fast=False``) or ``ext`` (the default, under `arm` the canonical selectors where they run)."""
    if spec in ("default", "present", "ext"):
        return dsa_topk.Canon(fast=spec == "default")
    exact = spec.startswith("exact:")
    block, warps, seg, *rest = spec.removeprefix("exact:").split(":")
    return dsa_topk.Canon(seg_min_keys=1 << 40 if seg == "off" else int(seg), block=int(block), num_warps=int(warps),
                          fill=int(rest[0]) if rest else dsa_topk.FILL,
                          count_block=int(rest[1]) if len(rest) > 1 else dsa_topk.COUNT_BLOCK,
                          exact_keys=int(rest[2]) if len(rest) > 2 else dsa_topk.EXACT_KEYS, fast=not exact)


def time_(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    real = real_ops()
    arms = {spec: arm(real, spec, args.ext) for spec in args.variants.split(",")}
    rows = []
    for case in time_cases():
        o = torch.empty((case.x.shape[0], K), dtype=torch.int32, device=DEV)
        iters = max(2, min(args.iters, int(2e5 // max(case.x.numel() // 1024, 1))))
        t_real = device_us(lambda: case.call(real, o), iters)
        row = {"case": case.name, "op": case.op, "rows": case.x.shape[0], "cols": case.x.shape[1],
               "long_rows": int((case.n > K).sum()), "iters": iters,
               "host_unpatched_us": host_us(lambda: case.call(real, o), iters), "canonical": {}}
        for spec, (ns, canon) in arms.items():
            t = device_us(lambda: case.call(ns, o), iters)
            row["canonical"][spec] = {"device_us": t, "host_us": host_us(lambda: case.call(ns, o), iters),
                                      "segments": canon.segments(DEV, case.x.shape[0], int(case.n.max()))}
        t_real2 = device_us(lambda: case.call(real, o), iters)
        row["unpatched_us_runs"] = [t_real, t_real2]
        row["unpatched_us"] = min(t_real, t_real2)
        best = min(row["canonical"], key=lambda s: row["canonical"][s]["device_us"])
        row["best"] = best
        row["added_us"] = row["canonical"][best]["device_us"] - row["unpatched_us"]
        rows.append(row)
        print(json.dumps(row), flush=True)
    rec = {"device": torch.cuda.get_device_name(), "iters": args.iters, "variants": list(arms), "rows": rows,
           "canon": {spec: canon.record() for spec, (_, canon) in arms.items()}}
    (out / "time.json").write_text(json.dumps(rec, indent=1) + "\n")


def plugin(args) -> None:
    from vllm.plugins import load_general_plugins
    import vllm._custom_ops as ops

    load_general_plugins()
    canons = {op: vars(getattr(torch.ops._C, op)).get("dsa_topk_canon") for op in dsa_topk.OPS}
    ns = SimpleNamespace(top_k_per_row_prefill=ops.top_k_per_row_prefill, top_k_per_row_decode=ops.top_k_per_row_decode,
                         persistent_topk=lambda *a: torch.ops._C.persistent_topk(*a),
                         cooperative_topk=lambda *a: torch.ops._C.cooperative_topk(*a))
    rows = []
    for di, dist in enumerate(args.dists.split(",")):
        for case in cases(dist, 1000 * di):
            ref = dsa_topk.reference_rows(case.x, case.lo, case.n, K)
            got = [case.run(ns) for _ in range(args.reps)]
            torch.cuda.synchronize()
            rows.append({"case": case.name, "op": case.op, "dist": dist, "distinct": len({digest(g) for g in got}),
                         "ref": all(torch.equal(g, ref) for g in got)})
            print(json.dumps(rows[-1]), flush=True)
            del case, got
        torch.cuda.empty_cache()
    canon = next((c for c in canons.values() if c is not None), None)
    rec = {"wrapped": {op: c is not None for op, c in canons.items()}, "one_canon": len({id(c) for c in canons.values()}) == 1,
           "canon": canon.record() if canon else None, "rows": rows}
    rec["ok"] = (all(rec["wrapped"].values()) and rec["one_canon"]
                 and all(rec["canon"]["calls"].get(op, 0) > 0 for op in dsa_topk.OPS)
                 and all(r["distinct"] == 1 and r["ref"] for r in rows))
    print(json.dumps({k: rec[k] for k in ("ok", "wrapped", "one_canon")}), json.dumps(rec["canon"]), flush=True)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "plugin.json").write_text(json.dumps(rec, indent=1) + "\n")


#: (op, rows, keys): each path of the canonical selectors at k = 2048, by the pin's dispatch: prefill's insertion and
#: radix sorts, its bitmap in static and in dynamic shared memory and past it; persistent_topk's 2,048- and 256-bin
#: histograms and multi-CTA radix (at most 32 rows), its FilteredTopK at 4,096 bins and past 32,768 keys (more rows)
TIES_SHAPES = (("prefill", 256, 4096), ("prefill", 256, 16384), ("prefill", 256, 65536), ("prefill", 8, 200000),
               ("prefill", 4, 300000), ("persistent", 8, 4000), ("persistent", 8, 8192), ("persistent", 16, 20000),
               ("persistent", 16, 32768), ("persistent", 4, 65536), ("persistent", 4, 262144),
               ("persistent", 64, 20000), ("persistent", 128, 100000), ("persistent", 512, 32768),
               ("cooperative", 10, 50000))
TIES_DISTS = "flat,int,steps,near,bf16,relu,signed,edge"
TIES_RUNS = 3


def ties(args) -> None:
    """The canonical selectors (`dsa_topk.extension`, through the plugin's wrappers) on `TIES_SHAPES` over logits full of
    ties: each case `TIES_RUNS` times eagerly and as often replayed from a CUDA graph, every output against
    `dsa_topk.reference_rows`, and the pin's own op beside it. Writes ``OUT/ties.TAG.json`` with each case's digest and
    whether every other ``ties.*.json`` in OUT has the same digests; exits 1 unless every output is the reference."""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    real = real_ops()
    ns, canon = arm(real, "ext", args.ext)
    rows_out = []
    for di, dist in enumerate(args.dists.split(",")):
        for op, rows, n in TIES_SHAPES:
            seed = zlib.crc32(f"{dist}/{op}/{rows}/{n}".encode())
            x = logits(dist, rows, n, seed)
            if op == "prefill":
                case = prefill(f"prefill-{rows}x{n}", x, *causal(rows, n - rows))
            else:
                case = length_op(f"{op}-{rows}x{n}", f"{op}_topk", x, lens(rows, n // 2, n, seed))
            ref = dsa_topk.reference_rows(case.x, case.lo, case.n, K)
            o = torch.empty((rows, K), dtype=torch.int32, device=DEV)
            got = []
            for _ in range(TIES_RUNS):
                o.fill_(-7)
                case.call(ns, o)
                got.append(o.clone())
            g = _graph(lambda c=case: c.call(ns, o))
            for _ in range(TIES_RUNS):
                o.fill_(-7)
                g.replay()
                got.append(o.clone())
            pin = [case.run(real) for _ in range(TIES_RUNS)]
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
    rec = {"tag": args.tag, "pid": os.getpid(), "device": torch.cuda.get_device_name(), "runs": TIES_RUNS,
           "canon": canon.record(), "rows": rows_out, "digests": digests, "same_as": others,
           "ok": all(r["ref"] and r["distinct"] == 1 for r in rows_out) and all(others.values())
           and all(canon.ext.values())}
    (out / f"ties.{args.tag}.json").write_text(json.dumps(rec, indent=1) + "\n")
    bad = [f"{r['dist']}/{r['case']}" for r in rows_out if not (r["ref"] and r["distinct"] == 1)]
    print(f"TIES {'OK' if rec['ok'] else 'FAIL'} {len(rows_out) - len(bad)} of {len(rows_out)} cases the reference, "
          f"{TIES_RUNS} eager and {TIES_RUNS} graph runs each; pin's op off the reference in "
          f"{sum(not r['pin_ref'] for r in rows_out)}, varying in {sum(r['pin_distinct'] > 1 for r in rows_out)}; "
          f"same as {others}; bad {bad[:20]}", flush=True)
    if not rec["ok"]:
        raise SystemExit(1)


REGISTRY = Path(__file__).resolve().parents[2] / "library/circuits/op_circuits/registry/dsa_topk.py"
DEFINITION = ("M32", "topk_key", "topk_set", "order_ok", "canonical_ok")
WIDTH, NEXT_N = 262144, 6
_DEF: dict = {}


def definition_code() -> dict:
    """The registry's `topk_set` and `canonical_ok`, run from their source text: the pin's venv has no ``verity``."""
    body = [n for n in ast.parse(REGISTRY.read_text()).body
            if getattr(n, "name", None) in DEFINITION
            or isinstance(n, ast.Assign) and any(getattr(t, "id", None) in DEFINITION for t in n.targets)]
    ns: dict = {}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(REGISTRY), "exec"), ns)  # noqa: S102
    if missing := set(DEFINITION) - set(ns):
        raise SystemExit(f"{REGISTRY} no longer defines {sorted(missing)}")
    return ns


def _definition_row(words: list[int]) -> list[int]:
    return sorted(_DEF["topk_set"](words, K))


def decode_logits(dist: str, rows: int, n: int, seed: int) -> torch.Tensor:
    g = _gen(seed)
    x = torch.randn(rows, WIDTH, generator=g, device=DEV) * 1000.0
    if dist in ("randn", "bf16", "shift8", "shift32"):
        v = torch.randn(rows, n, generator=g, device=DEV)
        v = {"bf16": v.to(torch.bfloat16).float(), "shift8": 8.0 + v, "shift32": 32.0 + v}.get(dist, v)
    else:
        q = torch.randn(rows, 64, 128, generator=g, device=DEV) / 128 ** 0.5
        k = torch.randn(n, 128, generator=g, device=DEV)
        w = torch.randn(rows, 64, generator=g, device=DEV) / 8.0
        w = w.abs() if dist == "indexer_pos" else w
        v = torch.zeros(rows, n, device=DEV)
        for c in range(0, n, 32768):
            s = torch.relu(torch.einsum("rhd,nd->rhn", q, k[c:c + 32768]))
            v[:, c:c + 32768] = torch.einsum("rh,rhn->rn", w, s)
    x[:, :n] = v
    return x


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


def _wrong_rows(o: torch.Tensor, fn, want: torch.Tensor) -> tuple[int, int]:
    o.fill_(-7)
    fn()
    torch.cuda.synchronize()
    eager = int((o != want).any(dim=1).sum())
    g = _graph(fn)
    o.fill_(-7)
    g.replay()
    torch.cuda.synchronize()
    return eager, int((o != want).any(dim=1).sum())


def guesses(x: torch.Tensor, m: int) -> dict[str, torch.Tensor]:
    """Candidates over each row's first ``m`` keys that fail: ``garbage`` (the lowest K), ``missed`` (the top K less
    8, and the 8 below them) and ``overflow`` (the coarse k-th's ties in index order, as the pin's overflow writes)."""
    key = dsa_topk.keys(x[:, :m])
    order = torch.sort(key, dim=1, descending=True, stable=True).indices
    h = x[:, :m].to(torch.float16).view(torch.int16).to(torch.int64)
    coarse = torch.where(h < 0, h ^ 0x7FFF, h) >> 6
    kth = torch.gather(coarse, 1, order[:, K - 1:K])
    rank = torch.where(coarse > kth, 0, torch.where(coarse == kth, 1, 2)) * m + torch.arange(m, device=DEV)
    g = {"garbage": order[:, -K:], "missed": torch.cat([order[:, :K - 8], order[:, K:K + 8]], dim=1),
         "overflow": torch.sort(rank, dim=1).indices[:, :K]}
    return {how: t.to(torch.int32).contiguous() for how, t in g.items()}


def units(args) -> None:
    import units as U

    real = real_ops()
    canons = {p: dsa_topk.Canon(**dsa_topk.MODES[m]) for m, p in U.PASSES.items()}
    ext = arm(real, "ext", args.ext)[0] if args.ext else None
    ws = torch.zeros(WS, dtype=torch.uint8, device=DEV)
    cache: dict = {}

    def case(values: str, rows: int, n: int):
        if cache.get("at") != (values, rows, n):
            seed = zlib.crc32(f"{args.shapes}/{values}/{rows}/{n}".encode())
            cache.clear()
            if args.shapes == "decode":
                x = decode_logits(values, rows, n, seed)
                sl = (n - NEXT_N + 1 + torch.arange(NEXT_N, device=DEV, dtype=torch.int32)).repeat(rows // NEXT_N, 1)
                sl = sl.contiguous()

                def fast(o):
                    real.cooperative_topk(x, sl, o, ws, K, n)

                def run(c, o):
                    c.run("cooperative_topk", x, o, K, 1, sl, rows=rows, ncols=WIDTH, ls0=x.stride(0),
                          ls1=x.stride(1))

                def selected(ns, o):
                    ns.cooperative_topk(x, sl, o, ws, K, n)
                m, lo, ln = n - NEXT_N + 1, torch.zeros_like(sl.reshape(-1)), sl.reshape(-1)
            else:
                v = torch.randn(rows, n, generator=_gen(seed), device=DEV)
                x = {"bf16": v.to(torch.bfloat16).float(), "shift8": 8.0 + v, "shift32": 32.0 + v}.get(values, v)
                ks, ke = causal(rows, n - rows)

                def fast(o):
                    real.top_k_per_row_prefill(x, ks, ke, o, rows, x.stride(0), x.stride(1), K)

                def run(c, o):
                    c.run("top_k_per_row_prefill", x, o, K, 0, ks, ke, rows=rows, ncols=n, ls0=x.stride(0),
                          ls1=x.stride(1))

                def selected(ns, o):
                    ns.top_k_per_row_prefill(x, ks, ke, o, rows, x.stride(0), x.stride(1), K)
                m, lo, ln = n - rows + 1, ks, ke - ks
            cache.update(at=(values, rows, n), x=x, fast=fast, run=run, selected=selected, m=m,
                         o=torch.empty((rows, K), dtype=torch.int32, device=DEV),
                         ref=dsa_topk.reference_rows(x, lo, ln, K))
        return cache

    def timer(values: str, rows: int, n: int, how: str | None) -> dict:
        c = case(values, rows, n)
        o, fast, run = c["o"], c["fast"], c["run"]
        iters = max(2, min(args.iters, int(2e5 // max(c["x"].numel() // 1024, 1))))
        if how is not None and "guesses" not in c:
            c["guesses"] = guesses(c["x"], c["m"])
        guess = None if how is None else c["guesses"][how]

        def alone() -> None:
            if guess is None:
                fast(o)
            else:
                o.copy_(guess)
        under = device_us(alone, iters)
        line: dict = {"fast_us" if how is None else "copy_us": under}
        for p, canon in canons.items():
            def fn(canon=canon) -> None:
                alone()
                run(canon, o)
            before = canon.stats(c["x"].device).clone()
            fn()
            one = dict(zip(dsa_topk.STATS, (canon.stats(c["x"].device) - before).tolist()))
            ok = bool(torch.equal(o, c["ref"]))
            us = device_us(fn, iters)
            line[p] = ({"ok": ok, "us": us, "added_us": us - under, "per_call": one} if how is None else
                       {"ok": ok, "one_call": one, "us": us - under})
        if ext is not None:
            # the canonical selectors replace the pin's: over its time on the same values, guess or none
            def by_ext() -> None:
                c["selected"](ext, o)
            by_ext()
            ok = bool(torch.equal(o, c["ref"]))
            us = device_us(by_ext, iters)
            line[U.EXT[1]] = ({"ok": ok, "us": us, "added_us": us - under, "per_call": {}} if how is None else
                              {"ok": ok, "one_call": {}, "us": us - device_us(lambda: fast(o), iters)})
        return line

    out = Path(args.out)
    result = Path(args.result) if args.result else out / "result.json"
    if not U.write(out, result, args.shapes, U.lines(args.shapes, timer), torch.cuda.get_device_name()):
        raise SystemExit(1)


def definition(args) -> None:
    import multiprocessing

    _DEF.update(definition_code())
    pool = multiprocessing.get_context("fork").Pool(len(os.sched_getaffinity(0)))
    import vllm._custom_ops  # noqa: F401

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    real = real_ops()
    passes = {}
    for mode, kw in dsa_topk.MODES.items():
        if args.modes and mode not in args.modes.split(","):
            continue
        if mode == dsa_topk.EXT_MODE and not args.ext:
            print(f"{mode}: no --ext, not run", flush=True)
            continue
        ns = SimpleNamespace(**vars(real))
        ext = ext_ops(args.ext) if mode == dsa_topk.EXT_MODE else None
        passes[mode] = (ns, dsa_topk.install(ns, dsa_topk.Canon(**kw), ext=ext))
    shapes = []

    def shape(rec: dict, x: torch.Tensor, rows: int, n: int, guess: torch.Tensor | None) -> None:
        sl = n - NEXT_N + 1 + torch.arange(NEXT_N, device=DEV, dtype=torch.int32)
        sl = sl.repeat(rows // NEXT_N, 1).contiguous()
        ln = sl.reshape(-1)
        words = [x[r, :int(ln[r])].contiguous().view(torch.int32).cpu().tolist() for r in range(rows)]
        want_rows = pool.map(_definition_row, words)
        rec["canonical_ok_first_row"] = bool(_DEF["canonical_ok"](words[0], want_rows[0], K))
        want = torch.tensor(want_rows, dtype=torch.int32, device=DEV)
        ws = torch.zeros(WS, dtype=torch.uint8, device=DEV)
        msl = int(ln.max())
        for mode, (ns, canon) in passes.items():
            o = torch.empty((rows, K), dtype=torch.int32, device=DEV)
            # the canonical selectors take no first guess: a forced shape runs them on its logits
            if guess is None or mode == dsa_topk.EXT_MODE:
                def fn() -> None:
                    ns.cooperative_topk(x, sl, o, ws, K, msl)
            else:
                def fn() -> None:
                    o.copy_(guess)
                    canon.run("cooperative_topk", x, o, K, 1, sl, rows=rows, ncols=WIDTH, ls0=x.stride(0),
                              ls1=x.stride(1))
            before = canon.stats(x.device).clone()
            eager, graph = _wrong_rows(o, fn, want)
            rec[mode] = {"eager_wrong_rows": eager, "graph_wrong_rows": graph,
                         "three_runs": dict(zip(dsa_topk.STATS, (canon.stats(x.device) - before).tolist()))}
        rec["ok"] = rec["canonical_ok_first_row"] and not any(
            rec[m]["eager_wrong_rows"] or rec[m]["graph_wrong_rows"] for m in passes)
        shapes.append(rec)
        print(json.dumps(rec), flush=True)

    keys = (20000, 40000, 70000, 100000, 131072)
    for dist in ("randn", "bf16", "indexer", "indexer_pos", "shift8", "shift32"):
        for rows in (6, 12, 24):
            for n in keys:
                x = decode_logits(dist, rows, n, zlib.crc32(f"{dist}/{rows}/{n}".encode()))
                shape({"dist": dist, "rows": rows, "keys": n}, x, rows, n, None)
    for dist in ("randn", "shift32"):
        for rows in (6, 12, 24):
            for n in keys:
                x = decode_logits(dist, rows, n, 99)
                g = guesses(x, n - NEXT_N + 1)
                for how in ("garbage",) if dist == "randn" else ("missed", "overflow"):
                    shape({"forced": how, "dist": dist, "rows": rows, "keys": n}, x, rows, n, g[how])
    pool.close()
    failed = [s for s in shapes if not s["ok"]]
    paths = {m: {k: sum(s[m]["three_runs"][k] for s in shapes) for k in dsa_topk.STATS} for m in passes}
    (out / "definition.json").write_text(json.dumps({"device": torch.cuda.get_device_name(), "torch": torch.__version__,
                                                     "definition": str(REGISTRY), "paths": paths, "shapes": shapes},
                                                    indent=1) + "\n")
    idle = [m for m in passes if m != dsa_topk.EXT_MODE and not paths[m]["rows_bisected"] + paths[m]["rows_refined"]]
    idle += [m for m, (_, canon) in passes.items() if m == dsa_topk.EXT_MODE and not canon.ext["cooperative_topk"]]
    detail = (f"{len(shapes) - len(failed)} of {len(shapes)} shapes: every row of {', '.join(passes)}, eager and "
              f"replayed from a CUDA graph, is sorted(topk_set) of the registry's Definition; paths "
              f"{json.dumps(paths)}" + (f"; {', '.join(idle)} reached no fallback, or ran no canonical selector" if idle else ""))
    failed += idle
    f = Path(args.result) if args.result else out / "result.json"
    run = f.parent
    doc = json.loads(f.read_text()) if f.is_file() else {
        "schema": "research/result/v0.1", "run_id": run.name,
        "workload_fingerprint": {"benchmark": "dsa_topk", "mode": "definition"},
        "measurements": [], "measurement_files": [], "artifacts": []}
    evidence = os.path.relpath(out / "definition.json", run)
    doc["validation"] = {"status": "failed" if failed else "passed", "checker": "stress.py definition",
                         "detail": detail, "evidence": [evidence]}
    doc["artifacts"] = sorted({*doc.get("artifacts", []), evidence})
    f.write_text(json.dumps(doc, indent=1) + "\n")
    print(detail, flush=True)
    if failed:
        raise SystemExit(1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("check", "compare", "time", "plugin", "definition", "units", "nondet", "share", "ties"))
    p.add_argument("--out", required=True)
    p.add_argument("--tag", default="0")
    p.add_argument("--reps", type=int, default=4)
    p.add_argument("--dists", default=None, help=f"default: ties {TIES_DISTS}, else randn,bf16,int,relu,signed,edge")
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--variants", default="default", help="stress.py time and share: the passes (`variant`), by comma")
    p.add_argument("--result", help="stress.py definition, units: the run's result.json, which takes its validation "
                                    "(default: OUT/result.json)")
    p.add_argument("--shapes", choices=("decode", "prefill"), default="decode", help="stress.py units: the shapes")
    p.add_argument("--modes", default="", help="stress.py definition: the modes of dsa_topk.MODES, by comma (default all)")
    p.add_argument("--ext", default=dsa_topk.ext_setting(),
                   help=f"the canonical selectors' build directory (build_ext.py --out; default ${dsa_topk.EXT_ENV}): the "
                        f"``ext`` variant, {dsa_topk.EXT_MODE} under definition and units, and ties")
    args = p.parse_args()
    args.dists = args.dists or (TIES_DISTS if args.mode == "ties" else "randn,bf16,int,relu,signed,edge")
    if args.mode in ("check", "time", "units", "nondet", "share", "ties"):
        import vllm._custom_ops  # noqa: F401
    {"check": check, "compare": compare, "time": time_, "plugin": plugin, "definition": definition,
     "units": units, "nondet": nondet, "share": share, "ties": ties}[args.mode](args)


if __name__ == "__main__":
    main()
