"""The vLLM adapter's frozen outputs: each input's canonical output for the compiler (`compile`, and `epoch`: rows of record,
cards and headers) and the fold (`fold`), and the SHA-512 of each, which `fixtures/outputs.json` records."""

from __future__ import annotations

import copy
import functools
import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
FIXTURES = Path(__file__).resolve().parent / "fixtures"
RECORD = FIXTURES / "outputs.json"
TIERS = ("compile", "epoch", "fold")
ROW = re.compile(r"__tp(\d+)__")
ADDRESS = re.compile(r" at 0x[0-9a-f]+")


def norm(text: str) -> str:
    """Repository-relative, with no object address: two checkouts give the same text."""
    for p in {str(ROOT.resolve()) + "/", str(ROOT) + "/"}:
        text = text.replace(p, "")
    return ADDRESS.sub(" at 0x?", text)


def refusal(e: Exception) -> dict:
    return {"refused": type(e).__name__, "why": norm(str(e))[:4000]}


@functools.cache
def compiled() -> dict[str, dict[str, str]]:
    """The `compile` and `epoch` tiers, which share their inputs."""
    from verity_vllm.compiler import served_wires as SW
    from verity_vllm.compiler.epoch_circuit import Compiler
    from verity_vllm.compiler.phi import Phi, workload_phi
    from verity_vllm.compiler.served_needs import Request, ServedNeeds, capture_sizes, step_requests
    from verity_vllm.dispatch.engine_classes import DSA_TOPK_ENV
    from verity_vllm.dispatch.target_profile import TargetProfile
    from verity_vllm.models import stand_in
    from verity_vllm.models.dense_generic import HF_CONFIG_DIR
    from verity_vllm.recorder import step_trace as ST

    out: dict[str, str] = {}
    epoch: dict[str, str] = {}

    def write(name, lines):
        out[name] = "".join(json.dumps(x) + "\n" for x in lines)

    def feed(phi, advice, **kw):
        c = Compiler(phi, **kw)
        lines = []
        for rec in advice:
            try:
                lines.extend(c.feed(copy.deepcopy(rec)))
            except Exception as e:  # noqa: BLE001  (a refusal is part of what it compiles)
                lines.append(refusal(e))
                break
        return lines + [{"read_bits": c.read_bits, "ranks": c.ranks}]

    def run(name, phi, advice, **kw):
        write(name, feed(phi, advice, **kw))

    def run_epoch(name, phi, advice):
        epoch[name] = canonical(entry(lambda: feed(phi() if callable(phi) else phi, advice)))

    def needs_lines(need):
        return [[n.route, n.id, n.gap, n.exists, c] for n, c in need.items()]

    row, case = "glm53__fp8__h200__tp8__b8__i256__o32__mixed-arrivals__greedy__eager", "GLM53"
    PHI = workload_phi(row, case)

    def phi_of(hf_config, tp, card, header, topk=None):
        """The serve-tax driver's φ: class G's at ``hf_config``, ``tp`` ranks and ``card``, and what of the header it leaves out."""
        doc = PHI.to_json()
        target = {k: v for k, v in doc["target"].items() if k not in ("compute_capability", "num_sms")} | {"card": card}
        env = {**(doc["engine"].get("env") or {}), **(DSA_TOPK_ENV if (topk or "").startswith("canonical") else {})}
        made = Phi.from_json({**doc, "model": {**doc["model"], "hf_config": dict(hf_config)}, "target": target,
                              "tp": {"world": tp, "rank": 0}, "engine": {**doc["engine"], "tensor_parallel_size": tp, "env": env}})
        left = ("kv_cache_dtype", "speculative", "max_model_len")
        return made, {k: header["config"][k] for k in left if header["config"].get(k) is not None}

    write("phi.workload_phi", [PHI.to_json()])
    FULL = json.loads((HF_CONFIG_DIR / "GLM53.config.json").read_text())
    STAND_IN = stand_in.cut(FULL, layers=7, experts=16, heads=8)

    GREEDY3 = {"temperature": 0.0, "max_tokens": 3}
    SEEDED4 = {"temperature": 0.7, "top_p": 0.95, "seed": 3, "max_tokens": 4}
    PA, PB = list(range(100, 140)), list(range(200, 208))
    ADAPTER = [
        {"kind": "header", "schema": "verity-vllm/step-trace/v1", "config": {"kv_cache_dtype": "fp8_ds_mla"}},
        {"kind": "arrive", "request": "a", "before_step": 0, "prompt_len": 40, "sampling": GREEDY3, "prompt": PA},
        {"kind": "boundary", "boundary": 0, "before_step": 0},
        {"kind": "step", "step": 0, "rows": [["a", 0, 40]], "emitted": {"a": 1}, "tokens": {"a": [7]}, "finished": {}},
        {"kind": "reset", "before_step": 1},
        {"kind": "arrive", "request": "b", "before_step": 1, "prompt_len": 8, "sampling": SEEDED4, "prompt": PB},
        {"kind": "step", "step": 1, "rows": [["a", 40, 1], ["b", 0, 8]], "emitted": {"a": 1, "b": 1},
         "tokens": {"a": [8], "b": [20]}, "finished": {}},
        {"kind": "boundary", "boundary": 1, "before_step": 2},
        {"kind": "step", "step": 2, "rows": [["a", 41, 1], ["b", 8, 1]], "emitted": {"a": 1, "b": 1},
         "tokens": {"a": [9], "b": [21]}, "finished": {"a": {"reason": "length"}}},
        {"kind": "step", "step": 3, "rows": [["a", 42, 1], ["b", 9, 1]], "emitted": {"b": 1}, "tokens": {"b": [22]},
         "finished": {}},
        {"kind": "step", "step": 4, "rows": [["b", 10, 1]], "emitted": {"b": 1}, "tokens": {"b": [23]},
         "finished": {"b": {"reason": "length"}}},
        {"kind": "boundary", "boundary": 2, "before_step": 5},
        {"kind": "close", "before_step": 5}]
    run("adapter.one_log", PHI, ADAPTER)
    run("adapter.split", PHI, [ST.split(copy.deepcopy(r))[0] for r in ADAPTER])
    run("adapter.advice_bits_short", PHI, ADAPTER, advice_bits=2000)

    GREEDY5 = {"temperature": 0.0, "max_tokens": 5}
    TAX = [
        {"kind": "header", "schema": "verity-vllm/step-trace/v1", "config": {"kv_cache_dtype": "fp8_ds_mla", "speculative": None}},
        {"kind": "arrive", "request": "a", "before_step": 0, "prompt_len": 40, "sampling": GREEDY5, "prompt": PA, "t": 0.0},
        {"kind": "boundary", "boundary": 0, "before_step": 0},
        {"kind": "step", "step": 0, "rows": [["a", 0, 40]], "emitted": {"a": 1}, "tokens": {"a": [7]}, "finished": {}, "t": 1.0},
        {"kind": "step", "step": 1, "rows": [["a", 40, 1]], "emitted": {"a": 1}, "tokens": {"a": [8]}, "finished": {}, "t": 2.0},
        {"kind": "boundary", "boundary": 1, "before_step": 2},
        {"kind": "step", "step": 2, "rows": [["a", 41, 1]], "emitted": {"a": 1}, "tokens": {"a": [9]}, "finished": {}, "t": 4.0},
        {"kind": "step", "step": 3, "rows": [["a", 42, 1]], "emitted": {"a": 1}, "tokens": {"a": [10]}, "finished": {}, "t": 5.0},
        {"kind": "boundary", "boundary": 2, "before_step": 5},
        {"kind": "step", "step": 4, "rows": [["a", 43, 1]], "emitted": {"a": 1}, "tokens": {"a": [11]},
         "finished": {"a": {"reason": "length"}}, "t": 7.0},
        {"kind": "boundary", "boundary": 3, "before_step": 5},
        {"kind": "close", "before_step": 5, "recorded_s": 0.07}]
    tax_phi, left = phi_of(STAND_IN, 1, "b300-sxm-270gb", TAX[0])
    write("phi.serve_tax_stand_in", [tax_phi.to_json(), left])
    run("serve_tax.stand_in", tax_phi, TAX)
    HDR = {"config": {"kv_cache_dtype": "fp8", "speculative": {"method": "mtp"}, "max_model_len": None, "other": 1}}
    write("phi.serve_tax_variants", [phi_of(FULL, 8, "b300-sxm-270gb", HDR)[0].to_json(),
                                     phi_of(FULL, 8, "b300-sxm-270gb", HDR, "canonical")[0].to_json(),
                                     phi_of(STAND_IN, 1, "b300-sxm-270gb", HDR)[0].to_json()])

    GREEDY = {"temperature": 0.0}
    SEEDED = {"temperature": 0.7, "top_p": 0.95, "seed": 3}
    EAGER = [{"kind": "header", "schema": "verity-vllm/step-trace/v1", "config": {}},
             {"kind": "arrive", "request": "a", "before_step": 0, "prompt_len": 40, "sampling": GREEDY},
             {"kind": "boundary", "boundary": 0, "before_step": 0},
             {"kind": "step", "step": 0, "rows": [["a", 0, 40]], "emitted": {"a": 1}, "finished": {}},
             {"kind": "arrive", "request": "b", "before_step": 1, "prompt_len": 8, "sampling": SEEDED},
             {"kind": "step", "step": 1, "rows": [["a", 40, 1], ["b", 0, 8]], "emitted": {"a": 1, "b": 1}, "finished": {}},
             {"kind": "boundary", "boundary": 1, "before_step": 2},
             {"kind": "step", "step": 2, "rows": [["a", 41, 1], ["b", 8, 1]], "emitted": {"a": 1, "b": 1},
              "finished": {"a": {"reason": "length"}}},
             {"kind": "step", "step": 3, "rows": [["a", 42, 1], ["b", 9, 1]], "emitted": {"b": 1}, "finished": {}},
             {"kind": "step", "step": 4, "rows": [["b", 10, 1]], "emitted": {"b": 1},
              "finished": {"b": {"reason": "length"}}}]
    MORE = [{"kind": "arrive", "request": "c", "before_step": 5, "prompt_len": 1, "sampling": SEEDED}] + [
        {"kind": "step", "step": s, "rows": [["c", s - 5, 1]], "emitted": {"c": 1}, "finished": {}} for s in range(5, 9)]
    run("epoch_circuit.eager", PHI, EAGER)
    run("epoch_circuit.eager_more", PHI, EAGER + MORE)
    run("epoch_circuit.eager_no_flashinfer", PHI, EAGER, flashinfer_sampler=False)

    def row_phi(row, rank):
        from verity_vllm.models.workloads import row_file
        p = workload_phi(row, json.loads(row_file(row).read_text())["case"])
        return Phi.from_json({**p.to_json(), "tp": {**p.tp, "rank": rank}})

    from verity_vllm.models.workloads import WORKLOADS
    for row in sorted(p.stem for p in WORKLOADS.glob("*.json") if ROW.search(p.stem)):
        world = int(ROW.search(row).group(1))
        for rank in sorted({0, world - 1}):
            run_epoch(f"rows_eager.{row}.rank{rank}", lambda row=row, rank=rank: row_phi(row, rank), EAGER)

    SERVED = {"scheduler": "AsyncScheduler", "max_num_seqs": 1024, "max_num_batched_tokens": 16384, "kv_cache_dtype": "fp8",
              "speculative": {"method": "mtp", "num_speculative_tokens": 5}}
    HEADER = {"kind": "header", "schema": "verity-vllm/step-trace/v1", "config": SERVED}
    doc = PHI.to_json()

    def on_card(card, rank=0):
        d = PHI.to_json()
        target = {k: v for k, v in d["target"].items() if k not in ("compute_capability", "num_sms")} | {"card": card}
        return Phi.from_json({**d, "target": target, "tp": {**d["tp"], "rank": rank}})

    def b300(rank=0):
        return on_card("b300-sxm-270gb", rank)

    fix = ROOT / "tests/adapters/vllm/tests/compiler/fixtures"
    decode = json.loads((fix / "served_needs_decode.json").read_text())
    prefill = json.loads((fix / "served_needs_prefill.json").read_text())
    prefill_tp8 = json.loads((fix / "served_needs_prefill_tp8.json").read_text())
    folds = {f["rank"]: f for f in decode["folds"] if f["step"] == 707}
    a, b = folds[0]["requests"]

    def arr(r, n, s=GREEDY):
        return {"kind": "arrive", "request": r, "before_step": 0, "prompt_len": n, "sampling": s}

    DEC = [HEADER, arr("a", 64), arr("b", 64), arr("c", 8),
           {"kind": "step", "step": 0, "rows": [["a", a["start"] - 6, 6], ["b", b["start"] - 4, 6]], "emitted": {"a": 6, "b": 4},
            "finished": {}},
           {"kind": "step", "step": 1, "rows": [["a", a["start"], 6], ["b", b["start"] + 2, 6]],
            "emitted": {"a": a["kept"], "b": b["kept"]}, "finished": {}},
           {"kind": "step", "step": 2, "rows": [["c", 0, 8]], "new": ["c"], "emitted": {"c": 1}, "finished": {}}]
    for r in range(8):
        run(f"epoch_circuit.served_decode.rank{r}", b300(r), DEC)
    for card in ("b200-sxm-180gb", "h100-sxm-80gb", "h200-sxm-141gb", "rtx-pro-6000-server"):
        for r in (0, 7):
            run_epoch(f"cards.served_decode.{card}.rank{r}", lambda card=card, r=r: on_card(card, r), DEC)
    for tag, cfg in (("kv_auto", {**SERVED, "kv_cache_dtype": "auto"}), ("kv_fp8_ds_mla", {**SERVED, "kv_cache_dtype": "fp8_ds_mla"}),
                     ("no_spec", {**SERVED, "speculative": None}),
                     ("mtp_k3", {**SERVED, "speculative": {"method": "mtp", "num_speculative_tokens": 3}}),
                     ("ngram", {**SERVED, "speculative": {"method": "ngram", "num_speculative_tokens": 3}})):
        run_epoch(f"headers.{tag}.decode", b300(), [{**HEADER, "config": cfg}] + DEC[1:])
    LONG = [HEADER, arr("a", 16384),
            {"kind": "step", "step": 0, "rows": [["a", 0, 16384]], "new": ["a"], "emitted": {"a": 1}, "finished": {}}]
    LAST = {"kind": "step", "step": 1, "rows": [["a", 16384, 6]], "emitted": {"a": 2}, "finished": {"a": {"reason": "stop"}}}
    run("epoch_circuit.served_long", b300(), LONG + [LAST])
    run("epoch_circuit.served_long_kept", b300(), LONG + [{**LAST, "kept": {"a": 6}}])
    SHORT = [HEADER, arr("a", 300),
             {"kind": "step", "step": 0, "rows": [["a", 0, 300]], "new": ["a"], "emitted": {"a": 1}, "finished": {}}]
    for r in (0, 7):
        run_epoch(f"epoch_circuit.served_short_prefill.rank{r}", b300(r), SHORT)
        run_epoch(f"epoch_circuit.served_long_prefill.rank{r}", b300(r), LONG)
    for tag, last in (("kept", {"emitted": {"a": 2, "b": 3}, "kept": {"a": 4}}), ("old", {"emitted": {"a": 2, "b": 3}})):
        run(f"epoch_circuit.served_finish_{tag}", b300(), [
            HEADER, arr("a", 64), arr("b", 64),
            {"kind": "step", "step": 0, "rows": [["a", 3000, 6], ["b", 5000, 6]], "emitted": {"a": 6, "b": 6}, "finished": {}},
            {"kind": "step", "step": 1, "rows": [["a", 3006, 6], ["b", 5006, 6]], "finished": {"a": {"reason": "length"}}, **last}])
    for x, y in ((3000, 4093), (4095, 5000)):
        for r in (0, 5):
            run(f"epoch_circuit.served_class_{x}_{y}.rank{r}", b300(r), [
                HEADER, arr("a", 64), arr("b", 64),
                {"kind": "step", "step": 0, "rows": [["a", x, 6], ["b", y, 6]], "emitted": {"a": 6, "b": 6}, "finished": {}}])
    for tag, rows in (("alone", [["a", 28480, 13504]]), ("beside", [["b", 3000, 6], ["a", 28480, 13504]])):
        run(f"epoch_circuit.served_groups_{tag}", b300(), [
            HEADER, arr("a", 50000), arr("b", 64),
            {"kind": "step", "step": 0, "rows": rows, "emitted": {"a": 1, "b": 6}, "finished": {}}])
    target = {k: v for k, v in doc["target"].items() if k not in ("compute_capability", "num_sms")} | {"card": prefill["card"]}
    model = {**doc["model"], "hf_config": {**doc["model"]["hf_config"], **prefill["hf_config"]}}
    ONE = Phi.from_json({**doc, "model": model, "target": target, "tp": {"world": 1, "rank": 0},
                         "engine": {**doc["engine"], "tensor_parallel_size": 1}})
    run("epoch_circuit.served_one_rank", ONE, [
        HEADER, arr("a", 8), {"kind": "step", "step": 0, "rows": [["a", 0, 8]], "emitted": {"a": 1}, "finished": {}}])

    tp8, _ = phi_of(FULL, 8, "b300-sxm-270gb", HDR)
    SEED7 = {"temperature": 0.8, "top_p": 0.9, "seed": 7}
    SCEN = [HEADER, arr("p", 3000), arr("q", 64), arr("r", 50000), arr("s", 20, SEED7), arr("t", 2048),
            {"kind": "boundary", "boundary": 0, "before_step": 0},
            {"kind": "step", "step": 0, "rows": [["p", 0, 3000]], "new": ["p"], "emitted": {"p": 1}, "finished": {}},
            {"kind": "step", "step": 1, "rows": [["p", 3000, 6], ["q", 0, 64]], "new": ["q"], "emitted": {"p": 4, "q": 1},
             "finished": {}},
            {"kind": "step", "step": 2, "rows": [["p", 3006, 6], ["q", 64, 6]], "emitted": {"p": 6, "q": 2}, "finished": {}},
            {"kind": "boundary", "boundary": 1, "before_step": 3},
            {"kind": "step", "step": 3, "rows": [["p", 3010, 6], ["q", 70, 6], ["r", 0, 16384]], "new": ["r"],
             "emitted": {"p": 3, "q": 6, "r": 1}, "finished": {}},
            {"kind": "step", "step": 4, "rows": [["r", 16384, 13504]], "emitted": {"r": 1}, "finished": {}},
            {"kind": "step", "step": 5, "rows": [["p", 3013, 6], ["q", 76, 6], ["s", 0, 20]], "new": ["s"],
             "emitted": {"p": 2, "q": 5, "s": 1}, "finished": {"q": {"reason": "stop"}}, "kept": {"q": 6}},
            {"kind": "boundary", "boundary": 2, "before_step": 6},
            {"kind": "step", "step": 6, "rows": [["p", 3015, 6], ["s", 20, 6], ["t", 0, 2048]], "new": ["t"],
             "emitted": {"p": 6, "s": 3, "t": 1}, "finished": {}},
            {"kind": "step", "step": 7, "rows": [["p", 3021, 6], ["t", 2048, 6], ["r", 29888, 6]],
             "emitted": {"p": 1, "t": 6, "r": 4}, "finished": {"p": {"reason": "length"}}},
            {"kind": "step", "step": 8, "rows": [["t", 2054, 6], ["r", 29892, 6]], "emitted": {"t": 2, "r": 6}, "finished": {}},
            {"kind": "finish", "request": "s"},
            {"kind": "boundary", "boundary": 3, "before_step": 9},
            {"kind": "close", "before_step": 9}]
    for r in range(8):
        run(f"tp8_b300.scenario.rank{r}", Phi.from_json({**tp8.to_json(), "tp": {"world": 8, "rank": r}}), SCEN)
    run("tp8_b300.scenario.split", tp8, [ST.split(copy.deepcopy(x))[0] for x in SCEN])
    H100 = Phi.from_json({**tp8.to_json(), "target": {**tp8.to_json()["target"], "card": "h100-sxm-80gb"}})
    run("tp8_h100.scenario", H100, SCEN)

    rank5 = Phi.from_json({**tp8.to_json(), "tp": {"world": 8, "rank": 5}})
    for name, phi in (("tp8_b300", tp8), ("tp8_b300_rank5", rank5), ("glm_class_g_b300", b300()), ("one_rank", ONE),
                      ("stand_in", tax_phi)):
        try:
            f = SW.registered_weight_fields(phi, "fp8")
            write(f"weight_fields.{name}", [[k, list(v)] for k, v in f.items()])
        except Exception as e:  # noqa: BLE001
            write(f"weight_fields.{name}", [refusal(e)])

    needs = {rank: ServedNeeds(FULL, world=decode["world"], rank=rank,
                               target=TargetProfile(card="b300-sxm-270gb", batch_invariant=False),
                               capture_sizes=decode["capture_sizes"], k=decode["k"]) for rank in range(8)}
    pre = ServedNeeds(FULL | prefill["hf_config"], world=prefill["world"], rank=0,
                      target=TargetProfile(card=prefill["card"], batch_invariant=False),
                      capture_sizes=capture_sizes(prefill["k"], 1024, 16384), k=prefill["k"])
    lines = []
    for fixture, S_of in ((decode, lambda f: needs[f["rank"]]), (prefill, lambda f: pre),
                          (prefill_tp8, lambda f: needs[f["rank"]])):
        for fold in fixture["folds"]:
            S = S_of(fold)
            for fold_kept in (True, False):
                reqs = [Request(r["start"], r["rows"], r["drafts"], r["fold_kept"] if fold_kept and "fold_kept" in r else r["kept"])
                        for r in fold["requests"]]
                launch = S.launch(sum(r.rows for r in reqs))
                lines.append({"fold": [fold["step"], fold.get("rank")], "fold_kept": fold_kept, "launch": launch,
                              "need": needs_lines(S.step(reqs, launch)), "shard": [S.shard().route, S.shard().id]})
    S = needs[0]
    for reqs, rows in (([Request(0, 100, 0, 1), Request(500, 100, 0, 1)], 200),
                       ([Request(44890, 6, 5, 3), Request(76480, 12, 0, 1)], 18),
                       ([Request(44890, 6, 5, 3), Request(0, 16378, 0, 1)], 16384), ([Request(0, 150, 0, 1)], 150),
                       ([Request(0, 640, 0, 1)], 640), ([Request(8, 1, 0, 1, False), Request(106, 6, 5, None)], 7)):
        lines.append({"reqs": [list(r.__dict__.values()) for r in reqs], "need": needs_lines(S.step(reqs, S.launch(rows)))})
    other = ServedNeeds(FULL, world=8, rank=0, target=TargetProfile(card="h200-sxm-141gb", batch_invariant=False),
                        capture_sizes=decode["capture_sizes"], k=decode["k"])
    lines.append({"h200": needs_lines(other.step([Request(0, 6, 0, 1)], other.launch(6)))})
    lines.append({"capture_sizes": [list(capture_sizes(5, 1024, 16384)), list(capture_sizes(0, 4, 64))]})
    prompts = {"a": 40, "b": 40, "c": 9, "d": 40, "e": 40}
    before = {"kind": "step", "step": 6, "rows": [["a", 100, 6], ["b", 200, 6], ["e", 300, 6]],
              "emitted": {"a": 6, "b": 2, "e": 1}, "kept": {"e": 4}, "finished": {"e": {"reason": "stop"}}}
    step = {"kind": "step", "step": 7, "rows": [["a", 106, 6], ["b", 206, 6], ["c", 8, 1], ["d", 0, 40], ["e", 306, 6]],
            "new": ["d"], "emitted": {"a": 3, "b": 2, "c": 1}, "finished": {"b": {"reason": "stop"}}}
    greedy = {"a": True, "b": True, "c": False, "d": True, "e": True}
    lines.append({"step_requests": [repr(step_requests(step, before, prompts, greedy)),
                                    repr(step_requests({**step, "kept": {"b": 6, "e": 5}}, before, prompts, greedy))]})
    write("served_needs.direct", lines)
    return {"compile": out, "epoch": epoch}


#: each capture the fold tier resolves and folds, in `fixtures/`, and the profile it folds under
CAPTURES = (
    ("glm53_tp8_moe_l3.rank0", "derived_GLM53_tp8"),
    ("llama31_8b_int8_attn_l0", "derived_LLAMA31_8B_INT8"),
    ("qwen3_235b_a22b_tp8_moe_l47.rank0", "qwen3_235b"),
    ("qwen3_235b_a22b_tp8_moe_l47.rank7", "qwen3_235b"),
    ("qwen3_30b_a3b_tp2_moe_l24.rank0", "derived_QWEN3_30B_A3B_tp2"),
)
#: the ranks each configuration's profile is derived at besides one: those a row or a capture has
WORLDS = {"GLM53": (1, 8), "QWEN3_30B_A3B": (1, 2), "QWEN3_235B_A22B_FP8": (1, 8), "LLAMA32_1B": (1, 2), "QWEN3_14B": (1, 2),
          "OLMOE": (1, 2)}


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, str):
        return norm(x)
    if isinstance(x, (int, float, bool)) or x is None:
        return x
    return norm(repr(x))


def get_profile(prof: str):
    """A profile by module name, or "qwen3_235b": the one the captures' engine served (their config.json, 8 key/value heads
    over 8 ranks, one per rank as vLLM replicates them)."""
    import importlib
    if prof == "qwen3_235b":
        from verity_vllm.replay.profiles import generic
        cfg = json.loads((FIXTURES / "QWEN3_235B_A22B.config.json").read_text())
        return generic.build_profile("QWEN3_235B_A22B", 8, hf_config={**cfg, "num_key_value_heads": 8}, repo="Qwen/Qwen3-235B-A22B",
                                     revision="8efa61729e24bd65b1d152b5ab5409052aa80e65")
    return importlib.import_module(f"verity_vllm.replay.profiles.{prof}").PROFILE


def short(x) -> str:
    """An operand's repr, or past 300 characters its SHA-256 and length (a gather's index lists run to megabytes)."""
    t = norm(repr(x))
    return t if len(t) <= 300 else f"sha256:{hashlib.sha256(t.encode()).hexdigest()} len {len(t)} {t[:80]}"


def part(m) -> dict:
    from verity.circuits.codec import descriptor_id
    n = type(m).__name__
    if hasattr(m, "spec") and hasattr(m, "operands"):
        try:
            sid = descriptor_id(m.spec)
        except Exception:  # noqa: BLE001
            sid = getattr(m.spec, "id", repr(m.spec))
        extra = {k: [part(x) for x in getattr(m, k)] for k in ("before", "also") if getattr(m, k, None)}
        return {"compute": sid, "kind": n, **extra, "rows": m.rows, "operands": [short(o) for o in m.operands],
                "outputs": [short(o) for o in m.outputs], "consumed": len(m.consumed)}
    if n == "Transparent":
        return {"transparent": m.effect, "rows": m.rows, "src": short(m.src), "dst": short(m.dst), "consumed": len(m.consumed)}
    if n == "Unsupported":
        return {"unsupported": m.op, "event": m.event_id, "reason": m.reason, "detail": short(m.detail)}
    return {n: short(m)}


def resolved(path: Path, prof: str) -> list:
    """Every step of a capture resolved by `resolve_step`, each resolution's members canonical."""
    from verity_vllm.replay.events import Note, Root, RunHeader, StorageAlloc
    from verity_vllm.replay.fold.resolver import ResolutionError, StepContext, external_buffers, parts_of, resolve_step
    from verity_vllm.replay.fold.tree import step_events
    from verity_vllm.replay.log import read_log, split_steps
    profile = get_profile(prof)
    header, roots, devices, buffers = None, {}, {}, {}
    out = [{"capture_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "profile": prof}]

    def collect(events, into):
        for ev in events:
            if isinstance(ev, Root):
                into.setdefault(ev.view.alloc, []).append(ev)
    for pre, step in split_steps(read_log(str(path))):
        for ev in pre:
            if isinstance(ev, RunHeader):
                header = ev
            elif isinstance(ev, StorageAlloc):
                devices[ev.alloc] = ev.device
            elif isinstance(ev, Note):
                buffers.update(external_buffers(ev, lambda a: devices.get(a, "")))
        collect(pre, roots)
        if not step:
            continue
        se = step_events(step)
        header = header or RunHeader("?", "", "", {}, {}, {})
        step_roots = {k: list(v) for k, v in roots.items()}
        collect(se.other, step_roots)
        ctx = StepContext(header, se.start, se.sample, list(se.links), step_roots, dict(profile.config), profile, buffers=dict(buffers))
        try:
            res, err = resolve_step(se, ctx), None
        except ResolutionError as e:
            res, err = [], str(e)
        out.append({"step": se.start.step, "rows": len(se.start.rows), "roots": len(se.roots),
                    "events": sum(len(r.ids()) for r in se.roots), "error": err,
                    "target": ctx.scratch.get("x01_num_sms"), "gemm_target": ctx.scratch.get("r13_gemm_target")})
        for i, r in enumerate(res):
            out.append({"step": se.start.step, "resolution": i, "pattern": getattr(r, "pattern", None),
                        "parts": [part(m) for m in parts_of(r)]})
    return out


def folded(path: Path, prof: str) -> list:
    from verity_vllm.replay.fold.fold import fold
    from verity_vllm.replay.log import read_log
    r = fold(read_log(str(path)), get_profile(prof), strict=False, with_program=True)
    out = [{"digest": r.digest, "instances": len(r.instances), "unresolved": r.unresolved, "tp": r.tp,
            "by_spec": dict(sorted(r.report.by_spec.items())), "by_pattern": dict(sorted(r.report.by_pattern.items())),
            "unsupported_ops": r.report.unsupported_ops, "sampled": r.sampled, "discarded": r.discarded}]
    out += [{"error": e} for e in r.errors]
    out += [{"collective": c} for c in r.collectives]
    out += [{"instance": {k: v for k, v in i.items() if k != "seconds"}} for i in r.instances]
    return out


def derived(case: str, world: int) -> list:
    p = get_profile(f"derived_{case}" + (f"_tp{world}" if world > 1 else ""))
    return [{"config": getattr(p, "config", None)},
            {"patterns": [type(x).__module__.rsplit(".", 1)[-1] + "." + type(x).__name__ for x in p.patterns]},
            {"profile": {k: v for k, v in vars(p).items() if k not in ("patterns", "config")}}]


def canonical(lines: list) -> str:
    return "".join(json.dumps(clean(x), sort_keys=True) + "\n" for x in lines)


def entry(fn: Callable[[], list]) -> list:
    try:
        return fn()
    except Exception as e:  # noqa: BLE001  (a refusal is the entry's output)
        return [refusal(e)]


def fold_tier() -> dict[str, str]:
    from verity_vllm.models.dense_generic import HF_CONFIG_DIR
    entries: dict[str, Callable[[], list]] = {}
    for name, prof in CAPTURES:
        path = FIXTURES / f"{name}.jsonl.gz"
        entries[f"resolve.{name}"] = lambda path=path, prof=prof: resolved(path, prof)
        entries[f"fold.{name}"] = lambda path=path, prof=prof: folded(path, prof)
    for cfg in sorted(HF_CONFIG_DIR.glob("*.config.json")):
        case = cfg.name.removesuffix(".config.json")
        for w in WORLDS.get(case, (1,)):
            entries[f"profile.{case}.tp{w}"] = lambda case=case, w=w: derived(case, w)
    return {name: canonical(entry(fn)) for name, fn in entries.items()}


def outputs(tier: str) -> dict[str, str]:
    """{input: its canonical output} of one tier."""
    return fold_tier() if tier == "fold" else compiled()[tier]


def digests(tier: str) -> dict[str, str]:
    return {k: hashlib.sha512(v.encode()).hexdigest() for k, v in sorted(outputs(tier).items())}


def write() -> None:
    RECORD.write_text(json.dumps({t: digests(t) for t in TIERS}, indent=1, sort_keys=True) + "\n")
