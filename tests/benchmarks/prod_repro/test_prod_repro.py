"""The report on synthetic arm and replay directories, shaped as the serving cost benchmark leaves them, and the runner
against a stand-in for that benchmark's runner."""
from __future__ import annotations

import gzip
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import prod_repro as P
import pytest
import replay as R
import serve_tax as S
from verity.channel import PUBLIC

LOAD = "burst"
#: the arms of every job here, named to the report and the runner: their defaults are the benchmark's arms at the
#: published settings where it has them
ARMS = ("--stock", "compiled", "--again", "compiled-again", "--ours", "record")


TMP = Path()


@pytest.fixture(autouse=True)
def _kept_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys.modules[__name__], "TMP", tmp_path)


def kept(d: Path) -> Path:
    """The private directory the synthetic arm or replay at ``d`` keeps its request values in, outside every run dir."""
    return TMP / "private" / d.relative_to(TMP)


def rid(tag: str, i: int) -> str:
    return f"cmpl-{tag}-{i:05d}-0-0123abcd"


def step_trace(out: Path, d: Path, tag: str, config: dict) -> None:
    """What the replay reads of an arm beside a rep's own files: the plan and the arm's step trace, in which the rep
    tagged ``tag`` is two requests of two tokens, the second begun from a 16-token prefix-cache hit."""
    (out / "plan.jsonl").write_text("".join(json.dumps({"i": i, "prompt_ids": [i, i + 1]}) + "\n" for i in range(2)))
    a, b = rid(tag, 0), rid(tag, 1)
    recs = [{"kind": "header", "config": config},
            {"kind": "arrive", "request": a, "before_step": 0, "sampling": {"max_tokens": 2}, "t": 0.0},
            {"kind": "arrive", "request": b, "before_step": 0, "sampling": {"max_tokens": 2}, "t": 0.0},
            {"kind": "step", "step": 0, "rows": [[a, 0, 50], [b, 16, 34]], "cache_hit": {b: 16}, "emitted": {a: 1, b: 1}, "t": 0.1},
            {"kind": "step", "step": 1, "rows": [[a, 50, 1], [b, 50, 1]], "cache_hit": {}, "emitted": {a: 1, b: 1}, "t": 0.2}]
    (kept(d) / "server").mkdir(parents=True, exist_ok=True)
    with gzip.open(kept(d) / "server" / "step_trace.9.jsonl.gz", "wt") as f:
        f.write("".join(json.dumps(r) + "\n" for r in recs))


def corpus_arm(out: Path, name: str, tok_per_s: list[float], *, argv: tuple[str, ...] = (), trace: bool = False,
               arrivals_s: float = 0.001, run: str = "r-1", unserved: int = 0, header: dict | None = None,
               **record: object) -> Path:
    """An arm's directory as `serve_tax.py run` leaves it under the corpus client: each rep two requests of two tokens,
    sent together and done so that the rep's output tokens a second is ``tok_per_s``'s; with ``trace``, a step trace in
    which rep 1's second request begins from a 16-token prefix-cache hit, its header the engine's configuration with
    ``header``'s keys; ``record``'s keys are the arm's record's (an ``error``, ``stopped``)."""
    d = out / name
    (d / "server").mkdir(parents=True)
    ck = out / "ck"
    ck.mkdir(exist_ok=True)
    (ck / "config.json").write_text(json.dumps({"max_position_embeddings": 131072, "n_positions": 262144}))
    (out / "plan.jsonl").write_text("".join(json.dumps({"i": i, "prompt_ids": [i, i + 1]}) + "\n" for i in range(2)))
    (d / "meta.json").write_text(json.dumps({
        "arm": name, "parent": None, "what": name, "model_id": "moonlight", "model": "repo@rev", "client": "corpus",
        "private": str(kept(d)),
        "rates": {LOAD: 1000.0}, "run_id": run, "commit": "c" * 40, "checkpoint": str(ck), "plan": str(out / "plan.jsonl"),
        "server_argv": ["-m", "vllm.entrypoints.openai.api_server", "--max-model-len", "4096", "--seed", "0", *argv],
        "startup_s": 12.5, "loads": [{"load": LOAD, "rep": k, "rate": 1000.0, "requests": 2, "unfinished": 0}
                                     for k in range(1, len(tok_per_s) + 1)], **record}))
    for k, tps in enumerate(tok_per_s, 1):
        rep, done = d / LOAD / f"rep-{k}", 4 / tps
        rep.mkdir(parents=True)
        whole = kept(d) / "client" / LOAD / f"rep-{k}" / "client.jsonl"
        whole.parent.mkdir(parents=True, exist_ok=True)
        whole.write_text("".join(json.dumps(
            {"id": f"{LOAD}{k}-{i:05d}", "i": i, "status": 200 if i >= unserved else 500, "send_unix": 1000.0,
             "first_token_s": done / 2, "done_s": done, "output_ids": [7, i], "chunks": [[done / 2, 1], [done, 1]]}) + "\n"
            for i in range(2)))
        R.S.kept_client(whole, rep)
        (rep / "meta.json").write_text(json.dumps({
            "tag": f"{LOAD}{k}", "rate": 1000.0, "requests": 2, "arrivals_span_s": arrivals_s, "t0_unix": 1000.0,
            "wall_s": done, "unfinished": 0, "schedule": {"steps": 2, "step_tokens": 104, "generation_tokens": 4,
                                                          "prompt_tokens": 100, "prompt_tokens_cached": 40, "preemptions": 0}}))
    if trace:
        step_trace(out, d, f"{LOAD}1", {"enable_prefix_caching": "--no-enable-prefix-caching" not in argv,
                                        "max_model_len": 4096, **(header or {})})
    return d


def replayed(out: Path, ours: str = "record", *, tokens: dict[str, list[int]] | None = None, steps: list[dict] | None = None,
             load: str = LOAD, keep_steps: bool = True, **over: object) -> Path:
    """A replay's directory as `replay.py` leaves it for rep 1 of ``ours``'s pass ``load``: by default every step and
    token as served, by an engine under nothing of the arm's (``served_under``)."""
    w = R.window(out / ours, load, 1)
    got = {"steps": steps if steps is not None else [dict(s) for s in w["steps"]],
           "tokens": {r["engine_id"]: list(r["served"]) for r in w["requests"]} | (tokens or {})}
    d = out / "replay-compiled"
    d.mkdir()
    (d / "replay.json").write_text(json.dumps({
        "arm_dir": str(out / ours), "served_run_id": "r-1", "run_id": "r-1", "load": load, "rep": 1, "mode": "compiled",
        "served_mode": "compiled", "served_window_s": 0.2, "replay_wall_s": 0.3, "engine_ready_s": 9.0,
        "served_under": None, "private": str(kept(d)), **R.compare(w, got), **over}))
    shutil.rmtree(kept(d), ignore_errors=True)
    kept(d).mkdir(parents=True)
    R.write_tokens(kept(d), got["tokens"])
    if keep_steps:
        (kept(d) / "replay_steps.jsonl").write_text("".join(json.dumps(s) + "\n" for s in got["steps"]))
    return d


def job(tmp_path: Path, ours: list[float] = (99.0, 100.0, 101.0), **kw: object) -> Path:
    """A job's out/: stock, stock again and the step record, ours 1% slower than stock unless told."""
    out = tmp_path / "out"
    corpus_arm(out, "compiled", [100.0, 101.0, 102.0])
    corpus_arm(out, "compiled-again", [100.5, 101.0, 101.5])
    corpus_arm(out, "record", list(ours), trace=True, **kw)
    return out


def run(out: Path, *argv: str) -> tuple[int, str, dict]:
    rc = P.main(["report", str(out), "--load", LOAD, *ARMS, *argv])
    return rc, (out / "prod_repro.txt").read_text(), json.loads((out / "prod_repro.json").read_text())


def test_a_replayed_window_prints_the_settings_and_the_three_lines(tmp_path: Path, capsys: pytest.CaptureFixture):
    out = job(tmp_path)
    replayed(out)
    rc, txt, r = run(out)
    assert rc == 0 and capsys.readouterr().out == txt and r["failed"] == []
    # first the context limit the arms were started at
    assert txt.startswith("prod_repro: context limit 4,096 tokens, given outright to record and compiled\n"
                          "prod_repro: load burst; stock compiled, stock again compiled-again, ours record; run r-1, commit "
                          + "c" * 40 + "\nmodel: repo@rev, as the benchmark names it\n")
    # how far each arm and the replay got comes first, from their own records
    assert ("what ran:\n"
            "  compiled: up in 12.5 s; the load served 3 times, 6 requests, every one finished\n"
            "  compiled-again: up in 12.5 s; the load served 3 times, 6 requests, every one finished\n"
            "  record: up in 12.5 s; the load served 3 times, 6 requests, every one finished\n"
            "  the replay: ended in 0 s, its engine ready in 9 s; the served window took 0 s\n"
            "  the replay's engine: vLLM's own (record serves with no other vLLM plugin of ours than its record)\n"
            "settings of record, with compiled's beside:\n") in txt
    assert ("tokens: reproduced: 2 requests replayed, 4 served tokens compared with 4 replayed, 0 differ in 0 requests\n"
            "  2 engine steps, 0 with other rows than the served schedule; 1 requests began from a prefix-cache hit, the "
            "longest 16 tokens\n"
            "  served compiled, replayed compiled; the window's requests: 2 greedy\n"
            "  the window: every request of the load's rep") in txt
    # the cost is the benchmark's tax of the arms' output tokens a second over reps, with its interval and its floor
    ref, mine = (S.summary(x) for x in ([100.0, 101.0, 102.0], [99.0, 100.0, 101.0]))
    want = S.tax(ref, mine)
    assert r["cost"]["value"] == pytest.approx(want["value"]) and r["cost"]["passes"]["ci95"] == pytest.approx(want["ci95"])
    assert r["cost"]["how"]["client"] == "corpus" and r["cost"]["noise_floor"]["arm"] == "compiled-again"
    # one lifetime an arm: no interval over lifetime pairs, so no verdict; the interval printed is over the passes
    assert (f"cost: record over compiled {100 * want['value']:+.2f}% of stock's serving time; under 1%: not shown, each "
            "arm has one server lifetime, and the verdict reads the interval over lifetime pairs\n"
            "  passes taken as independent, 95% interval [") in txt
    assert "]: over 3 and 3 reps, at 1000 requests a second, which stock did not keep up with" in txt
    assert r["cost"]["verdict"] == "not shown" and r["cost"]["lifetimes"] == {"pairs": 1, "served": 1, "ci95": None}
    assert "\n  noise floor, beside and not added: compiled-again over compiled" in txt
    assert ", passes taken as independent\n" in txt and r["cost"]["noise_floor"]["leaves_out_zero"] is False
    assert "STOCK DIFFERS FROM STOCK" not in txt
    # this synthetic trace is not the adapter's step trace, and the scheduler replay's loader refuses it
    assert "advice: not measured: the scheduler replay refuses the pass: not a verity-vllm/step-trace/v1 trace\n" in txt
    assert txt.endswith("prod_repro: 2 of 3 lines measured\n")


def test_a_replayed_token_that_differs_fails_the_job_naming_the_token_and_the_step(tmp_path: Path):
    out = job(tmp_path)
    b = rid(f"{LOAD}1", 1)
    replayed(out, tokens={b: [7, 9]})
    rc, txt, r = run(out)
    assert rc == 1 and r["tokens"]["reproduces"] is False
    assert (r["tokens"]["tokens_before_first_difference"], r["tokens"]["tokens_given_back"]) == (3, 3)
    # the first token that differs: its request and position and the step that emitted it, and no id of either side
    assert ("tokens: FAILED: 2 requests replayed, 4 served tokens compared with 4 replayed, 1 differ in 1 requests\n"
            f"  the first token that differs: request {b} position 1; serving emitted it in "
            "step 1 of the window\n"
            f"  request {b} position 1 (served 2 tokens, replayed 2; 1 positions differ)\n") in txt
    assert r["tokens"]["differing"][0] | {"ended": None, "step": 1} == r["tokens"]["differing"][0]
    assert "served_id" not in r["tokens"]["differing"][0] and "replayed id" not in txt
    assert r["failed"] == [f"request {b} position 1 (served 2 tokens, replayed 2; 1 positions differ)"]
    assert txt.endswith("prod_repro: 2 of 3 lines measured; FAILED: the replay differs from what was served\n")
    # of two requests that differ, the first is the one whose token serving emitted in the earlier step
    shutil.rmtree(out / "replay-compiled")
    a = rid(f"{LOAD}1", 0)
    replayed(out, tokens={a: [7, 5], b: [3, 1]})
    _, txt, r = run(out)
    assert [d["request"] for d in r["tokens"]["differing"]] == [b, a]
    assert f"the first token that differs: request {b} position 0; serving emitted it in step 0" in txt


def test_a_replay_that_stops_short_or_runs_another_schedule_fails_too(tmp_path: Path):
    out = job(tmp_path)
    a, b = rid(f"{LOAD}1", 0), rid(f"{LOAD}1", 1)
    replayed(out, tokens={a: [7]})
    rc, txt, r = run(out)
    assert rc == 1 and f"request {a} position 1 (served 2 tokens, replayed 1; 1 positions differ)" in txt
    assert (r["tokens"]["tokens_before_first_difference"], r["tokens"]["tokens_given_back"], r["tokens"]["tokens_differing"]) \
        == (3, 3, 1)
    assert f"the first token that differs: request {a} position 1: the replay ended before it; serving" in txt
    shutil.rmtree(out / "replay-compiled")
    # the same tokens from other rows: the replay did not run the served schedule, and the first step says how
    other = [{"step": 0, "rows": [[a, 0, 50], [b, 0, 50]]}, {"step": 1, "rows": [[a, 50, 1], [b, 50, 1]]}]
    replayed(out, steps=other)
    rc, txt, r = run(out)
    assert rc == 1 and r["tokens"]["tokens_differing"] == 0
    assert "1 of 2 steps' rows differ from the served schedule, the first step 0" in txt
    assert (f'  the first step that differs: step 0 of the window\'s 2: serving ran [["{b}",16,34]] where the replay ran '
            f'[["{b}",0,50]] (a row: request, first position, tokens; the first 3 of each side\'s own)\n') in txt
    assert r["tokens"]["first_step"] == {"step": 0, "steps": 2, "served": [[b, 16, 34]], "replayed": [[b, 0, 50]],
                                         "replay_kept_steps": True}
    # a replay that ran fewer steps, and one that kept none
    shutil.rmtree(out / "replay-compiled")
    replayed(out, steps=[{"step": 0, "rows": [[a, 0, 50], [b, 16, 34]]}])
    txt = run(out)[1]
    assert "the first step that differs: step 1 of the window's 2: serving ran" in txt
    assert "where the replay ran no such step" in txt
    shutil.rmtree(out / "replay-compiled")
    replayed(out, steps=other, keep_steps=False)
    assert "where the replay kept no steps to say what it ran" in run(out)[1]


def end_step(out: Path, ended: bool) -> str:
    """Add a third step to the record arm's served trace, one that emits nothing: the second request scheduled once
    more, after both requests ``ended`` in the step before it or while that request still runs. The request."""
    f, b = kept(out / "record") / "server" / "step_trace.9.jsonl.gz", rid(f"{LOAD}1", 1)
    with gzip.open(f, "rt") as lines:
        recs = [json.loads(x) for x in lines]
    recs[-1]["finished"] = {rid(f"{LOAD}1", 0): "length", b: "length"} if ended else {rid(f"{LOAD}1", 0): "length"}
    recs.append({"kind": "step", "step": 2, "rows": [[b, 51, 6]], "cache_hit": {}, "emitted": {}, "finished": {}, "t": 0.3})
    with gzip.open(f, "wt") as lines:
        lines.write("".join(json.dumps(r) + "\n" for r in recs))
    return b


def test_a_step_after_a_requests_end_that_emitted_nothing_is_counted_and_is_no_difference(tmp_path: Path):
    def served_twice(out: Path) -> list[dict]:
        return [dict(s) for s in R.window(out / "record", LOAD, 1)["steps"][:2]]

    # serving planned one more step for a request before it learned the request had ended, and dropped its output;
    # the replay, which ends with its last request, ran no such step
    out = job(tmp_path)
    end_step(out, ended=True)
    replayed(out, steps=served_twice(out))
    rc, txt, r = run(out)
    assert json.loads((out / "replay-compiled" / "replay.json").read_text()) | {
        "bit_exact": False, "steps_differing": 1, "first_differing_step": 2} == json.loads(
            (out / "replay-compiled" / "replay.json").read_text())
    assert rc == 0 and r["tokens"]["reproduces"] is True and r["failed"] == []
    assert r["tokens"] | {"steps_served": 3, "steps_differing": 0, "first_differing_step": None, "steps_after_end": [2],
                          "first_step": None, "record_disagrees": False} == r["tokens"]
    assert ("tokens: reproduced: 2 requests replayed, 4 served tokens compared with 4 replayed, 0 differ in 0 requests\n"
            "  1 step after a request's end, no token, not replayed: step 2 of the window's 3 (serving had planned each "
            "before it learned its requests had ended, and dropped what it computed: counted here, and no difference)\n"
            "  3 engine steps, 0 with other rows than the served schedule; ") in txt
    assert txt.endswith("prod_repro: 2 of 3 lines measured\n")
    # a step the replay ran that serving did not still fails, beside the counted one
    shutil.rmtree(out / "replay-compiled")
    replayed(out, steps=[*served_twice(out), {"step": 3, "rows": [[rid(f"{LOAD}1", 0), 51, 6]]}])
    rc, txt, r = run(out)
    assert rc == 1 and r["tokens"]["steps_after_end"] == [2] and r["tokens"]["steps_differing"] == 1
    assert "the first step that differs: step 3 of the window's 3: serving ran no such step where the replay ran" in txt
    # the same no-token step of a request that had not ended is a missing step, and fails
    out = job(tmp_path / "live")
    b = end_step(out, ended=False)
    replayed(out, steps=served_twice(out))
    rc, txt, r = run(out)
    assert rc == 1 and r["tokens"]["reproduces"] is False and r["tokens"]["steps_after_end"] == []
    assert "tokens: FAILED: 2 requests replayed, 4 served tokens compared with 4 replayed, 0 differ in 0 requests\n" in txt
    assert "1 of 3 steps' rows differ from the served schedule, the first step 2" in txt
    assert f'the first step that differs: step 2 of the window\'s 3: serving ran [["{b}",51,6]] where the replay ran no such step' in txt
    assert "after a request's end" not in txt
    # and so is a replay that kept no steps to say which it ran: the record's count stands
    out = tmp_path / "out"
    shutil.rmtree(out / "replay-compiled")
    replayed(out, steps=served_twice(out), keep_steps=False)
    rc, txt, r = run(out)
    assert rc == 1 and r["tokens"]["steps_differing"] == 1 and r["tokens"]["steps_after_end"] == []


def test_the_kept_tokens_are_compared_not_the_replays_own_count(tmp_path: Path):
    out = job(tmp_path)
    d = replayed(out, tokens={rid(f"{LOAD}1", 1): [7, 9]})
    rec = json.loads((d / "replay.json").read_text())
    (d / "replay.json").write_text(json.dumps(rec | {"requests_tokens_differing": 0, "token_positions_differing": 0,
                                                     "bit_exact": True, "requests_differing": []}))
    rc, txt, r = run(out)
    assert rc == 1 and r["tokens"]["record_disagrees"] and "1 differ in 1 requests" in txt
    assert "the replay's record (replay.json) and the tokens it kept disagree" in txt


def test_without_a_replay_of_this_window_the_tokens_are_not_measured(tmp_path: Path):
    out = job(tmp_path)
    rc, txt, r = run(out)
    assert rc == 0 and r["tokens"] == {"measured": False, "why": "no replay ran (no replay.json in replay-compiled)"}
    assert txt.endswith("prod_repro: 1 of 3 lines measured\n")
    # a replay of another job's serve of the same arm, or of another rep, is not this window's
    for other in ({"served_run_id": "r-0"}, {"rep": 2}, {"arm_dir": str(out / "compiled")}):
        shutil.rmtree(out / "replay-compiled", ignore_errors=True)
        replayed(out, **other)
        rc, txt, r = run(out)
        assert rc == 0 and not r["tokens"]["measured"] and "tokens: not measured: the replay in" in txt
        assert "is of another window" in txt


def test_what_ran_names_the_arm_that_failed_the_one_that_stopped_and_a_replay_that_did_not_end(tmp_path: Path):
    out = tmp_path / "out"
    corpus_arm(out, "compiled", [], error="RuntimeError: the server exited 1 before it was ready", startup_s=None)
    corpus_arm(out, "record", [99.0], trace=True, stopped={"before": LOAD, "rep": 2, "need_s": 310.0, "stop_at": "11:20Z"})
    (out / "replay-compiled.log").write_text("Traceback (most recent call last):\n  ...\nSystemExit: steps [3] hold rows of another load\n\n")
    rc = P.main(["report", str(out), "--load", LOAD, "--again", "", "--stock", "compiled", "--ours", "record", "--expect-replay"])
    txt, r = (out / "prod_repro.txt").read_text(), json.loads((out / "prod_repro.json").read_text())
    assert ("prod_repro: load burst; stock compiled, stock again not served, ours record; run r-1, commit " + "c" * 40) in txt
    assert ("what ran:\n"
            "  compiled: FAILED: RuntimeError (the class of its record's error; its server left no log); NOTHING of the "
            "load was served\n"
            "  record: STOPPED before burst rep 2 (--stop-at 11:20Z: the pass needed 310.0 s); up in 12.5 s; the load "
            "served 1 time, 2 requests, every one finished\n"
            "  the replay: DID NOT END; the last exception its log names: SystemExit\n") in txt
    # a replay that was asked for and did not end fails the job, and the tokens line says where it stopped
    assert rc == 1 and r["failed"] == ["a replay was asked for and the tokens line is not measured"]
    # where the failed arm's server left a log, the line names the first exception in it: the record's error is the
    # last thing that failed, and the cause is above it
    (out / "compiled/server").mkdir(parents=True, exist_ok=True)
    (out / "compiled/server/server.log").write_text(
        "INFO 11-12 [model.py:1] Using max model len 262144\n"
        "(EngineCore pid=7) ERROR 11-12 [core.py:9] torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 24.00 GiB.\n"
        "RuntimeError: Engine core initialization failed. See root cause above.\n")
    P.main(["report", str(out), "--load", LOAD, "--again", "", "--stock", "compiled", "--ours", "record", "--expect-replay"])
    assert ("  compiled: FAILED: RuntimeError (the class of its record's error; the first exception its server's log "
            "names: OutOfMemoryError); NOTHING of the load was served\n") in (out / "prod_repro.txt").read_text()
    (out / "compiled/server/server.log").write_text("INFO 11-12 [model.py:1] Using max model len 262144\n")
    P.main(["report", str(out), "--load", LOAD, "--again", "", "--stock", "compiled", "--ours", "record", "--expect-replay"])
    assert "(the class of its record's error; its server's log names no exception)" in (out / "prod_repro.txt").read_text()
    assert ("tokens: not measured: the replay did not end (no replay.json in replay-compiled); the last exception its "
            "log names: SystemExit") in txt
    assert "cost: not measured: compiled did not serve load burst" in txt
    assert txt.endswith("prod_repro: 0 of 3 lines measured; FAILED: a replay was asked for and the tokens line is not "
                        "measured; not served whole: compiled, record\n")
    assert r["ran"]["arms"]["compiled"] | {"started": True, "ok": False, "passes": 0} == r["ran"]["arms"]["compiled"]
    # an arm with no record never started; a replay with no log never did either; unfinished requests are counted
    shutil.rmtree(out / "compiled")
    (out / "replay-compiled.log").unlink()
    meta = json.loads((out / "record/meta.json").read_text())
    (out / "record/meta.json").write_text(json.dumps(meta | {"stopped": None, "loads": [
        {"load": LOAD, "rep": 1, "requests": 2, "unfinished": 1}]}))
    rc = P.main(["report", str(out), "--load", LOAD, "--again", "", "--stock", "compiled", "--ours", "record", "--expect-replay"])
    txt = (out / "prod_repro.txt").read_text()
    assert rc == 1 and "  compiled: NOT SERVED: the job holds no record of it (no compiled/meta.json): it did not start\n" in txt
    assert "  record: up in 12.5 s; the load served 1 time, 2 requests, 1 UNFINISHED\n" in txt
    assert "  the replay: DID NOT END: it left no log, so it did not start\n" in txt
    assert "tokens: not measured: the replay did not end (no replay.json in replay-compiled); it left no log\n" in txt
    # the job with no replay asked for: the same files are no failure
    rc = P.main(["report", str(out), "--load", LOAD, "--again", "", "--stock", "compiled", "--ours", "record"])
    assert rc == 0 and "  the replay: none was asked for\n" in (out / "prod_repro.txt").read_text()
    # ours never served: every line says so and the report stands
    shutil.rmtree(out / "record")
    rc = P.main(["report", str(out), "--load", LOAD, "--again", "", "--stock", "compiled", "--ours", "record", "--expect-replay"])
    txt = (out / "prod_repro.txt").read_text()
    assert rc == 1 and "tokens: not measured: record was not served\n" in txt and "  prefix caching: not read (record was not served)" in txt
    assert "model: not read, as the benchmark names it\n" in txt


def test_stock_served_once_has_no_noise_floor(tmp_path: Path):
    out = tmp_path / "out"
    corpus_arm(out, "compiled", [100.0, 101.0, 102.0])
    corpus_arm(out, "record", [99.0, 100.0, 101.0], trace=True)
    replayed(out)
    rc, txt, r = run(out, "--again", "")
    assert rc == 0 and r["arms"] == {"stock": "compiled", "again": None, "ours": "record", "served": ["compiled", "record"]}
    assert "stock compiled, stock again not served, ours record;" in txt
    assert r["cost"]["measured"] and r["cost"]["noise_floor"] is None
    assert "\n  noise floor, beside and not added: not measured (stock was not served a second time)\n" in txt
    assert list(r["ran"]["arms"]) == ["compiled", "record"] and txt.endswith("prod_repro: 2 of 3 lines measured\n")


def test_files_the_benchmarks_readers_refuse_end_their_lines_and_not_the_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    out = job(tmp_path)
    replayed(out)
    real = S.arm_metrics

    def refuses(d: Path, *a: object) -> dict:
        if d.name == "compiled":
            raise SystemExit("compiled/burst/rep-1: vLLM's client counted this pass's goodput against another SLO")
        return real(d, *a)

    monkeypatch.setattr(S, "arm_metrics", refuses)
    rc, txt, r = run(out)
    why = "compiled's metrics can't be read from the job's files: SystemExit"
    assert rc == 0 and r["ran"]["unread"] == {"compiled": why} and f"\n  {why}\n" in txt
    assert "  prefix caching: on (the engine's configuration; the cache served 40.0% of the load's prompt tokens); compiled's files can't be read\n" in txt
    assert "cost: not measured: compiled did not serve load burst" in txt and "tokens: reproduced" in txt
    # a record that is not JSON, a step trace cut short: the part that reads it says so
    monkeypatch.setattr(S, "arm_metrics", real)
    (kept(out / "record") / "server/step_trace.9.jsonl.gz").write_bytes(b"not gzip")
    rc, txt, r = run(out)
    assert rc == 0 and "record's settings can't be read from the job's files: BadGzipFile" in r["ran"]["unread"]["record"]
    assert "tokens: not measured: the served window or the replay's tokens can't be read back: BadGzipFile" in txt
    assert "  prefix caching: not read (record's files can't be read)\n" in txt and "cost: record over compiled" in txt


def test_a_setting_the_serve_did_not_turn_on_is_off(tmp_path: Path):
    out = tmp_path / "out"
    corpus_arm(out, "compiled", [100.0, 101.0])
    corpus_arm(out, "record", [99.0, 100.0], trace=True, argv=("--no-enable-prefix-caching", "--enforce-eager"))
    _, txt, r = run(out)
    mine, stock = r["settings"]["record"], r["settings"]["compiled"]
    assert (mine["prefix_caching"]["state"], mine["speculative_decoding"]["state"], mine["compiled"]["state"]) == ("off",) * 3
    # stock kept no step trace: its prefix cache is on by what its engine's counters say it served
    assert stock["prefix_caching"] == {"state": "on", "by": "the cache served 40.0% of the load's prompt tokens", "cached_share": 0.4}
    assert "  prefix caching: off (--no-enable-prefix-caching); DIFFERS; compiled: on (" in txt
    assert "  speculative decoding: off (no --speculative-config in the launch line); compiled: off (" in txt
    assert ("  context limit: 4,096 tokens (the engine took it; --max-model-len 4096), BELOW the model's own 131,072 "
            "(config.json max_position_embeddings); compiled: 4,096 tokens (--max-model-len 4096), BELOW the model's own "
            "131,072 (config.json max_position_embeddings)\n") in txt
    assert "  circuit compiled ahead of serving: no: nothing in this job compiles the settings' circuit" in txt
    # a cost between arms at different settings is printed, and shows nothing of our changes
    assert "; under 1%: not shown, the arms are not at the same settings\n" in txt
    assert ("  NOT at the same settings: record and compiled differ in prefix caching, torch.compile and CUDA graphs, so "
            "the figure is not our changes' cost\n") in txt
    assert r["cost"]["settings_differ"] == ["prefix caching", "torch.compile and CUDA graphs"]
    assert r["cost"]["verdict"] == "not shown"


def test_the_value_settings_in_force_are_the_adapters_record_as_each_server_and_the_replay_kept_it(tmp_path: Path):
    """An arm's record and the replay's hold the adapter's record of the value settings in force (the benchmark's
    ``settings``): the report keeps each by the variables' names, the canonical top-k's switch and the digest
    (`prod_repro.named_settings`), and names the variables ours's differs from stock's in and the replay's from ours's.
    A job whose directories hold none says not recorded."""
    out = job(tmp_path)
    replayed(out)
    _, txt, r = run(out)
    assert "\n  value settings in force: not recorded (no arm's record and no replay's holds the adapter's record of them)\n" in txt
    assert r["value_settings"] == {"arms": {"compiled": {"compiled": None}, "record": {"record": None}}, "replay": None,
                                   "lifetimes_differ": [], "differ": {"ours_from_stock": None, "replay_from_ours": None}}
    # the records as the benchmark makes them (`serve_tax.value_settings`): stock's server's, ours's with the canonical
    # top-k besides, and a replay's engine's, which is given another variable and lacks one the servers have
    base = {"NCCL_P2P_DISABLE": "1", "VLLM_API_KEY": "a credential's value", "HOME": "/no/value/setting"}
    served = base | {"VLLM_BATCH_INVARIANT": "0"}
    stock, ours = S.value_settings(served), S.value_settings(served | {"VERITY_DSA_TOPK": "canonical"})
    replay = S.value_settings(base | {"VERITY_DSA_TOPK": "canonical", "VLLM_ENABLE_V1_MULTIPROCESSING": "0"})
    assert (len(stock["values"]), len(ours["values"]), len(replay["values"])) == (3, 4, 4)
    out = tmp_path / "kept" / "out"
    corpus_arm(out, "compiled", [100.0, 101.0, 102.0], settings=stock)
    corpus_arm(out, "compiled-again", [100.5, 101.0, 101.5], settings=stock)
    corpus_arm(out, "record", [99.0, 100.0, 101.0], trace=True, settings=ours)
    replayed(out, settings=replay)
    _, txt, r = run(out)
    assert ("\n  circuit compiled ahead of serving: no: nothing in this job compiles the settings' circuit\n"
            "  value settings in force, the adapter's record of each server's environment (serve_tax.value_settings): "
            f"compiled 3 set, SHA-512 {stock['digest'][:12]}; record 4 set, SHA-512 {ours['digest'][:12]}, differing from "
            f"compiled's in VERITY_DSA_TOPK; the replay's engine 4 set, SHA-512 {replay['digest'][:12]}, differing from "
            "record's in VLLM_BATCH_INVARIANT, VLLM_ENABLE_V1_MULTIPROCESSING\ntokens: ") in txt
    named = P.named_settings
    assert named(ours) == {"names": sorted(ours["values"]), "values": {"VERITY_DSA_TOPK": "canonical"}, "digest": ours["digest"]}
    assert r["value_settings"] == {
        "arms": {"compiled": {"compiled": named(stock)}, "record": {"record": named(ours)}}, "replay": named(replay),
        "lifetimes_differ": [],
        "differ": {"ours_from_stock": ["VERITY_DSA_TOPK"],
                   "replay_from_ours": ["VLLM_BATCH_INVARIANT", "VLLM_ENABLE_V1_MULTIPROCESSING"]}}
    # a credential is in the record by its name alone, and the difference is in no verdict
    assert "a credential's value" not in txt + json.dumps(r) and "settings_differ" not in r["cost"]
    # a job in lifetimes: each lifetime's record is kept; an arm whose lifetimes hold different ones says so, and a
    # side with no record is not recorded and compared with nothing
    out = tmp_path / "lifetimes" / "out"
    for k, mine in enumerate((ours, replay), 1):
        corpus_arm(out, f"compiled.{k}", [100.0, 101.0], arm="compiled", lifetime=k, reps=2)
        corpus_arm(out, f"record.{k}", [99.0, 100.0], trace=True, arm="record", lifetime=k, reps=2, settings=mine)
    replayed(out, "record.1", settings=ours)
    _, txt, r = run(out, "--again", "")
    assert ("(serve_tax.value_settings): compiled not recorded; "
            f"record 4 set, SHA-512 {ours['digest'][:12]}; the replay's engine 4 set, SHA-512 {ours['digest'][:12]}, the "
            "same as record's\n"
            "  NOT ONE RECORD: record's lifetimes hold different value settings; the line above reads its first "
            "lifetime's\ntokens: ") in txt
    assert r["value_settings"]["arms"] == {"compiled": {"compiled.1": None, "compiled.2": None},
                                           "record": {"record.1": named(ours), "record.2": named(replay)}}
    assert r["value_settings"]["lifetimes_differ"] == ["record"]
    assert r["value_settings"]["differ"] == {"ours_from_stock": None, "replay_from_ours": []}
    # a record that is not in the adapter's form ends this line and not the report
    (out / "record.1" / "meta.json").write_text(json.dumps(
        json.loads((out / "record.1" / "meta.json").read_text()) | {"settings": {"schema": "another"}}))
    _, txt, r = run(out, "--again", "")
    assert "\n  value settings in force: the adapter's record of them can't be read from the job's files: KeyError\n" in txt
    assert r["value_settings"]["unread"] and "tokens: reproduced" in txt


def test_speculative_decoding_and_the_models_own_limit_are_read_from_the_launch_line(tmp_path: Path):
    out = tmp_path / "out"
    spec = ("--speculative-config.method", "mtp", "--speculative-config.num_speculative_tokens", "5")
    corpus_arm(out, "compiled", [100.0, 101.0], argv=(*spec, "--max-model-len=131072"))
    corpus_arm(out, "record", [100.0, 101.0], argv=(*spec, "--kv-cache-dtype", "fp8", "--max-model-len=131072"))
    _, txt, r = run(out)
    assert r["settings"]["record"]["speculative_decoding"] == {"state": "on", "by": " ".join(spec),
                                                               "draft_accepted_share": None, "accepted_per_draft": None}
    assert ("  speculative decoding: on (--speculative-config.method mtp --speculative-config.num_speculative_tokens 5); "
            "compiled: on (") in txt
    # the KV cache's type is the launch line's, and an arm that does not share it is not at the same settings
    assert ("  KV cache: fp8 (--kv-cache-dtype); DIFFERS; compiled: the engine's default (no --kv-cache-dtype in the "
            "launch line)\n") in txt
    assert r["cost"]["settings_differ"] == ["the KV cache's type"]
    assert P.flags(["--speculative-config={}", "--seed", "0"], ("--speculative",)) == "--speculative-config={}"
    assert r["settings"]["record"]["context_limit"] == {
        "tokens": 131072, "given": "131072", "by": None,
        "model": {"tokens": 131072, "key": "max_position_embeddings"}, "models_own": True}
    assert ("  context limit: 131,072 tokens (--max-model-len 131072), the model's own 131,072 (config.json "
            "max_position_embeddings); compiled: 131,072 tokens (") in txt
    # an arm with neither a step trace nor a counted hit: nothing confirms vLLM's default
    for rep in (out / "record" / LOAD).glob("rep-*/meta.json"):
        rep.write_text(json.dumps(json.loads(rep.read_text()) | {"schedule": None}))
    (out / "ck" / "config.json").unlink()
    _, txt, r = run(out)
    assert r["settings"]["record"]["prefix_caching"]["state"] == "not confirmed"
    assert ("131,072 tokens (--max-model-len 131072), the model's own limit not read (no config.json at the checkpoint "
            "on this machine)") in txt


def test_a_limit_left_to_vllm_is_the_engines_own_and_the_engine_says_what_the_launch_line_does_not(tmp_path: Path):
    out = tmp_path / "out"
    corpus_arm(out, "compiled", [100.0, 101.0], argv=("--max-model-len", "auto"))
    corpus_arm(out, "record", [100.0, 101.0], argv=("--max-model-len", "auto"), trace=True, header={
        "max_model_len": 202752, "kv_cache_dtype": "fp8", "speculative": {"method": "mtp", "num_speculative_tokens": 5}})
    rc, txt, r = run(out)
    # `auto` is resolved by the engine alone: ours kept its engine's configuration, stock kept none
    assert rc == 0 and r["settings"]["record"]["context_limit"] | {
        "tokens": 202752, "given": "auto", "by": "the engine took it"} == r["settings"]["record"]["context_limit"]
    assert r["settings"]["compiled"]["context_limit"]["tokens"] is None
    assert ("  context limit: 202,752 tokens (the engine took it; --max-model-len auto), the model's own 131,072 "
            "(config.json max_position_embeddings); compiled: not resolved (--max-model-len auto; the arm kept no step "
            "trace and its server's log does not say what its engine took)\n") in txt
    # two launch lines that both leave it to vLLM are at the same limit; the other settings are the engine's word
    assert "the context limit" not in r["cost"]["settings_differ"]
    assert "  KV cache: fp8 (the engine's configuration: fp8); DIFFERS; compiled: the engine's default (" in txt
    assert "  speculative decoding: on (the engine's configuration: method mtp, num_speculative_tokens 5); DIFFERS; " in txt
    # stock keeps no step trace: its limit is the one vLLM's own log says it fitted, and one that differs is said
    log = out / "compiled/server/server.log"
    log.write_text("INFO 11-12 kv_cache_utils.py:1 Auto-fit max_model_len: reduced from 1048576 to 202752 to fit in "
                   "available GPU memory (61.2 GiB available for KV cache)\n")
    _, txt, r = run(out)
    assert r["settings"]["compiled"]["context_limit"]["tokens"] == 202752
    assert ("; compiled: 202,752 tokens (its server's log: Auto-fit max_model_len: reduced from 1048576 to 202752; "
            "--max-model-len auto), the model's own 131,072 (") in txt and "the context limit" not in r["cost"]["settings_differ"]
    log.write_text("x\nINFO Auto-fit max_model_len: full model context length 65536 fits in available GPU memory\n")
    _, txt, r = run(out)
    assert "; DIFFERS; compiled: 65,536 tokens (its server's log: Auto-fit max_model_len: full model context length 65536 fits; " in txt
    assert "BELOW the model's own 131,072" in txt and "the context limit" in r["cost"]["settings_differ"]
    log.unlink()
    _, txt, r = run(out)
    mine = r["settings"]["record"]
    other = {**mine, "context_limit": {**mine["context_limit"], "tokens": None, "given": "65536"}}
    assert P.settings_differ(mine, other) == ["the context limit"]
    assert P.settings_differ(mine, {**mine, "context_limit": {**mine["context_limit"], "tokens": 4096}}) == ["the context limit"]
    # the drafts' acceptance is the benchmark's counters', beside the launch line that turned them on
    reps = {"loads": {LOAD: [{"prompt_cached_share": 0.4, "draft_accepted_share": 0.5, "accepted_per_draft": 2.5}]}}
    spec = P.settings(out / "record", reps, LOAD)["speculative_decoding"]
    assert spec["by"].endswith("; 50.0% of its draft tokens accepted, 2.50 a draft") and spec["accepted_per_draft"] == 2.5
    # a setting the launch line turns on and the step trace's header does not hold: the replay's engine would lack it
    shutil.rmtree(out / "record")
    line = ("--speculative-config.method", "mtp", "--kv-cache-dtype", "fp8")
    corpus_arm(out, "record", [100.0, 101.0], argv=line, trace=True)
    _, txt, r = run(out)
    assert ("  speculative decoding: on (--speculative-config.method mtp; the step trace's header holds none, and the "
            "replay's engine is built from the header); DIFFERS; compiled: off (") in txt
    assert "  KV cache: fp8 (--kv-cache-dtype; the step trace's header holds none, and the replay's engine is built from the header); " in txt
    shutil.rmtree(out / "record")
    corpus_arm(out, "record", [100.0, 101.0], argv=line, trace=True,
               header={"kv_cache_dtype": "fp8_ds_mla", "speculative": {"method": "mtp"}})
    _, txt, r = run(out)
    assert "  speculative decoding: on (--speculative-config.method mtp; the engine's configuration: method mtp); DIFFERS; " in txt
    assert "  KV cache: fp8 (--kv-cache-dtype; the engine's configuration: fp8_ds_mla); DIFFERS; " in txt


def test_tokens_a_second_are_no_cost_where_stock_kept_up_or_an_arm_left_requests_unserved(tmp_path: Path):
    out = tmp_path / "out"
    corpus_arm(out, "compiled", [100.0, 101.0], arrivals_s=0.039)    # each rep ends within 0.001 s of its last arrival
    corpus_arm(out, "record", [99.0, 100.0], trace=True, arrivals_s=0.039)
    _, txt, r = run(out)
    assert not r["cost"]["measured"] and r["cost"]["how"]["kept_up"] and r["cost"]["reading"]["value"] == pytest.approx(0.0101, abs=1e-3)
    assert "cost: not measured: compiled kept up with the arrivals" in txt and "send faster" in txt
    shutil.rmtree(out)
    corpus_arm(out, "compiled", [100.0, 101.0])
    corpus_arm(out, "record", [99.0, 100.0], trace=True, unserved=1)
    _, txt, r = run(out)
    assert r["cost"] == {"measured": False, "why": "the arms did not serve the same tokens: record left 2 requests unserved"}
    shutil.rmtree(out / "compiled")
    _, txt, r = run(out)
    assert "cost: not measured: compiled did not serve load burst" in txt and "; compiled was not served" in txt


def result(tok: float) -> dict:
    """A pass's result as vLLM's client saves it, with the keys the benchmark reads."""
    return {"completed": 200, "failed": 0, "duration": 100.0, "total_input_tokens": 51200, "total_output_tokens": int(tok * 100),
            "request_throughput": 2.0, "request_goodput": 1.5, "output_throughput": tok, "total_token_throughput": tok + 512.0,
            "median_ttft_ms": 400.0, "p99_ttft_ms": 900.0, "median_tpot_ms": 30.0, "p99_tpot_ms": 45.0,
            "median_itl_ms": 29.0, "p99_itl_ms": 70.0}


def bench_arm(out: Path, name: str, passes: dict[str, list[float]], ids: str | None = None,
              argv: tuple[str, ...] = ("--max-model-len", "4096"), meta: dict | None = None, schedule: dict | None = None,
              t0: float = 1000.0) -> None:
    """An arm's directory as `serve_tax.py run` leaves it under vLLM's client, which keeps no request's ids; with
    ``ids``, the arm's server kept them for rep 1 of that pass (a line a request, gzipped as the runner leaves them),
    beside its step trace. ``meta`` is more of its record, ``schedule`` the engine's counters each of its passes'
    records hold, and ``t0`` when its first pass began, each next one 200 s on."""
    d = out / name
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({
        "arm": name, "parent": None, "what": name, "model_id": "glm53", "model": "repo@rev", "client": "vllm-bench", "rates": {},
        "private": str(kept(d)),
        "run_id": "r-1", "commit": "c" * 40, "server_argv": list(argv), "startup_s": 300.0,
        "passes": {p: {"load": p.rpartition("@")[0], "concurrency": int(p.rpartition("@")[2])} for p in passes},
        "loads": [{"load": p, "rep": i, "rate": None, "requests": 200, "unfinished": 0}
                  for p, toks in passes.items() for i in range(1, len(toks) + 1)]} | (meta or {})))
    for p, toks in passes.items():
        for i, tok in enumerate(toks, 1):
            tag = f"{p}-r{i}"
            (d / p / f"rep-{i}").mkdir(parents=True)
            (d / p / f"rep-{i}" / "result.json").write_text(json.dumps(result(tok)))
            (d / p / f"rep-{i}" / "meta.json").write_text(json.dumps(
                {"tag": tag, "rate": None, "concurrency": int(p.rpartition("@")[2]), "unfinished": 0,
                 "t0_unix": t0 + 200.0 * (i - 1), "wall_s": 105.0} | ({"schedule": schedule} if schedule else {})))
            if (p, i) == (ids, 1):
                step_trace(out, d, tag, {"enable_prefix_caching": True, "max_model_len": 4096})
                with gzip.open(kept(d) / "server" / "ids.9.jsonl.gz", "wt") as f:
                    f.write("".join(json.dumps({"id": rid(tag, k), "prompt_ids": [k, k + 1], "output_ids": [7, k]}) + "\n"
                                    for k in range(2)))


def test_by_vllms_client_the_cost_is_the_benchmarks_paired_cost_and_nothing_is_replayed(tmp_path: Path):
    out = tmp_path / "out"
    stock = [300.0, 301.0, 299.0, 300.5, 299.5, 300.0]
    bench_arm(out, "compiled", {"chat@8": [200.0] * 6, "chat@16": stock, "chat@32": [290.0] * 6})
    bench_arm(out, "compiled-again", {"chat@16": [x + 0.3 for x in stock]})
    bench_arm(out, "record", {"chat@16": [x / 1.004 for x in stock]})
    rc, txt, r = P.main(["report", str(out), "--load", "chat", *ARMS]), (out / "prod_repro.txt").read_text(), json.loads(
        (out / "prod_repro.json").read_text())
    want = S.serving_cost(S.arm_metrics(out / "compiled"), S.arm_metrics(out / "record"), "chat")
    assert rc == 0 and r["cost"]["value"] == pytest.approx(0.004) == pytest.approx(want["value"])
    assert r["cost"]["passes"] == {"value": want["value"], "ci95": want["ci95"]}
    assert r["cost"]["how"] == {"client": "vllm-bench", "rung": 16, "reps": 6, "saturated": True, "sessions": False,
                                "by": r["cost"]["how"]["by"]}
    # six passes that all sit under the target show nothing: they are one lifetime an arm, and the verdict reads the
    # interval over lifetime pairs, which a job does not have
    assert r["cost"]["verdict"] == "not shown" and r["cost"]["lifetimes"] == {"pairs": 1, "served": 1, "ci95": None}
    assert ("cost: record over compiled +0.40% of stock's serving time; under 1%: not shown, each arm has one server "
            "lifetime, and the verdict reads the interval over lifetime pairs\n"
            "  passes taken as independent, 95% interval [+0.40%, +0.40%]: over 6 paired reps, at concurrency 16, where "
            "stock's rungs show it saturated: ") in txt
    # the floor is beside and not added; stock's second lifetime is slower than its first in every pass here, so its
    # interval leaves out 0 and the report says stock differs from stock
    assert r["cost"]["noise_floor"]["leaves_out_zero"] is True
    assert "\n  noise floor, beside and not added: compiled-again over compiled -0.10%, 95% interval [" in txt
    assert (", passes taken as independent\n"
            "  STOCK DIFFERS FROM STOCK: the noise floor's interval leaves out 0, so two servers of compiled differ by "
            "more than their passes do\n") in txt
    assert "tokens: not measured: no replay ran: none was asked for (--replay PASS names the pass of vLLM's client" in txt


def test_a_job_switched_inside_its_lifetimes_has_the_cost_read_inside_them(tmp_path: Path):
    """Each lifetime served under --switch-after 2: the cost line is the switched estimate (switched.py), ours's
    passes with the epoch on over its passes after the switch, less stock's own change across its switch. The epoch
    planted here costs 0.6% at equal steps and takes 2% more steps: the verdict is on the whole effect."""
    out = tmp_path / "out"
    steps = {"compiled": [1000.0, 1040.0, 980.0, 1010.0], "record": [990.0 * 1.02, 1030.0 * 1.02, 1020.0, 970.0]}
    for arm, k in (("compiled", 1), ("record", 1), ("record", 2), ("compiled", 2)):
        d = f"{arm}.{k}"
        kept = {"epoch": "closed", "record": {"boundaries": 2, "steps": 900, "costs_s": [0.2, 0.4], "recorder_s": 0.3,
                                              "serving_s": 200.0}} if arm == "record" else {"epoch": None}
        bench_arm(out, d, {"chat@16": [300.0] * 4},
                  meta={"arm": arm, "lifetime": k, "reps": 4, "left_out": 0, "switched": {"after": 2, **kept}})
        for i, n in enumerate(steps[arm], 1):
            rep = out / d / "chat@16" / f"rep-{i}"
            seconds = 100.0 * (n / 1000.0) ** 0.8 * (1.006 if arm == "record" and i <= 2 else 1.0) * (1.0 + 0.01 * k)
            (rep / "result.json").write_text(json.dumps(result(300.0) | {"duration": seconds}))
            m = json.loads((rep / "meta.json").read_text())
            (rep / "meta.json").write_text(json.dumps(m | {"switched": i > 2, "schedule": dict.fromkeys(S.SCHEDULE, 0.0) | {"steps": n}}))
    rc = P.main(["report", str(out), "--load", "chat", "--stock", "compiled", "--ours", "record"])
    r, txt = json.loads((out / "prod_repro.json").read_text()), (out / "prod_repro.txt").read_text()
    c = r["cost"]
    e = c["switched"]
    assert rc == 0 and c["measured"] and c["metric"] is None and e["design"] == "on then off, stock split alike"
    assert e["at_equal_steps"]["value"] == pytest.approx(0.006, abs=1e-9)
    assert c["value"] == e["value"] and e["ci95"][0] <= 1.006 * 1.02**0.8 - 1 <= e["ci95"][1]
    assert c["verdict"] == "not shown" and not e["resolved"]
    assert e["passes"] == {"ours_on": 4, "ours_off": 4, "stock": 8}
    assert f"cost: record over compiled {100 * c['value']:+.2f}% of serving time, its whole effect" in txt
    assert "at equal engine steps, in no verdict (the whole effect only where the epoch moves no step): +0.60% " \
           "[+0.60%, +0.60%]" in txt
    assert [x["switched"] for x in r["ran"]["passes"]["passes"] if x["dir"] == "record.1"] == [False, False, True, True]
    # the epoch's own record of its passes on, both lifetimes' boundaries and recorders over their serving seconds
    assert e["record"]["lifetimes"] == 2 and e["record"]["share"] == pytest.approx((1.2 + 0.6) / 400.0)
    assert "the epoch's own record of its passes on: +0.45% [" in txt


def test_a_job_of_ours_alone_switched_inside_its_lifetimes_has_its_cost_on_then_off(tmp_path: Path):
    """No stock arm served: the cost is ours's passes with the epoch on over off, a lifetime's drift assumed nil."""
    out = tmp_path / "out"
    for k in (1, 2):
        bench_arm(out, f"record.{k}", {"chat@16": [300.0] * 4},
                  meta={"arm": "record", "lifetime": k, "reps": 4, "left_out": 0, "switched": {"after": 2, "epoch": "closed"}})
        for i, n in enumerate((1000.0, 1010.0, 990.0, 1005.0), 1):
            rep = out / f"record.{k}" / "chat@16" / f"rep-{i}"
            seconds = 100.0 * (1.02 if i <= 2 else 1.0) * (1.0 + 0.01 * k) * (1.0 + 0.001 * (i % 2))
            (rep / "result.json").write_text(json.dumps(result(300.0) | {"duration": seconds}))
            m = json.loads((rep / "meta.json").read_text())
            (rep / "meta.json").write_text(json.dumps(m | {"switched": i > 2, "schedule": dict.fromkeys(S.SCHEDULE, 0.0) | {"steps": n}}))
    assert P.main(["report", str(out), "--load", "chat", "--stock", "", "--again", "", "--ours", "record"]) == 0
    c = json.loads((out / "prod_repro.json").read_text())["cost"]
    assert c["measured"] and c["switched"]["design"] == "on then off" and c["value"] == pytest.approx(0.02, abs=1e-3)
    txt = (out / "prod_repro.txt").read_text()
    assert "cost: record over itself after its switch +2.00% of serving time, its whole effect" in txt
    assert "none, no stock arm was served, so a lifetime's drift is assumed nil" in txt


def test_a_switched_job_sent_at_fixed_offsets_has_its_boundaries_cost_read_on_the_requests_they_stopped(tmp_path: Path):
    """Each pass sends six requests at the same offsets and kept their starts and latencies; with the epoch on a
    boundary falls in each pass, in flight of another request each time, and that request takes 0.9 s longer."""
    out = tmp_path / "out"
    record = {"boundaries": 2, "steps": 900, "costs_s": [0.5, 0.5], "at": [1012.0, 1232.0], "resumed": [1, 1],
              "recorder_s": 0.1, "serving_s": 96.0}
    bench_arm(out, "record.1", {"chat@16": [300.0] * 4},
              meta={"arm": "record", "lifetime": 1, "reps": 4, "left_out": 0,
                    "switched": {"after": 2, "epoch": "closed", "record": record}})
    for i in range(1, 5):
        rep = out / "record.1" / "chat@16" / f"rep-{i}"
        latencies = [8.0 + 0.9 * ((i, j) in ((1, 1), (2, 3))) for j in range(6)]
        (rep / "result.json").write_text(json.dumps(result(300.0) | {"requests_s": sum(latencies)}))
        (rep / "sent").mkdir()
        (rep / "sent" / "result.json").write_text(json.dumps(
            result(300.0) | {"start_times": [50.0 + 200.0 * (i - 1) + 10.0 * j for j in range(6)], "latencies": latencies}))
        m = json.loads((rep / "meta.json").read_text())
        (rep / "meta.json").write_text(json.dumps(m | {"switched": i > 2, "t0_clock": 50.0 + 200.0 * (i - 1),
                                                       "schedule": dict.fromkeys(S.SCHEDULE, 0.0) | {"steps": 1000.0}}))
    assert P.main(["report", str(out), "--load", "chat", "--stock", "", "--again", "", "--ours", "record"]) == 0
    c = json.loads((out / "prod_repro.json").read_text())["cost"]
    e = c["switched"]["stopped"]
    assert c["value"] == pytest.approx(1.8 / 96.0) and e["passes"] == {"on": 2, "elsewhere": 2}
    assert e["unread"] == {"passes": 0, "requests": 0}
    assert e["boundaries"] == {"boundaries": 2, "cost_s": pytest.approx(1.8), "value": pytest.approx(1.8 / 96.0),
                               "ci95": [pytest.approx(1.8 / 96.0)] * 2, "stopped": 2, "stop_s": 1.0}
    # the passes with the epoch off, read at the same offsets, hold nothing, and no request went slower between
    assert e["placebo"]["boundaries"] == 2 and e["placebo"]["cost_s"] == pytest.approx(0.0, abs=1e-9)
    assert e["between"]["value"] == pytest.approx(0.0, abs=1e-9)
    txt = (out / "prod_repro.txt").read_text()
    assert ("\n  at its boundaries, read on the requests they stopped: +1.88% [+1.88%, +1.88%] of the requests' seconds "
            "with the epoch on; 2 boundaries, one stopping 1.0 requests and costing them 0.90 s, 0.50 s of it the stop "
            "its record holds; the same where no boundary fell, 2 times: ") in txt
    assert "\n  between its boundaries, a pass's seconds less what they added, with the epoch on over off: " in txt


def sessions_arm(name: str, rates: list[float]) -> dict:
    """An arm's metrics with the agentic load served by four users, a rep each rate in thousands of output tokens a
    second, every request served and 94% of each rep's prompt tokens from the prefix cache."""
    plan = {"requests": 96, "prompt_tokens": 8000000, "repeated_tokens": 7600000, "span_s": 0.0, "sha256": "a" * 64, "users": 4}
    reps = [{"rep": i + 1, "rate": None, "concurrency": 4, "sent": 96, "ok": 96, "met": 96, "goodput_req_per_s": 0.5,
             "req_per_s": 0.5, "output_tok_per_s": 1000 * r, "prompt_tok_per_s": 50000.0, "output_tokens": 60000,
             "prompt_tokens": 8000000, "prompt_cached_share": 0.94, "total_tok_per_s": 52000.0, "tpot_p90_s": 0.025}
            for i, r in enumerate(rates)]
    return {"arm": name, "parent": S.ARMS[name].parent, "what": name, "run_id": "r-1", "commit": "c" * 40,
            "vllm": "0.1+gd9105ea8", "model_id": "glm53", "slo": {"ttft_s": 2.0, "tpot_s": 0.08},
            "loads": {S.pass_name(S.AGENTIC, 4): reps}, "planned": {S.AGENTIC: plan}}


def lifetimes_of(name: str, rates: list[list[float]]) -> list[dict]:
    """An arm's metrics a server lifetime (`sessions_arm`), as the benchmark reads each lifetime's directory."""
    return [sessions_arm(name, x) | {"lifetime": k, "reps": len(x), "left_out": 0} for k, x in enumerate(rates, 1)]


def lifetimes_cost(tmp_path: Path, stock: list[list[float]], ours: list[list[float]]) -> tuple[dict, dict]:
    """The cost line and the benchmark's own cost of two arms served in lifetimes, joined as the report joins them."""
    arms = S.lifetimes(lifetimes_of("prod", stock) + lifetimes_of("prod-record", ours))
    return (P.cost(tmp_path, {a["arm"]: a for a in arms}, "prod", "prod-record", None, S.AGENTIC, 1.0),
            S.session_cost(arms, "prod-record", "prod"))


def test_a_sessions_loads_cost_is_the_benchmarks_own_and_its_verdict_reads_the_interval_over_lifetimes(tmp_path: Path):
    ours = [1.99, 1.988, 1.992, 1.99, 1.989, 1.991]
    by = {"prod": sessions_arm("prod", [2.0] * 6), "prod-record": sessions_arm("prod-record", ours)}
    c = P.cost(tmp_path, by, "prod", "prod-record", None, S.AGENTIC, 1.0)
    own = S.session_cost(list(by.values()), "prod-record", "prod")
    assert c["measured"] and round(100 * c["value"], 2) == own["value"] == 0.5 and c["how"]["sessions"] and c["how"]["rung"] == 4
    # one lifetime an arm: the benchmark can't tell and the line shows nothing, though the interval over its six passes
    # taken as independent sits under the target
    assert (own["verdict"], own["lifetimes"]) == ("cannot tell", 1) and c["passes"]["ci95"][1] < 0.01
    assert (c["same_work"], c["verdict"], P._verdict(c)) == (True, "not shown", "not shown, " + P.ONE_LIFETIME)
    assert c["lifetimes"]["pairs"] == c["lifetimes"]["served"] == 1 and c["lifetimes"]["ci95"] is None and c["noise_floor"] is None
    # two lifetimes an arm, each leaving out its first pass, and ours's second stopped before the pass it counts (the
    # benchmark's STOP_AT): one pair of lifetimes has a pass both counted, so no interval, and the line says which it is
    cut = S.lifetimes([sessions_arm(name, x) | {"lifetime": k, "reps": 2, "left_out": 1} for name, rates in (
        ("prod", [[2.0, 2.0], [2.0, 2.0]]), ("prod-record", [[1.99, 1.99], [1.99]])) for k, x in enumerate(rates, 1)])
    c = P.cost(tmp_path, {a["arm"]: a for a in cut}, "prod", "prod-record", None, S.AGENTIC, 1.0)
    assert (c["lifetimes"]["served"], c["lifetimes"]["pairs"], c["lifetimes"]["ci95"]) == (2, 1, None)
    assert [(x["lifetime"], x["reps"]) for x in c["lifetimes"]["each"]] == [(1, 1)] and round(100 * c["value"], 2) == 0.5
    assert (c["verdict"], P._verdict(c)) == ("not shown", "not shown, " + P.ONE_PAIR)
    assert P.ONE_PAIR.startswith("only one pair of the arms' lifetimes has a pass both arms counted")
    # the same where ours was not served its second lifetime at all (its turn came after the stop time): stock has two
    short = S.lifetimes([sessions_arm(name, x) | {"lifetime": k, "reps": 2, "left_out": 1} for name, rates in (
        ("prod", [[2.0, 2.0], [2.0, 2.0]]), ("prod-record", [[1.99, 1.99]])) for k, x in enumerate(rates, 1)])
    c = P.cost(tmp_path, {a["arm"]: a for a in short}, "prod", "prod-record", None, S.AGENTIC, 1.0)
    assert (c["lifetimes"]["served"], c["lifetimes"]["pairs"], P._verdict(c)) == (2, 1, "not shown, " + P.ONE_PAIR)
    # three lifetimes an arm whose costs agree: the interval over them is the benchmark's, and its upper end is under
    c, own = lifetimes_cost(tmp_path, [[2.0, 2.0], [2.01, 2.01], [1.99, 1.99]], [[1.99, 1.99], [1.998, 1.998], [1.981, 1.981]])
    assert own["verdict"] == "meets" and (c["verdict"], P._verdict(c)) == ("under", "yes")
    assert c["value"] == own["value"] / 100 and c["lifetimes"]["ci95"] == [x / 100 for x in own["ci95"]]
    assert c["lifetimes"]["pairs"] == 3 and c["lifetimes"]["ci95"][1] < 0.01
    assert [round(100 * x["value"], 2) for x in c["lifetimes"]["each"]] == [x["value"] for x in own["by_lifetime"]] == [0.5, 0.6, 0.45]
    # the line that says how the cost is taken ends with the benchmark's own words on each request's length; no arm
    # here kept its served ids, so the benchmark has no line on the requests that went on past an end-of-text token
    # and the report says they are not counted
    assert c["lifetimes"]["past_end"] == {"said": [], "sides": {"prod": None, "prod-record": None}}
    assert P._lifetimes(c) == [
        "  the cost is the mean of the lifetimes' costs, a lifetime's being ours's seconds for the passes both arms counted "
        "in it over stock's, less one, a pass's seconds from its users' first send to the last one's last answer "
        "(serve_tax.session_cost); each request decoded to its recorded length, past any end-of-text token",
        "  past an end-of-text token: not counted, no arm's passes hold a count of the requests that went on past one",
        "  by lifetime: +0.50% (2 passes), +0.60% (2 passes), +0.45% (2 passes)",
        f"  the cost's spread (standard deviations): {own['spread']['between']:.2f} points between lifetimes, 0.00 points "
        "between a lifetime's passes"]
    # with no twin of stock the floor is stock's own lifetimes, the second over the first: one pair, so no interval
    assert c["noise_floor"] == {"arm": "prod", "over": "lifetimes", "value": pytest.approx(-0.005), "ci95": None, "pairs": 1,
                                "own": True, "leaves_out_zero": False}
    assert P._noise(c["noise_floor"], "prod") == ("prod's own lifetimes, each second one over the one before it, -0.50% (no "
                                                  "interval: one pair), over 1 pair of server lifetimes")
    # lifetimes whose costs spread: the upper end is not under the target, and nothing is shown
    c, own = lifetimes_cost(tmp_path, [[2.0, 2.0]] * 3, [[1.99, 1.99], [1.97, 1.97], [1.999, 1.999]])
    assert own["verdict"] == "cannot tell" and c["lifetimes"]["ci95"][1] > 0.01
    assert (c["verdict"], P._verdict(c)) == ("not shown", "not shown, " + P.NOT_UNDER)
    # lifetimes that all cost more than the target: the lower end is over it, and the line says no
    c, own = lifetimes_cost(tmp_path, [[2.0, 2.0]] * 3, [[1.96, 1.96], [1.959, 1.959], [1.961, 1.961]])
    assert own["verdict"] == "misses" and c["verdict"] == "over"
    assert P._verdict(c) == "NO, the lower end of the interval over lifetime pairs is over it"
    # one pass an arm has no interval over passes either
    one = {n: sessions_arm(n, x) for n, x in (("prod", [2.0]), ("prod-record", ours[:1]))}
    c = P.cost(tmp_path, one, "prod", "prod-record", None, S.AGENTIC, 1.0)
    assert c["measured"] and c["passes"]["ci95"] is None and (c["same_work"], c["verdict"]) == (True, "not shown")
    # a rep whose prefix cache served another share of the prompts: the benchmark's own cost has no verdict, nor this
    by["prod-record"]["loads"]["agentic@4"][2]["prompt_cached_share"] = 0.9
    c = P.cost(tmp_path, by, "prod", "prod-record", None, S.AGENTIC, 1.0)
    assert c["measured"] and (c["same_work"], c["verdict"]) == (False, "not shown")
    assert P._verdict(c) == ("not shown, the arms did not do the same work (one left a request unserved, they served "
                             "another count of output tokens, or their prefix caches served different shares of the prompts "
                             "in some rep)")
    # so does a rep in which the arms served another count of output tokens, as sampled passes can
    by["prod-record"]["loads"]["agentic@4"][2] |= {"prompt_cached_share": 0.94, "output_tokens": 59000}
    c = P.cost(tmp_path, by, "prod", "prod-record", None, S.AGENTIC, 1.0)
    assert c["measured"] and (c["same_work"], c["verdict"]) == (False, "not shown")
    by["prod-record"]["loads"]["agentic@4"][2]["output_tokens"] = 60000
    # beside the cost and in no verdict: the benchmark's other readings of the same passes, and each side's engine
    # steps and accepted drafts, where the passes hold them
    assert c["lifetimes"]["readings"] == {"busy_gpu_s": None, "users_s": None, "users_rates": None}
    assert not any("other readings" in x or "beside the cost" in x for x in P._lifetimes(c))
    for name, busy, steps, share in (("prod", 240.0, 2000, 0.75), ("prod-record", 247.2, 2100, 0.7)):
        for rep in by[name]["loads"]["agentic@4"]:
            rep |= {"busy_gpu_s": busy, "users_s": 4 * busy, "users_output_tok_per_s": 60000 / busy, "steps": steps,
                    "draft_accepted_share": share, "accepted_per_draft": 4 * share}
    c = P.cost(tmp_path, by, "prod", "prod-record", None, S.AGENTIC, 1.0)
    own = S.session_cost(list(by.values()), "prod-record", "prod")
    assert c["lifetimes"]["readings"] == {k: v / 100 for k, v in own["readings"].items()} and own["readings"]["busy_gpu_s"] == 3.0
    assert c["lifetimes"]["sides"] == {
        "prod": {"steps": 2000, "draft_accepted_share": 75.0, "tokens_per_draft": 4.0},
        "prod-record": {"steps": 2100, "draft_accepted_share": 70.0, "tokens_per_draft": pytest.approx(3.8)}}
    assert P._lifetimes(c)[-2:] == [
        "  other readings of the same passes, in no verdict: +3.00% by the GPUs' busy seconds, +3.00% by the users' seconds "
        "summed, +3.00% by the users' own rates summed",
        "  beside the cost, which is adjusted for neither: prod 2,000 engine steps a pass, 75.0% of its draft tokens "
        "accepted, 4.00 tokens a draft; prod-record 2,100 engine steps a pass, 70.0% of its draft tokens accepted, 3.80 "
        "tokens a draft"]
    assert P._verdict(c | {"settings_differ": ["the context limit"]}) == "not shown, the arms are not at the same settings"
    # where ours's server kept the served ids, the benchmark's own line counts its requests that served an end-of-text
    # token and went on, word for word under the line that says how the cost is taken; stock's server keeps none
    assert P._lifetimes(c)[0].endswith(f"(serve_tax.session_cost); {S.TO_LENGTH}")
    for rep in by["prod-record"]["loads"]["agentic@4"]:
        rep |= {"ids_kept": 96, "past_end": 12, "after_end_tokens": 6000}
    c = P.cost(tmp_path, by, "prod", "prod-record", None, S.AGENTIC, 1.0)
    own = S.session_cost(list(by.values()), "prod-record", "prod")
    assert c["lifetimes"]["past_end"] == {"said": S.past_end_text(own), "sides": {
        "prod": None, "prod-record": {"requests": 72, "of": 576, "tokens_after_share": 10.0}}}
    assert P._lifetimes(c)[1] == (
        "  past an end-of-text token, in the passes counted: 72 of prod-record's 576 requests served an end-of-text token "
        "before their end and went on, 10.00% of its output tokens after one; prod's server keeps no ids, so the count is "
        "prod-record's alone")
    # a twin of stock is the floor, a lifetime pair its unit too
    by = {n: sessions_arm(n, x) for n, x in (("prod", [2.0] * 6), ("prod-again", [1.998] * 6), ("prod-record", ours))}
    c = P.cost(tmp_path, by, "prod", "prod-record", "prod-again", S.AGENTIC, 1.0)
    assert c["noise_floor"] == {"arm": "prod-again", "over": "lifetimes", "value": pytest.approx(0.001), "ci95": None,
                                "pairs": 1, "own": False, "leaves_out_zero": False}
    assert P._noise(c["noise_floor"], "prod") == ("prod-again over prod +0.10% (no interval: one pair), over 1 pair of "
                                                  "server lifetimes")
    # arms the benchmark's own cost refuses are not measured, with its reason
    by["prod-record"] = sessions_arm("prod-record", ours) | {"vllm": "0.2"}
    c = P.cost(tmp_path, by, "prod", "prod-record", None, S.AGENTIC, 1.0)
    assert not c["measured"] and "refuses these arms: cost: the arms were served by different builds of vLLM" in c["why"]


def test_the_cost_is_split_by_layer_each_arm_over_the_arm_it_adds_one_change_to():
    rates = {"prod": [[2.0, 2.0], [2.01, 2.01], [1.99, 1.99]], "prod-trace": [[1.99, 1.99], [2.0, 2.0], [1.98, 1.98]],
             "prod-record-bisect": [[1.8, 1.8], [1.81, 1.81], [1.79, 1.79]],
             "prod-record": [[1.9, 1.9], [1.91, 1.91], [1.89, 1.89]]}
    by = {a["arm"]: a for a in S.lifetimes([x for name, r in rates.items() for x in lifetimes_of(name, r)])}
    ly = P.layers(by, S.AGENTIC, 1.0)
    own = {(x, y): S.session_cost([by[y], by[x]], x, y, 1.0, S.AGENTIC) for x, y, _, _ in P.LAYERS if x in by and y in by}
    assert [(x["arm"], x["over"]) for x in ly["each"]] == [
        ("prod-trace", "prod"), ("prod-record", "prod-trace"), ("prod-record-bisect", "prod-trace"),
        ("prod-record", "prod-record-bisect")]
    for x in ly["each"]:
        o = own[(x["arm"], x["over"])]
        assert (x["value"], x["ci95"], x["pairs"]) == (o["value"] / 100, [e / 100 for e in o["ci95"]], 3)
    text = P._layers(ly)
    assert text[0].startswith("the cost by layer, each arm over the arm it adds one change to")
    assert text[1].startswith("  the seeds sent, the step trace and ids: prod-trace over prod +0.50%, 95% interval [")
    assert text[4].startswith("  the top-k's refinement against bisecting: prod-record over prod-record-bisect -5.26%")
    assert text[4].endswith(" over 3 lifetime pairs")
    # seeded stock served splits the first layer in two, and leaves the sum out
    by |= {a["arm"]: a for a in S.lifetimes([x for name, r in rates.items() for x in lifetimes_of(name, r)]
                                            + lifetimes_of("prod-seeded", rates["prod"]))}
    assert [(x["arm"], x["over"]) for x in P.layers(by, S.AGENTIC, 1.0)["each"]][:2] == [
        ("prod-seeded", "prod"), ("prod-trace", "prod-seeded")]
    # another load has none, nor does a job with no layer's two arms, and the report says nothing of them; nor of a
    # report kept before the split
    assert P.layers(by, "chat", 1.0)["why"] == ("load chat is not a sessions load, whose cost alone has an interval "
                                                "over lifetimes")
    assert P.layers({"prod": by["prod"]}, S.AGENTIC, 1.0)["why"] == "no layer's two arms were both served"
    assert P._layers(P.layers(by, "chat", 1.0)) == P._layers(None) == []
    assert P._layers(P.read("the cost by layer", lambda: 1 / 0))[0].startswith(
        "the cost by layer: the cost by layer can't be read from the job's files: ZeroDivisionError")


def test_a_job_served_in_lifetimes_is_read_from_each_lifetimes_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The arms of a job the benchmark served in lifetimes are ``<arm>.K``: every lifetime is in what ran, an arm's
    reps are all its lifetimes', and the tokens are those of the lifetime the replay's record names."""
    out = tmp_path / "out"
    for k, (stock, ours) in enumerate((([100.0, 101.0], [99.0, 100.0]), ([102.0, 103.0], [101.0, 102.0])), 1):
        corpus_arm(out, f"compiled.{k}", stock, arm="compiled", lifetime=k, reps=2)
        corpus_arm(out, f"record.{k}", ours, trace=True, arm="record", lifetime=k, reps=2)
    replayed(out, "record.1")
    rc, txt, r = run(out, "--again", "")
    assert rc == 0, txt
    assert ("what ran:\n"
            "  compiled.1: up in 12.5 s; the load served 2 times, 4 requests, every one finished\n"
            "  compiled.2: up in 12.5 s; the load served 2 times, 4 requests, every one finished\n"
            "  record.1: up in 12.5 s; the load served 2 times, 4 requests, every one finished\n"
            "  record.2: up in 12.5 s; the load served 2 times, 4 requests, every one finished\n"
            "  the replay: ended") in txt
    assert r["arms"]["served"] == ["compiled", "record"] and P.default_arms(out=out) == P.TODAY
    assert "tokens: reproduced: 2 requests replayed, 4 served tokens compared with 4 replayed" in txt
    assert r["tokens"]["window"]["lifetime"] == 1 and "\n  the window: of lifetime 1 of record; every request of the load's rep" in txt
    # the cost of a load that is not a sessions load is over the four passes an arm, and has no verdict
    ref, mine = (S.summary(x) for x in ([100.0, 101.0, 102.0, 103.0], [99.0, 100.0, 101.0, 102.0]))
    assert r["cost"]["value"] == pytest.approx(S.tax(ref, mine)["value"]) and r["cost"]["how"]["reps"] == [4, 4]
    assert r["cost"]["lifetimes"] == {"pairs": 2, "served": 2, "ci95": None}
    assert "; under 1%: not shown, the interval over lifetime pairs is the benchmark's for a sessions load" in txt
    # a replay of the second lifetime's pass is compared with that lifetime's window
    shutil.rmtree(out / "replay-compiled")
    replayed(out, "record.2")
    monkeypatch.setattr(P, "encodings", Loader)
    rc, txt, r = run(out, "--again", "")
    assert rc == 0 and r["tokens"]["reproduces"] and r["tokens"]["window"]["lifetime"] == 2
    # and the advice is of that lifetime's pass
    assert r["advice"]["window"]["lifetime"] == 2 and "\n  the pass: lifetime 2 of record's burst rep 1, the one the replay" in txt
    # a replay of a directory that is none of ours's lifetimes is of another window
    shutil.rmtree(out / "replay-compiled")
    replayed(out, "record.2", arm_dir=str(out / "record.3"))
    rc, txt, r = run(out, "--again", "")
    assert "tokens: not measured: the replay in " in txt and "is of another window (arm record.3, load burst, rep 1" in txt
    # a lifetime with no record is in what ran as not served, and `served` says the arm was not served whole
    assert P.main(["served", str(out), "record", "--load", LOAD]) == 0
    shutil.rmtree(out / "record.2")
    (out / "record.2").mkdir()
    rc, txt, r = run(out, "--again", "")
    assert "  record.2: NOT SERVED: the job holds no record of it (no record.2/meta.json): it did not start\n" in txt
    assert txt.endswith("; not served whole: record.2\n") and P.main(["served", str(out), "record", "--load", LOAD]) == 1


def test_a_pass_vllms_client_sent_is_replayed_where_ours_kept_its_ids(tmp_path: Path):
    out = tmp_path / "out"
    stock = [300.0, 301.0]
    bench_arm(out, "prod", {"chat@16": stock})
    bench_arm(out, "prod-record", {"chat@16": [x / 1.004 for x in stock]}, ids="chat@16")
    argv = ["report", str(out), "--load", "chat", "--stock", "prod", "--again", "", "--ours", "prod-record",
            "--replayed", "chat@16", "--expect-replay"]
    replayed(out, "prod-record", load="chat@16")
    rc, txt = P.main(argv), (out / "prod_repro.txt").read_text()
    r = json.loads((out / "prod_repro.json").read_text())
    # the cost is of the load, the replay of one pass of it, named as the benchmark names it
    assert rc == 0 and r["tokens"]["window"] | {"arm": "prod-record", "load": "chat@16", "rep": 1} == r["tokens"]["window"]
    assert "tokens: reproduced: 2 requests replayed, 4 served tokens compared with 4 replayed, 0 differ in 0 requests\n" in txt
    assert "cost: prod-record over prod +0.40% of stock's serving time" in txt and r["cost"]["how"]["client"] == "vllm-bench"
    assert "  prod-record: up in 300 s; the load served 2 times, 400 requests, every one finished\n" in txt
    assert txt.endswith("prod_repro: 2 of 3 lines measured\n")
    # a replay of the load's name alone is of another window
    assert P.main([a for a in argv if a not in ("--replayed", "chat@16")]) == 1
    assert "tokens: not measured: the replay in" in (out / "prod_repro.txt").read_text()
    # a token that differs fails it, with the first token's ids
    shutil.rmtree(out / "replay-compiled")
    replayed(out, "prod-record", load="chat@16", tokens={rid("chat@16-r1", 0): [7, 4]})
    assert P.main(argv) == 1
    assert (f"the first token that differs: request {rid('chat@16-r1', 0)} position 1; serving "
            "emitted it in step 1 of the window") in (out / "prod_repro.txt").read_text()


# ------------------------------------------------------------------------------------------------- the replay's engine

def topk_log(d: Path, pid: int, calls: int, rows: tuple[int, ...], rows_at: int | None = None) -> None:
    """One process's counters as the canonical top-k's plugin keeps them (`dsa_topk.log_to`), its rows read at its
    last call or, for a process killed since, when it had made ``rows_at``."""
    d.mkdir(parents=True, exist_ok=True)
    (d / f"dsa_topk.{pid}.json").write_text(json.dumps({
        "pid": pid, "calls": {"top_k_per_row_decode": calls}, "launches": {"top_k_per_row_decode": calls // 2},
        "rows": {"cuda:0": dict(zip(("rows_long", "rows_tied", "rows_bisected"), rows))},
        "rows_at": calls if rows_at is None else rows_at}))


def test_the_top_k_counters_keep_the_rows_bisected_and_refined_where_the_processes_counted_them(tmp_path: Path):
    old, new = tmp_path / "old", tmp_path / "new"
    topk_log(old, 1, 100, (40, 2))
    assert P.topk_counters([old]) == {"processes": 1, "calls": 100, "rows_long": 40, "rows_tied": 2, "rows_at": 100}
    assert "bisected" not in P._topk(P.topk_counters([old]))
    topk_log(new, 2, 300, (90, 3, 7))
    (new / "dsa_topk.3.json").write_text(json.dumps({"pid": 3, "calls": {"cooperative_topk": 50}, "launches": {}, "rows": {
        "cuda:0": {"rows_long": 10, "rows_tied": 0, "rows_bisected": 1, "rows_refined": 5}}, "rows_at": 50}))
    c = P.topk_counters([old, new])
    assert c == {"processes": 3, "calls": 450, "rows_long": 140, "rows_tied": 5, "rows_bisected": 8, "rows_refined": 5,
                 "rows_at": 450}
    assert P._topk(c) == ("3 processes kept counters: at least 450 calls of the indexer's top-k, 140 rows of more than "
                          "its keys rewritten, 5 of them with a tie across the k-th key, 8 bisected, 5 refined from the "
                          "candidate's window after a wrong fast selection")
    (new / "dsa_topk.4.json").write_text(json.dumps({"pid": 4, "calls": {"persistent_topk": 10}, "launches": {}, "rows": {
        "cuda:0": {"rows_long": 10, "rows_tied": 1, "rows_bisected": 0, "rows_refined": 0, "rows_flagged": 2}},
        "rows_at": 10}))
    c = P.topk_counters([old, new])
    assert c["rows_flagged"] == 2 and P._topk(c).endswith(", 2 left by sort_row to the exact pass")


#: what a replay of an arm that served on the canonical top-k says its engine ran under (`replay.served_under`)
TOPK_UNDER = {"plugins": ["verity_dsa_topk = dsa_topk:register"], "by": "the replay", "env": {"VERITY_DSA_TOPK": "canonical"}}


def test_the_report_says_what_the_replays_engine_ran_under_and_what_the_top_k_counted(tmp_path: Path):
    out, private = tmp_path / "out", tmp_path / "private"
    stock = [300.0, 301.0]
    bench_arm(out, "prod", {"chat@16": stock})
    bench_arm(out, "prod-record", {"chat@16": stock}, ids="chat@16")
    argv = ["report", str(out), "--load", "chat", "--stock", "prod", "--again", "", "--ours", "prod-record", "--replayed", "chat@16"]

    def said(*more: str) -> tuple[str, dict]:
        assert P.main([*argv, *more]) == 0
        return (out / "prod_repro.txt").read_text(), json.loads((out / "prod_repro.json").read_text())["ran"]["replay_engine"]

    # a replay that does not say (an earlier build of the benchmark's) is given no line
    d = replayed(out, "prod-record", load="chat@16")
    rec = json.loads((d / "replay.json").read_text())
    (d / "replay.json").write_text(json.dumps({k: v for k, v in rec.items() if k != "served_under"}))
    txt, engine = said()
    assert engine == {"engine": None} and "the replay's engine" not in txt
    # the arm's is what `serve_tax` gives it: the plugin and the switch the replay's own record names
    assert S.ARMS["prod-record"].env["VERITY_DSA_TOPK"] == "canonical" and "{private}" in S.ARMS["prod-record"].env["VERITY_DSA_TOPK_LOG"]
    (d / "replay.json").write_text(json.dumps(rec | {"served_under": TOPK_UNDER}))
    txt, engine = said()
    assert engine == {"engine": {"arm": "prod-record", "under": TOPK_UNDER, "topk": {"kept": False, "replay": None, "served": None}}}
    assert ("  the replay's engine: under what prod-record served with beside its record (set by the replay): the vLLM "
            "plugin verity_dsa_topk; VERITY_DSA_TOPK=canonical\n"
            "  the canonical top-k's counters were not kept (the job named no PRIVATE directory): nothing here shows how "
            "many rows it rewrote\n") in txt
    # with the job's private directory: serving's processes kept theirs under the arm's name, the replay's under its
    # directory's; a replay none of whose processes kept any shows nothing of the top-k having run there
    # a serving worker is killed: its calls are all there, its rows those its device had counted when last read
    served = {"processes": 1, "calls": 9000, "rows_long": 60, "rows_tied": 3, "rows_bisected": 1, "rows_at": 8192}
    topk_log(private / "prod-record/topk-log", 21, 9000, (60, 3, 1), rows_at=8192)
    txt, engine = said("--private", str(private))
    assert engine["engine"]["topk"] == {"kept": True, "replay": None, "served": served}
    assert ("  the canonical top-k in the replay: NO process kept counters: nothing shows it ran there\n"
            "  the canonical top-k while serving: 1 process kept counters: at least 9,000 calls of the indexer's top-k, "
            "60 rows of more than its keys rewritten, 3 of them with a tie across the k-th key, 1 bisected after a wrong fast "
            "selection, the rows as read after "
            "8,192 of the calls\n") in txt
    topk_log(private / "replay-compiled/topk-log", 11, 5000, (40, 2, 1))
    topk_log(private / "replay-compiled/topk-log", 12, 3000, (10, 0, 0))
    txt, engine = said("--private", str(private))
    assert engine["engine"]["topk"]["replay"] == {"processes": 2, "calls": 8000, "rows_long": 50, "rows_tied": 2, "rows_bisected": 1,
                                                   "rows_at": 8000}
    assert ("  the canonical top-k in the replay: 2 processes kept counters: at least 8,000 calls of the indexer's top-k, "
            "50 rows of more than its keys rewritten, 2 of them with a tie across the k-th key, 1 bisected after a wrong fast "
            "selection\n") in txt
    # the report keeps the counts in OUT, where a later reading of the job finds them once the node's directory is gone
    kept = json.loads((out / P.TOPK_KEPT).read_text())
    assert kept == {"replay": {"processes": 2, "calls": 8000, "rows_long": 50, "rows_tied": 2, "rows_bisected": 1,
                                                   "rows_at": 8000},
                    "served": served}
    shutil.rmtree(private)
    assert said()[1]["engine"]["topk"] == {"kept": True, **kept}
    # counters an earlier report kept before it kept the ties and the calls the rows were read after are printed without either
    (out / P.TOPK_KEPT).write_text(json.dumps({"replay": None, "served": {"processes": 1, "calls": 9000, "rows_long": 60}}))
    assert ("  the canonical top-k while serving: 1 process kept counters: at least 9,000 calls of the indexer's top-k, "
            "60 rows of more than its keys rewritten\n") in said()[0]
    # counters that can't be read end that part alone
    (out / P.TOPK_KEPT).write_text("not json")
    assert P.main(argv) == 0 and "  the replay's engine: the replay's engine can't be read from the job's files: JSONDecodeError" in (
        out / "prod_repro.txt").read_text()


def test_arms_served_beside_are_in_what_ran_and_every_pass_has_its_engines_counters(tmp_path: Path):
    """A job that served arms beside stock and ours (the runner's --arms): each is in what ran; every pass has a line
    with its engine's counters, in the order served; under them, how each arm's requests were sampled and what the
    canonical top-k counted in each directory; and the three lines are of stock and ours alone."""
    out, private = tmp_path / "out", tmp_path / "private"
    sampled = {"sampled": {"temperature": 1.0, "top_p": 0.95}}
    topk = {"env": {"VERITY_DSA_TOPK": "canonical", "VERITY_DSA_TOPK_LOG": "{private}/topk-log"}}

    def counters(steps: int, drafts: int, accepted: int) -> dict:
        return {"steps": float(steps), "step_tokens": 30000.0, "generation_tokens": 28000.0, "prompt_tokens": 51200.0,
                "prompt_tokens_cached": 25600.0, "preemptions": 0.0, "drafts": float(drafts), "draft_tokens": 5.0 * drafts,
                "accepted_tokens": float(accepted)}

    # served in the order stock, stock sent the seeds, ours, ours with the top-k off: the report is told ours third
    bench_arm(out, "prod", {"chat@16": [300.0]}, meta=sampled | {"seeded": False}, schedule=counters(2089, 4992, 693), t0=1000.0)
    bench_arm(out, "prod-seeded", {"chat@16": [300.0]}, meta=sampled | {"seeded": True}, schedule=counters(2100, 5000, 650),
              t0=2000.0)
    bench_arm(out, "prod-record", {"chat@16": [300.0]}, meta=sampled | topk | {"seeded": True},
              schedule=counters(2204, 5569, 117), t0=3000.0)
    bench_arm(out, "prod-trace", {"chat@16": [300.0]}, meta=sampled | {"seeded": True}, schedule=counters(2110, 5010, 640),
              t0=4000.0)
    argv = ["report", str(out), "--load", "chat", "--stock", "prod", "--again", "", "--ours", "prod-record",
            "--beside", "prod-seeded", "prod-trace"]

    def said(*more: str) -> tuple[str, dict]:
        assert P.main([*argv, *more]) == 0
        return (out / "prod_repro.txt").read_text(), json.loads((out / "prod_repro.json").read_text())

    block = ("each pass, by the engine's counters read before and after it (in no verdict):\n"
             "  every arm's are the server's own on /metrics, one reader: the draft tokens accepted are "
             "vllm:spec_decode_num_accepted_tokens_total over vllm:spec_decode_num_draft_tokens_total, the tokens its drafts "
             "proposed\n"
             "  prod chat@16 rep 1: 2,089 engine steps, 4,992 drafts, 693 of their 24,960 tokens accepted (2.78%); 30,000 output tokens in 100.0 s\n"
             "  prod-seeded chat@16 rep 1: 2,100 engine steps, 5,000 drafts, 650 of their 25,000 tokens accepted (2.60%); 30,000 output tokens "
             "in 100.0 s\n"
             "  prod-record chat@16 rep 1: 2,204 engine steps, 5,569 drafts, 117 of their 27,845 tokens accepted (0.42%); 30,000 output tokens "
             "in 100.0 s\n"
             "  prod-trace chat@16 rep 1: 2,110 engine steps, 5,010 drafts, 640 of their 25,050 tokens accepted (2.55%); 30,000 output tokens "
             "in 100.0 s\n"
             "  the requests: sampled with no seed sent (prod); sampled, each under a seed its client sent (prod-record, "
             "prod-seeded and prod-trace)\n"
             "  the canonical top-k, by directory: ")
    off = "not on for prod, prod-seeded and prod-trace (no VERITY_DSA_TOPK in the environment their records name)\n"
    # a job that named no private directory kept no counters: the record's environment still says where it was on
    txt, r = said()
    assert block + "prod-record on, its counters not kept (the job named no PRIVATE directory); " + off in txt
    assert r["arms"]["beside"] == ["prod-seeded", "prod-trace"] and r["arms"]["served"] == sorted(r["ran"]["arms"])
    assert [x["dir"] for x in r["ran"]["passes"]["passes"]] == ["prod", "prod-seeded", "prod-record", "prod-trace"]
    assert ("what ran:\n"
            "  prod: up in 300 s; the load served 1 time, 200 requests, every one finished\n"
            "  prod-record: up in 300 s; the load served 1 time, 200 requests, every one finished\n"
            "  prod-seeded: up in 300 s; the load served 1 time, 200 requests, every one finished\n"
            "  prod-trace: up in 300 s; the load served 1 time, 200 requests, every one finished\n"
            "  the replay: none was asked for\n") in txt
    # the three lines are of stock and ours: an arm beside them is in none
    assert "cost: prod-record over prod +0.00%" in txt and txt.endswith("prod_repro: 1 of 3 lines measured\n")
    assert all("prod-seeded" not in x and "prod-trace" not in x for x in txt[txt.index("settings of prod-record"):].splitlines())
    # a directory on the top-k none of whose processes kept counters shows nothing of it having run there
    private.mkdir()
    assert block + "prod-record on, and NO process kept counters: nothing shows it ran there; " + off in said("--private", str(private))[0]
    # with the job's private directory, each directory's processes' counters, kept in OUT for a later reading
    topk_log(private / "prod-record/topk-log", 21, 9000, (60, 3, 1))
    counted = ("prod-record 1 process kept counters: at least 9,000 calls of the indexer's top-k, 60 rows of more than its "
               "keys rewritten, 3 of them with a tie across the k-th key, 1 bisected after a wrong fast selection; ")
    txt, r = said("--private", str(private))
    assert block + counted + off in txt
    assert json.loads((out / P.TOPK_KEPT).read_text()) == {
        "dirs": {"prod-record": {"processes": 1, "calls": 9000, "rows_long": 60, "rows_tied": 3, "rows_bisected": 1,
                                 "rows_at": 9000}}}
    # and each process's own file whole, its rows by device
    assert (out / P.TOPK_FILES / "prod-record" / "dsa_topk.21.json").read_bytes() == (
        private / "prod-record/topk-log/dsa_topk.21.json").read_bytes()
    assert r["ran"]["passes"]["topk"]["on"] == {"prod": False, "prod-record": True, "prod-seeded": False, "prod-trace": False}
    # a later reading has no private directory, and one whose private directory holds none for it has the kept ones
    shutil.rmtree(private)
    assert block + counted + off in said()[0]
    private.mkdir()
    assert block + counted + off in said("--private", str(private))[0]
    # a job that served none beside the three prints no such lines, and its JSON holds its passes all the same
    assert P.main(argv[:-3]) == 0
    r = json.loads((out / "prod_repro.json").read_text())
    assert "each pass" not in (out / "prod_repro.txt").read_text() and "beside" not in r["arms"]
    assert [x["dir"] for x in r["ran"]["passes"]["passes"]] == ["prod", "prod-record"]
    # a lifetime's warm-up is marked, a pass whose record holds no counters says so, and an engine that drafted none too
    out = tmp_path / "lifetimes"
    one = {"lifetime": 1, "left_out": 1, "reps": 2}
    bench_arm(out, "prod.1", {"chat@16": [300.0, 300.0]}, meta=one | {"arm": "prod"})
    bench_arm(out, "prod-record.1", {"chat@16": [300.0, 300.0]}, meta=one | {"arm": "prod-record"},
              schedule=counters(2040, 0, 0), t0=2000.0)
    bench_arm(out, "prod-trace.1", {"chat@16": [300.0, 300.0]}, meta=one | {"arm": "prod-trace"}, t0=3000.0)
    assert P.main(["report", str(out), "--load", "chat", "--stock", "prod", "--again", "", "--ours", "prod-record",
                   "--beside", "prod-trace"]) == 0
    assert ("  prod.1 chat@16 rep 1, left out: its record holds no counters of the engine's; 30,000 output tokens in 100.0 s\n"
            "  prod.1 chat@16 rep 2: its record holds no counters of the engine's; 30,000 output tokens in 100.0 s\n"
            "  prod-record.1 chat@16 rep 1, left out: 2,040 engine steps, no drafts; 30,000 output tokens in 100.0 s\n"
            "  prod-record.1 chat@16 rep 2: 2,040 engine steps, no drafts; 30,000 output tokens in 100.0 s\n"
            "  prod-trace.1 chat@16 rep 1, left out: its record holds no counters of the engine's; 30,000 output tokens in 100.0 s\n"
            "  prod-trace.1 chat@16 rep 2: its record holds no counters of the engine's; 30,000 output tokens in 100.0 s\n"
            "  the requests: greedy (prod, prod-record and prod-trace)\n"
            "  the canonical top-k, by directory: not on for prod.1, prod-record.1 and prod-trace.1 (no VERITY_DSA_TOPK in the "
            "environment their records name)\n") in (out / "prod_repro.txt").read_text()
    # a pass none of whose requests was served has no output tokens and no seconds in its metrics (the corpus
    # client's): its line says so, and the report is written
    out = job(tmp_path / "unserved")
    corpus_arm(out, "tokens", [100.0], unserved=2)
    rc, txt, r = run(out, "--beside", "tokens")
    assert rc == 0 and [(x["output_tokens"], x["seconds"]) for x in r["ran"]["passes"]["passes"] if x["dir"] == "tokens"] == [(None, None)]
    assert "  tokens burst rep 1: 2 engine steps, no drafts; its record holds no output tokens and no seconds\n" in txt
    assert "  compiled burst rep 1: 2 engine steps, no drafts; 4 output tokens in 0.0 s\n" in txt
    # and a record that holds one of the two says which it lacks
    lacking = [{**r["ran"]["passes"]["passes"][0], **lacks} for lacks in ({"seconds": None}, {"output_tokens": None})]
    assert [x.partition("; ")[2] for x in P._passes(r["ran"]["passes"] | {"passes": lacking})[2:4]] == [
        "4 output tokens, its record holds no seconds", "its record holds no output tokens, 0.0 s"]


def test_the_first_line_says_the_limit_and_what_is_known_of_leaving_it_to_vllm(tmp_path: Path):
    held = json.loads(P.LIMITS.read_text())
    assert held["glm53"]["auto"]["starts"] is False
    assert P.limits("glm53") == held["glm53"] and P.limits("moonlight") == P.limits(None) == {}
    # the limit a job that names none serves at is the benchmark's own for the arm: the file holds no second copy
    assert "max_model_len" not in held["glm53"] and S.published_context("prod", "glm53", None) == 262144
    # a job on a model the file holds: its first line says the limit its arms were given and that auto does not start
    out = tmp_path / "out"
    bench_arm(out, "prod", {"chat@16": [300.0]}, argv=("--max-model-len", "262144"))
    bench_arm(out, "prod-record", {"chat@16": [299.0]}, argv=("--max-model-len", "262144"))
    argv = ["report", str(out), "--load", "chat", "--stock", "prod", "--again", "", "--ours", "prod-record"]
    assert P.main(argv) == 0
    auto = held["glm53"]["auto"]
    assert (out / "prod_repro.txt").read_text().startswith(
        "prod_repro: context limit 262,144 tokens, given outright to prod-record and prod; with the limit left to it "
        f"(--max-model-len auto), at {auto['at']}, vLLM does not start this model on these cards at the pin: "
        f"{auto['why']} (run {auto['run']})\n"
        "prod_repro: load chat; stock prod, stock again not served, ours prod-record; run r-1, commit ")
    # arms given different limits, or one left to vLLM, are said as they were started
    shutil.rmtree(out / "prod")
    bench_arm(out, "prod", {"chat@16": [300.0]}, argv=("--max-model-len", "auto"))
    assert P.main(argv) == 0
    assert (out / "prod_repro.txt").read_text().startswith(
        "prod_repro: context limit: prod-record --max-model-len 262144, prod --max-model-len auto; with the limit left")
    shutil.rmtree(out / "prod-record")
    assert P.main(argv) == 0
    assert (out / "prod_repro.txt").read_text().startswith("prod_repro: context limit left to vLLM by prod (--max-model-len auto)\n")
    shutil.rmtree(out / "prod")
    assert P.main(argv) == 0
    assert (out / "prod_repro.txt").read_text().startswith("prod_repro: context limit: not read (no record of ours or of stock)\n")


def test_the_tokens_line_counts_the_requests_past_the_indexers_top_k(tmp_path: Path):
    out = job(tmp_path)
    replayed(out)
    assert run(out)[2]["tokens"]["past_topk"] is None             # a model with no such top-k
    cfg = json.loads((out / "ck/config.json").read_text())
    # each request is two prompt ids and two served ids
    (out / "ck/config.json").write_text(json.dumps(cfg | {"index_topk": 4}))
    assert run(out)[2]["tokens"]["past_topk"] == {"keys": 4, "requests": 0, "differing": 0}
    (out / "ck/config.json").write_text(json.dumps(cfg | {"index_topk": 3}))
    _, txt, r = run(out)
    assert r["tokens"]["past_topk"] == {"keys": 3, "requests": 2, "differing": 0}
    assert ("  2 of the window's requests passed 3 ids of prompt and output, past which attention reads the keys the DSA "
            "indexer's top-k selects\n") in txt
    shutil.rmtree(out / "replay-compiled")
    replayed(out, tokens={rid(f"{LOAD}1", 0): [8, 0]})
    rc, txt, r = run(out)
    assert rc == 1 and r["tokens"]["past_topk"]["differing"] == 1
    assert "top-k selects; 1 of the 1 differing requests are among them\n" in txt


# --------------------------------------------------------------------------------------------------------- the advice

class Loader:
    """A stand-in for the scheduler replay's loader: it keeps what the report hands it and gives the figures of a
    served pass of 32 requests; told to, it refuses the pass, or reads it as served under the certified tick."""

    def __init__(self, refuse: str | None = None, tick: bool = False) -> None:
        self.refuse, self.tick = refuse, tick

    def span(self, records: list[dict], mine: object) -> list[dict]:
        self.span_ids = sorted(r["request"] for r in records if r["kind"] == "arrive" and mine(r["request"]))
        return list(records)

    def load_step_trace(self, recs: list[dict], *, tokens: dict[str, list[int]]) -> str:
        self.tokens = tokens
        return "trace"

    def draft_table(self, trace: str) -> dict:
        if self.refuse:
            raise ValueError(self.refuse)
        return {"requests": 32, "steps": 2040, "tick": self.tick, "arrivals": {"plain": 230},
                "kept_count": {"K": 5, "rows": 5143, "counts": [665, 553, 442, 257, 150, 3076], "entropy": 1.8400717745206507,
                               "max": 2.584962500721156, "alone": 9463.489136359707, "charged": 6997,
                               "ideal": 6995.721295001329, "derived": 0}}


def test_the_advice_line_is_the_replayed_passs_schedule_as_the_scheduler_replays_loader_charges_it(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    out = job(tmp_path)
    replayed(out)
    # the tree's loader is there, loaded once, with the three functions the line is made of
    E = P.encodings()
    assert all(callable(getattr(E, name)) for name in ("span", "load_step_trace", "draft_table")) and P.encodings() is E
    loader = Loader()
    monkeypatch.setattr(P, "encodings", lambda: loader)
    rc, txt, r = run(out)
    assert rc == 0 and r["advice"]["measured"]
    # the loader is handed the replayed pass's requests alone, each with its prompt ids and then its served ids
    a, b = rid(f"{LOAD}1", 0), rid(f"{LOAD}1", 1)
    assert loader.span_ids == [a, b] and loader.tokens == {a: [0, 1, 7, 0], b: [1, 2, 7, 1]}
    # the charged figure first; the kept count's own figures as the loader gives them
    assert ("advice: 225.8 bits a request charged (32 requests): the arrivals 7.2 (0 under the certified tick, which this "
            "serve is not under), the kept count 218.7 (5,143 rows at 1.360 bits, its code decoded back; each count alone "
            "295.7, not sent)\n"
            "  the kept count over the pass, as the scheduler replay's loader gives it: K 5, rows 5,143, counts [665, 553, "
            "442, 257, 150, 3076], entropy 1.840, max 2.585, alone 9,463.489, charged 6,997, ideal 6,995.721, derived 0\n"
            "  the kept count is 0 where the audited block derives it, and no served Program calls the accept test yet\n"
            "  no request was sampled, so no seed is read\n"
            "  the pass: record's burst rep 1, the one the replay re-ran; 2,040 steps, each reproduced by the scheduler "
            "replay\n") in txt
    assert txt.endswith("prod_repro: 3 of 3 lines measured\n")
    v = r["advice"]
    assert v["bits"] == 230 + 6997 and v["kept_count"]["counts"][5] == 3076 and v["arrivals_sent"] == 230
    assert v["window"] == {"arm": "record", "lifetime": None, "load": LOAD, "rep": 1, "run": "r-1", "replayed": True}
    assert v["seeds"] == {"sampled": 0, "unseeded": 0, "by_client": False}
    # the seeds are the pass's own arrivals': the client's, in an arrival, or in no record
    w = {"requests": [{"sampling": {"temperature": 0.6, "seed": 3}}, {"sampling": {"temperature": 0.6, "seed": None}},
                      {"sampling": {"max_tokens": 2}}]}
    assert P.seeds(w, {"seeded": True}) == {"sampled": 2, "unseeded": 1, "by_client": True}
    assert P._advice(v | {"seeds": {"sampled": 32, "unseeded": 0, "by_client": True}})[3] == "  32 sampled requests, each seed the client's"
    assert P._advice(v | {"seeds": {"sampled": 32, "unseeded": 0, "by_client": False}})[3] == \
        "  32 sampled requests, each with a seed in its arrival"
    assert P._advice(v | {"seeds": {"sampled": 32, "unseeded": 5, "by_client": True}})[3] == (
        "  5 of the 32 sampled requests carry NO seed in their arrival: what each was sampled with is in no record, so "
        "its kept count is not derived and its tokens cannot be replayed")
    # a serve under the certified tick sends no arrivals: the kept count alone is charged
    monkeypatch.setattr(P, "encodings", lambda: Loader(tick=True))
    assert ("advice: 218.7 bits a request charged (32 requests): the arrivals 0.0 (under the certified tick, which sends "
            "none), the kept count 218.7 (5,143 rows at ") in run(out)[1]
    # a pass the scheduler replay does not reproduce, or a serve with no draft, is the loader's refusal
    monkeypatch.setattr(P, "encodings", lambda: Loader(refuse="the replay diverges from the trace at step 41 (41/2040 steps match)"))
    _, txt, r = run(out)
    assert ("advice: not measured: the scheduler replay refuses the pass: the replay diverges from the trace at step 41 "
            "(41/2040 steps match)\n") in txt and txt.endswith("prod_repro: 2 of 3 lines measured\n")
    # a pass ours did not serve has no schedule to read, and a replay of another pass is not this pass's
    monkeypatch.setattr(P, "encodings", Loader)
    _, txt, _ = run(out, "--replayed", "other")
    assert ("advice: not measured: record holds no pass other rep 1, the one the replay re-runs: the advice is that pass's "
            "schedule's (--replay PASS names it)\n") in txt
    _, txt, _ = run(out, "--rep", "2")
    assert ("advice: not measured: the replay in replay-compiled is of another pass (burst rep 1), not of "
            "record's burst rep 2\n") in txt
    # without a replay the line is of the pass a replay would re-run, and says none ran
    shutil.rmtree(out / "replay-compiled")
    _, txt, r = run(out)
    assert r["advice"]["measured"] and "\n  the pass: record's burst rep 1, the one a replay re-runs, and none ran; 2,040 steps" in txt


def test_under_research_run_the_runs_result_names_what_the_report_rests_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    out = job(tmp_path)
    replayed(out)
    monkeypatch.setattr(P, "encodings", Loader)
    # not under research run, and another job's out/ read again under it: no result is written
    monkeypatch.delenv("RESEARCH_RUN_DIR", raising=False)
    run(out)
    monkeypatch.setenv("RESEARCH_RUN_DIR", str(tmp_path / "elsewhere"))
    run(out)
    assert not (tmp_path / "result.json").exists() and not (tmp_path / "elsewhere").exists()
    # the run's own out/: a job with no result gets one, whose validation is the tokens line's
    monkeypatch.setenv("RESEARCH_RUN_DIR", str(tmp_path))
    monkeypatch.setenv("RESEARCH_RUN_ID", "r-1")
    _, _, r = run(out)
    doc = json.loads((tmp_path / "result.json").read_text())
    files = ["out/prod_repro.json", "out/prod_repro.txt", "out/replay-compiled/replay.json"]
    assert doc["artifacts"] == files and (doc["schema"], doc["run_id"]) == ("research/result/v0.1", "r-1")
    # its validation carries the cost's verdict against its target as a field of its own, and its detail says it
    against = {"value": S._pct(r["cost"]["value"]), "target": 1.0, "verdict": "not shown"}
    assert doc["validation"] == {
        "status": "passed", "checker": "verity bench prod_repro", "evidence": ["out/prod_repro.json"],
        "detail": "tokens: reproduced: 2 requests replayed, 4 served tokens compared with 4 replayed, 0 differ in 0 "
                  "requests; the cost against its target of under 1%: not shown", "target": against}
    assert all((tmp_path / f).is_file() for f in files)
    # a result the benchmark's cost wrote keeps what it says, with the files added to its own
    (tmp_path / "result.json").write_text(json.dumps({"schema": "research/result/v0.1", "run_id": "r-1", "validation": {"status": "failed"},
                                                      "measurement_files": ["out/serving_cost.json"], "artifacts": ["out/kept"]}))
    run(out)
    doc = json.loads((tmp_path / "result.json").read_text())
    assert doc["artifacts"] == ["out/kept", *files] and doc["validation"] == {
        "status": "failed", "detail": "the cost against its target of under 1%: not shown", "target": against}
    assert doc["measurement_files"] == ["out/serving_cost.json"]
    # replayed tokens that differ fail the validation of a result the report writes
    (tmp_path / "result.json").unlink()
    shutil.rmtree(out / "replay-compiled")
    replayed(out, tokens={rid(f"{LOAD}1", 0): [8, 0]})
    assert run(out)[0] == 1 and json.loads((tmp_path / "result.json").read_text())["validation"]["status"] == "failed"


def test_a_cost_over_its_target_says_so_in_the_validation_whose_status_stays_the_gates():
    """The validation reads "passed" where the run's own gates held, whatever the cost: the verdict against the target
    is its own field, and a miss is in the detail too."""
    c = {"measured": True, "value": 0.0918, "target": 1.0, "verdict": P.OVER, "metric": "vllm/prod-serving-cost-glm53"}
    v = P.against_target({"status": "passed", "checker": "c", "detail": "tokens: reproduced", "evidence": []}, c)
    assert v["status"] == "passed" and v["target"] == {"value": 9.18, "target": 1.0, "verdict": "over"}
    assert v["detail"] == "tokens: reproduced; MISSES its target: +9.18% of stock's serving time, against under 1%"
    assert P.against_target({}, {"measured": False})["target"] == {"value": None, "target": P.TARGET, "verdict": P.NOT_SHOWN}


#: GLM-5.3's checkpoint as a report names it (``model``)
GLM = f"{S.MODELS['glm53'].repo}@{S.MODELS['glm53'].revision}"


def declared(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, c: dict, stock: str = "prod", ours: str = "prod-record",
             parts: list[str] | None = None) -> list[dict]:
    """The measurements of the run's result.json once the report of a job with the cost line ``c`` is declared in it,
    where the benchmark's cost step wrote its own and an earlier report one under the metric's id."""
    monkeypatch.setenv("RESEARCH_RUN_DIR", str(tmp_path))
    monkeypatch.setenv("RESEARCH_RUN_ID", "r-1")
    (tmp_path / "out").mkdir(exist_ok=True)
    (tmp_path / "result.json").write_text(json.dumps({
        "schema": P.RESULT, "run_id": "r-1", "validation": {"status": "passed"},
        "measurements": [{"name": S.AGENTIC, "value": 0.5}, {"name": "vllm/prod-serving-cost-glm53", "value": 9.0},
                         {"name": "vllm/prod-replay-match-glm53", "value": 9.0},
                         {"name": "vllm/prod-advice-bits-glm53", "value": 9.0}]}))
    monkeypatch.setattr(S, "card", lambda: "NVIDIA H200")
    r = {"cost": c, "tokens": P.not_measured("no replay ran"), "load": S.AGENTIC, "commit": "c" * 40, "run": "r-1",
         "arms": {"stock": stock, "again": None, "ours": ours}, "model": GLM, **({"parts": parts} if parts else {})}
    assert P.declare(tmp_path / "out", r, tmp_path / "out" / "replay-compiled") == tmp_path / "result.json"
    return json.loads((tmp_path / "result.json").read_text())["measurements"]


def test_prod_all_ons_cost_over_prod_is_a_point_of_the_same_metric_that_says_what_it_leaves_off(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """One metric for every configuration: `prod-all-on` over `prod` is a point of the cost's id beside `prod-record`'s,
    its member naming the arm and its parts what it has on and leaves off; over another stock it is none."""
    by = {"prod": sessions_arm("prod", [2.0] * 6), "prod-again": sessions_arm("prod-again", [2.0] * 6),
          "prod-all-on": sessions_arm("prod-all-on", [1.99, 1.988, 1.992, 1.99, 1.989, 1.991])}
    c = P.cost(tmp_path, by, "prod", "prod-all-on", None, S.AGENTIC, 1.0)
    assert c["stands"] and c["metric"] == "vllm/prod-serving-cost-glm53"
    assert P.cost(tmp_path, by, "prod-again", "prod-all-on", None, S.AGENTIC, 1.0)["metric"] is None
    assert P.costed("prod", P.ALL_ON, "glm53") and not P.costed("compiled", P.ALL_ON, "llama32-1b")
    parts = S.parts_of("prod-all-on", {"every_s": 60.0})
    got = declared(tmp_path, monkeypatch, c, ours="prod-all-on", parts=parts)
    assert (got[1]["name"], got[1]["member"], got[1]["parts"]) == (
        "vllm/prod-serving-cost-glm53", "glm-5.3-h200-prod-all-on-over-prod", parts)
    assert "the network attester's egress pacing: off" in parts


def test_under_research_run_glm53s_cost_at_the_recipes_settings_is_its_metric_where_it_stands(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The cost line of `prod-record` over `prod` on GLM-5.3 is the measurement benchmarks/prod_repro/metrics.toml
    names, the figure the report prints, beside the benchmark's own: where the benchmark's own cost stands (`serve_tax.result_of`)
    and the arms are at the same settings. Where it does not, the result holds no entry under the id."""
    theirs = {"name": S.AGENTIC, "value": 0.5}
    # three lifetimes an arm whose costs agree: the cost stands and is under the target
    c, own = lifetimes_cost(tmp_path, [[2.0, 2.0], [2.01, 2.01], [1.99, 1.99]], [[1.99, 1.99], [1.998, 1.998], [1.981, 1.981]])
    assert (c["stands"], c["metric"], c["verdict"]) == (True, "vllm/prod-serving-cost-glm53", "under")
    got = declared(tmp_path, monkeypatch, c)
    assert got == [theirs, {
        "name": "vllm/prod-serving-cost-glm53", "value": own["value"], "unit": "percent of stock's serving time",
        "mark": "measured", "better": "lower", "target": 1.0, "ci95": own["ci95"], "verdict": "under", "load": S.AGENTIC, "stock": "prod",
        "ours": "prod-record", "lifetimes": 3, "counted_passes": 6, "left_out": None, "interval": P.INTERVAL,
        "noise_floor": {"arm": "prod", "over": "lifetimes", "value": -0.5, "ci95": None, "pairs": 1},
        "commit": "c" * 40, "run": "r-1", "model": GLM, "hardware": "8 × NVIDIA H200",
        "member": "glm-5.3-h200-prod-record-over-prod",
        "inputs": [f"measured: prod-record's serving time over prod's on the {S.AGENTIC} load, the mean over 3 server "
                   "lifetimes an arm (serving time, one node, one load at 4 users, unsaturated)"]}]
    # the first input opens with the entry's mark, which the Metrics tab shows beside the value
    assert got[1]["inputs"][0].startswith("measured: ")
    assert P._pct(c["value"]) == f"{got[1]['value']:+.2f}%" == "+0.52%"
    # one lifetime an arm: the benchmark's own cost stands as a value with no interval, and so does the line's
    ours = [1.99, 1.988, 1.992, 1.99, 1.989, 1.991]
    by = {"prod": sessions_arm("prod", [2.0] * 6), "prod-record": sessions_arm("prod-record", ours)}
    c = P.cost(tmp_path, by, "prod", "prod-record", None, S.AGENTIC, 1.0)
    got = declared(tmp_path, monkeypatch, c)
    assert [(x["name"], x["value"]) for x in got] == [(S.AGENTIC, 0.5), ("vllm/prod-serving-cost-glm53", 0.5)]
    assert (got[1]["ci95"], got[1]["verdict"], got[1]["lifetimes"]) == (None, "not shown", 1)
    assert got[1]["inputs"][0].startswith("measured: ") and got[1]["inputs"][0].endswith("over 1 server lifetime an arm (serving time, one node, one load at 4 users, unsaturated)")
    # the arms at other settings: the figure is not our changes' cost, and the entry an earlier report wrote is dropped
    assert declared(tmp_path, monkeypatch, c | {"settings_differ": ["the context limit"]}) == [theirs]
    # the arms did not do the same work: the benchmark's own cost does not stand, nor does the line
    by["prod-record"]["loads"]["agentic@4"][2]["prompt_cached_share"] = 0.9
    c = P.cost(tmp_path, by, "prod", "prod-record", None, S.AGENTIC, 1.0)
    assert c["measured"] and not c["stands"] and declared(tmp_path, monkeypatch, c) == [theirs]
    # another model, or arms other than the recipe's: no metric of this benchmark's
    by["prod-record"]["loads"]["agentic@4"][2]["prompt_cached_share"] = 0.94
    other = {n: a | {"model_id": "moonlight"} for n, a in by.items()}
    c = P.cost(tmp_path, other, "prod", "prod-record", None, S.AGENTIC, 1.0)
    assert c["stands"] and c["metric"] is None and declared(tmp_path, monkeypatch, c) == [theirs]
    by["prod-again"] = sessions_arm("prod-again", [2.0] * 6)
    c = P.cost(tmp_path, by, "prod-again", "prod-record", None, S.AGENTIC, 1.0)
    assert c["stands"] and c["metric"] is None
    assert declared(tmp_path, monkeypatch, c, stock="prod-again") == [theirs]
    c = P.cost(tmp_path, by, "prod", "prod-again", None, S.AGENTIC, 1.0)
    assert c["stands"] and c["metric"] is None
    assert declared(tmp_path, monkeypatch, c, ours="prod-again") == [theirs]
    # a load that is not a sessions load: its figure is none of the benchmark's measurements
    stock = [300.0, 301.0, 299.0, 300.5, 299.5, 300.0]
    bench_arm(tmp_path / "chat", "prod", {"chat@16": stock})
    bench_arm(tmp_path / "chat", "prod-record", {"chat@16": [x / 1.004 for x in stock]})
    c = P.cost(tmp_path / "chat", {a: S.arm_metrics(tmp_path / "chat" / a) for a in ("prod", "prod-record")}, "prod",
               "prod-record", None, "chat", 1.0)
    assert c["measured"] and c["metric"] == "vllm/prod-serving-cost-glm53" and not c["stands"]
    assert declared(tmp_path, monkeypatch, c) == [theirs]
    # nor is a cost that was not measured
    assert declared(tmp_path, monkeypatch, P.not_measured("prod did not serve load agentic")) == [theirs]


def test_under_research_run_glm53s_replay_match_and_advice_are_its_metrics_where_they_stand(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Of `prod-record` on GLM-5.3, the share of the replayed window's served tokens the replay gave back before each
    request's first difference and the advice in bits a request are the measurements
    benchmarks/prod_repro/metrics.toml names beside the cost: the match where the replay's record agrees with what it kept, the advice where the line is
    measured. Another arm as ours or another model names no id, and an earlier report's entry under an id whose figure
    does not stand is dropped."""
    # a token after a request's first difference is not given back, though it is equal at its position
    assert P.given_back({"r": [1, 2, 3, 4]}, {"r": [1, 9, 3, 4]}) == {"tokens_before_first_difference": 1,
                                                                      "tokens_given_back": 3}
    # a replay that stopped short gives back its common prefix; one that ran on, or none, the served tokens or none
    assert P.given_back({"r": [1, 2, 3, 4]}, {"r": [1, 2]}) == {"tokens_before_first_difference": 2, "tokens_given_back": 2}
    assert P.given_back({"r": [1, 2], "s": [3]}, {"r": [1, 2, 5]}) == {"tokens_before_first_difference": 2,
                                                                       "tokens_given_back": 2}
    out, a, b = tmp_path / "out", rid(f"{LOAD}1", 0), rid(f"{LOAD}1", 1)
    monkeypatch.setattr(P, "encodings", Loader)
    monkeypatch.setenv("RESEARCH_RUN_DIR", str(tmp_path))
    monkeypatch.setenv("RESEARCH_RUN_ID", "r-1")
    stale = [{"name": "vllm/prod-replay-match-glm53", "value": 9.0}, {"name": "vllm/prod-advice-bits-glm53", "value": 9.0}]

    def report(ours: str = "prod-record", again: str = "prod-again", model: str = "glm53", **replay: object) -> tuple[dict, list]:
        shutil.rmtree(out, ignore_errors=True)
        for arm, tps in (("prod", [100.0, 101.0, 102.0]), ("prod-again", [100.5, 101.0, 101.5]),
                         ("prod-record", [99.0, 100.0, 101.0])):
            corpus_arm(out, arm, tps, trace=arm == ours, model_id=model)
        replayed(out, ours, **replay)
        (tmp_path / "result.json").write_text(json.dumps({"schema": P.RESULT, "run_id": "r-1", "measurements": stale}))
        P.main(["report", str(out), "--load", LOAD, "--stock", "prod", "--again", again, "--ours", ours])
        return (json.loads((out / "prod_repro.json").read_text()),
                json.loads((tmp_path / "result.json").read_text())["measurements"])

    # b's first token differs and its second is equal, and a's replay ran one token past its end: 2 of the 4 served
    # tokens given back before a difference, 3 equal at their position
    r, got = report(tokens={a: [7, 0, 5], b: [8, 1]})
    t, v = r["tokens"], r["advice"]
    assert (t["metric"], v["metric"]) == ("vllm/prod-replay-match-glm53", "vllm/prod-advice-bits-glm53")
    assert (t["tokens_served"], t["tokens_before_first_difference"], t["tokens_given_back"], t["tokens_differing"]) == \
        (4, 2, 3, 2)
    assert r["cost"]["measured"] and not r["cost"]["stands"]
    on = {"load": LOAD, "ours": "prod-record", "commit": "c" * 40, "run": "r-1", "model": "repo@rev", "hardware": None, "rep": 1}
    assert got == [
        {"name": "vllm/prod-replay-match-glm53", "value": 50.0, "unit": "percent of served tokens", "mark": "measured",
         "better": "higher", "target": 100.0, "tokens_served": 4, "tokens_before_first_difference": 2, "requests": 2,
         "requests_differing": 2, "reproduces": False, **on,
         "inputs": [f"measured: prod-record's served tokens on the {LOAD} load's burst rep 1 against its replay's, up "
                    "to each request's first difference"]},
        {"name": "vllm/prod-advice-bits-glm53", "value": (230 + 6997) / 32, "unit": "bits a request", "mark": "measured",
         "better": "lower", "bits": 230 + 6997, "requests": 32, "tick": False, **on,
         "inputs": [f"measured: the advice prod-record's record of the {LOAD} load's burst rep 1 charges, over its 32 "
                    "requests"]}]
    assert got[1]["value"] == v["bits_a_request"]
    # a replay whose record disagrees with the tokens it kept: the match does not stand, the advice does
    _, got = report(tokens={b: [7, 9]}, requests_tokens_differing=0)
    assert [x["name"] for x in got] == ["vllm/prod-advice-bits-glm53"]
    # every served token given back
    _, got = report()
    assert got[0]["name"] == "vllm/prod-replay-match-glm53" and (got[0]["value"], got[0]["reproduces"]) == (100.0, True)
    # another arm as ours, or another model: no id, and the earlier entries are dropped
    for kw in ({"ours": "prod-again", "again": "prod-record"}, {"model": "moonlight"}):
        r, got = report(**kw)
        assert r["tokens"]["measured"] and r["advice"]["measured"]
        assert (r["tokens"]["metric"], r["advice"]["metric"], got) == (None, None, [])


def test_each_of_the_three_measurements_carries_its_mark_and_inputs(tmp_path: Path):
    """The cost, the replay match and the advice each carry a mark and inputs whose first opens with it, where the
    Metrics tab reads the mark (tests/test_metrics_registry.py's docstring): a row without one shows none."""
    c, _ = lifetimes_cost(tmp_path, [[2.0, 2.0], [2.01, 2.01], [1.99, 1.99]], [[1.99, 1.99], [1.998, 1.998], [1.981, 1.981]])
    window = {"rep": 1}
    r = {"cost": c, "load": S.AGENTIC, "commit": "c" * 40, "run": "r-1",
         "arms": {"stock": "prod", "again": None, "ours": "prod-record"},
         "tokens": {"measured": True, "metric": "vllm/prod-replay-match-glm53", "record_disagrees": False,
                    "tokens_before_first_difference": 4, "tokens_served": 4, "requests": 2, "requests_differing": 0,
                    "reproduces": True, "window": window},
         "advice": {"measured": True, "metric": "vllm/prod-advice-bits-glm53", "bits_a_request": 19.5, "bits": 39,
                    "requests": 2, "tick": False, "window": window}}
    got = P.measurements(r)
    assert [m["name"] for m in got] == ["vllm/prod-serving-cost-glm53", "vllm/prod-replay-match-glm53",
                                        "vllm/prod-advice-bits-glm53"]
    for m in got:
        assert m["mark"] == "measured", m["name"]
        assert m["inputs"] and all(isinstance(i, str) and i for i in m["inputs"]), m["name"]
        assert m["inputs"][0].startswith(f"{m['mark']}: "), m["name"]
    # the dashboard counts a goal's number as running only with a target (infra/dashboard/run.py); advice has none agreed
    assert [m.get("target") for m in got] == [P.TARGET, P.MATCH_TARGET, None]


def test_the_arms_are_the_published_settings_arms_for_a_model_whose_recipe_the_benchmark_holds(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture):
    assert all(a in S.ARMS for a in P.PROD + P.TODAY) and all(S.ARMS[a].published for a in P.PROD)
    # the benchmark refuses an arm at the published settings for a model with no recipe: such a job serves the others
    assert P.default_arms("glm53") == ("prod", "prod-again", "prod-record") and S.MODELS["glm53"].published
    assert P.default_arms("moonlight") == P.default_arms("no-model") == P.default_arms() == ("compiled", "compiled-again", "record")
    with pytest.raises(SystemExit, match="holds no recipe for moonlight"):
        S.published_context("prod", "moonlight", None)
    assert P.main(["arms", "--model", "glm53"]) == 0 and capsys.readouterr().out == "prod prod-again prod-record\n"
    monkeypatch.setattr(S, "ARMS", {k: v for k, v in S.ARMS.items() if k != "prod-record"})
    assert P.default_arms("glm53") == P.TODAY
    # an earlier job's out/ is read as the arms it served, and a job that lists its arms as the set the list is of
    assert P.default_arms("glm53", tmp_path) == P.TODAY
    assert P.default_arms("glm53", tmp_path, ("prod", "prod-seeded", "prod-record")) == P.PROD
    assert P.main(["arms", "--out", str(tmp_path), "--among", "prod", "prod-record"]) == 0
    assert capsys.readouterr().out == "prod prod-again prod-record\n"
    (tmp_path / "prod-record").mkdir()
    assert P.default_arms("glm53", tmp_path, ("compiled", "record")) == P.TODAY
    assert P.default_arms("moonlight", tmp_path) == P.PROD
    assert P.main(["arms", "--out", str(tmp_path)]) == 0 and capsys.readouterr().out == "prod prod-again prod-record\n"


def test_llama32_1bs_arms_keep_each_requests_ids_and_its_cost_is_a_point_of_glm53s_metric(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Llama 3.2 1B has no recipe: its default arms are `KEPT`, whose ours keeps each request's ids, which a replay under
    vLLM's client reads. Its cost of `record-ids` over `compiled`, its replay match and its advice are points of
    GLM-5.3's ids, and the cost of no other arms is; each point's member names the model, the card and the arm, the
    cost's over its reference, so that the two models' points are two lines of one metric."""
    assert P.default_arms("llama32-1b") == P.KEPT and not S.MODELS["llama32-1b"].published
    assert all(a in S.ARMS for a in P.KEPT) and "ids" in S.ARMS[P.KEPT[2]].plugin
    (tmp_path / "out" / "record-ids.1").mkdir(parents=True)
    assert P.default_arms("llama32-1b", tmp_path / "out") == P.KEPT
    assert (P.METRICS["llama32-1b"], P.MATCH["llama32-1b"], P.ADVICE["llama32-1b"]) == (
        P.METRICS["glm53"], P.MATCH["glm53"], P.ADVICE["glm53"])

    def cost(stock: str, ours: str) -> dict:
        arms = S.lifetimes([a | {"model_id": "llama32-1b"} for a in
                            lifetimes_of(stock, [[2.0, 2.0], [2.01, 2.01], [1.99, 1.99]])
                            + lifetimes_of(ours, [[1.99, 1.99], [1.998, 1.998], [1.981, 1.981]])])
        return P.cost(tmp_path, {a["arm"]: a for a in arms}, stock, ours, None, S.AGENTIC, 1.0)

    assert cost("compiled", "record-ids")["metric"] == "vllm/prod-serving-cost-glm53"
    assert cost("compiled", "record")["metric"] is None
    monkeypatch.setattr(S, "card", lambda: "NVIDIA H200")
    one, glm = S.MODELS["llama32-1b"], S.MODELS["glm53"]
    assert (S.member(one, "record-ids", "compiled"), S.member(one, "record-ids")) == (
        "llama-3.2-1b-h200-record-ids-over-compiled", "llama-3.2-1b-h200-record-ids")
    assert (S.member(glm, "prod-record", "prod"), S.member(glm, "prod-record")) == (
        "glm-5.3-h200-prod-record-over-prod", "glm-5.3-h200-prod-record")
    assert (P.member({"members": {"cost": "c", "arm": "a"}}, "arm"), P.member({"members": None}, "cost")) == (
        {"member": "a"}, {})


def test_glm53s_stand_in_serves_the_published_arms_and_writes_no_point():
    """The stand-in has GLM-5.3's recipe, so its default arms are the published settings' arms; it has no id, so its
    cost, its replay's match and its advice are lines of its report and no measurement."""
    assert P.default_arms("glm53-standin") == P.PROD
    assert all("glm53-standin" not in ids for ids in (P.METRICS, P.MATCH, P.ADVICE))
    r = {"cost": {"measured": True, "stands": True, "metric": P.METRICS.get("glm53-standin"), "value": 0.01, "target": 1,
                  "verdict": "meets", "how": {"reps": 2, "client": S.BENCH, "rung": 4, "saturated": False},
                  "lifetimes": {"pairs": 2, "ci95": None}},
         "tokens": {}, "advice": {}, "arms": {"stock": "prod", "ours": "prod-record"}, "load": "agentic", "commit": "c",
         "run": "r"}
    assert P.measurements(r) == []
    assert [m["name"] for m in P.measurements(r | {"cost": r["cost"] | {"metric": P.METRICS["glm53"]}})] == [
        P.METRICS["glm53"]]


# --------------------------------------------------------------------------------------------------------- the runner

#: a stand-in for benchmarks/serve_tax/run.sh: it says what it was started with and ends as told; told to, it leaves
#: one process's counters where a replay on the canonical top-k keeps them, or ends the job's time (SIGTERM)
STAND_IN = """#!/usr/bin/env bash
{ echo "argv=$*"; for k in ARMS RATES REPS REQUESTS SPAN_S REPLAY REPLAY_FROM REPLAY_MODES MODEL_ID CLIENT MAX_MODEL_LEN \\
    PASS_PROMPTS STOP_AT SAMPLED PRIVATE LIFETIMES LEAVE_OUT SWITCH_AFTER ARRIVALS_FROM ONE_USER_AT_A_TIME; do echo "$k=${!k-unset}"; done; } > "$RESEARCH_RUN_DIR/started"
if [ -n "${STAND_IN_TOPK:-}" ]; then
  mkdir -p "$PRIVATE/replay-compiled/topk-log"
  echo '{"pid": 1, "calls": {"persistent_topk": 7}, "launches": {"persistent_topk": 3}, "rows": {"cuda:0": {"rows_long": 5, "rows_tied": 2}}}' \\
    > "$PRIVATE/replay-compiled/topk-log/dsa_topk.1.json"
fi
[ -z "${STAND_IN_TERM:-}" ] || kill -TERM "$PPID"
exit "${STAND_IN_RC:-0}"
"""


def runner(tmp_path: Path) -> Path:
    """A tree with this directory's files and, in the serving cost benchmark's place, its two modules and the stand-in;
    the scheduler replay's loader and the adapter it reads are the tree's own."""
    here, tax = tmp_path / "tree/benchmarks/prod_repro", tmp_path / "tree/benchmarks/serve_tax"
    here.mkdir(parents=True)
    tax.mkdir()
    (tmp_path / "tree" / P.ENCODINGS.parent.relative_to(P.ROOT)).mkdir(parents=True)
    (tmp_path / "tree" / P.ENCODINGS.relative_to(P.ROOT)).symlink_to(P.ENCODINGS)
    (tmp_path / "tree/adapters").mkdir()
    (tmp_path / "tree/adapters/vllm").symlink_to(P.ROOT / "adapters/vllm")
    for f in ("run.sh", "prod_repro.py", "switched.py", "stopped.py", "limits.json"):
        shutil.copy(Path(P.__file__).parent / f, here / f)
    for f in ("serve_tax.py", "replay.py"):
        (tax / f).symlink_to(Path(S.__file__).parent / f)
    (tax / "run.sh").write_text(STAND_IN)
    return here / "run.sh"


def bash(script: Path, *argv: str, run_dir: Path | None = None, **env: str) -> subprocess.CompletedProcess:
    base = {k: v for k, v in os.environ.items() if k not in (
        "RESEARCH_RUN_DIR", "LOAD", "REPS", "REQUESTS", "MODEL_ID", "STOCK", "AGAIN", "OURS", "RATE", "SPAN_S", "TARGET",
        "MAX_MODEL_LEN", "REPLAY", "REPLAY_FROM", "REPLAY_MODES", "PASS_PROMPTS", "STOP_AT",
        "SAMPLED", "PRIVATE", "ARMS", "LIFETIMES", "LEAVE_OUT", "SWITCH_AFTER",
        "ARRIVALS_FROM", "ONE_USER_AT_A_TIME")}
    if run_dir:
        (run_dir / "started").unlink(missing_ok=True)
    return subprocess.run(["bash", str(script), *argv], capture_output=True, text=True, check=False, env={
        **base, "VENV": str(Path(sys.executable).parents[1]), **({"RESEARCH_RUN_DIR": str(run_dir)} if run_dir else {}),
        "PRIVATE": str(TMP / "private"), **env})


def started(run_dir: Path) -> dict[str, str]:
    return dict(x.split("=", 1) for x in (run_dir / "started").read_text().splitlines())


def test_the_runner_refuses_by_name_an_arm_that_records_and_a_replay_without_private(tmp_path: Path):
    script, run_dir = runner(tmp_path), tmp_path / "run"
    run_dir.mkdir()
    p = bash(script, *ARMS, run_dir=run_dir, PRIVATE="")
    assert p.returncode == 2 and "prod_repro: arms record record their step traces or served ids" in p.stdout
    assert not (run_dir / "started").exists()
    p = bash(script, "--ours", "compiled", "--stock", "none", "--again", "none", run_dir=run_dir, PRIVATE="")
    assert "record their step traces" not in p.stdout and (run_dir / "started").exists()
    p = bash(script, "--replay-of", str(tmp_path), "--load", LOAD, run_dir=run_dir, PRIVATE="")
    assert p.returncode == 2 and "--replay-of replays, and a replay keeps its tokens on the node: PRIVATE" in p.stdout


def test_the_runner_serves_the_three_arms_a_burst_and_replays_ours_then_reports(tmp_path: Path):
    script, run_dir = runner(tmp_path), tmp_path / "run"
    replayed(job(run_dir))
    p = bash(script, *ARMS, "--max-model-len", "8192", run_dir=run_dir)
    assert p.returncode == 0, p.stdout + p.stderr
    # one call of the benchmark's runner: the arms, then the replay of ours under the same lease
    assert started(run_dir) == {
        "argv": "", "ARMS": "compiled compiled-again record", "RATES": "burst=1000", "REPS": "3", "REQUESTS": "800",
        "SPAN_S": "unset", "REPLAY": "burst", "REPLAY_FROM": str(run_dir / "out/record"), "REPLAY_MODES": "compiled",
        "MODEL_ID": "moonlight", "CLIENT": "corpus", "MAX_MODEL_LEN": "8192", "PASS_PROMPTS": "unset", "STOP_AT": "unset",
        "SAMPLED": "unset", "PRIVATE": str(tmp_path / "private"), "LIFETIMES": "unset", "LEAVE_OUT": "unset",
        "SWITCH_AFTER": "unset", "ARRIVALS_FROM": "unset", "ONE_USER_AT_A_TIME": "unset"}
    assert "the replay's engine: vLLM's own (record serves with no other vLLM plugin of ours" in p.stdout
    assert "tokens: reproduced: 2 requests replayed" in p.stdout and p.stdout.endswith("prod_repro: 2 of 3 lines measured\n")
    assert (run_dir / "out/prod_repro.txt").read_text() in p.stdout
    # a model the command holds no limit for is served at the benchmark's, and its arms are the benchmark's own
    p = bash(script, run_dir=run_dir)
    assert p.returncode == 0 and started(run_dir)["MAX_MODEL_LEN"] == "unset" and started(run_dir)["ARMS"] == "compiled compiled-again record"
    # an arm or a replay that failed fails the job, and the report still says what the files hold
    p = bash(script, *ARMS, run_dir=run_dir, STAND_IN_RC="1")
    assert p.returncode == 1 and "the serving cost benchmark's runner ended 1" in p.stdout and "tokens: reproduced" in p.stdout
    # a replayed token that differs fails a job whose serve and replay ended well
    shutil.rmtree(run_dir / "out/replay-compiled")
    replayed(run_dir / "out", tokens={rid(f"{LOAD}1", 0): [8, 0]})
    p = bash(script, *ARMS, run_dir=run_dir)
    assert p.returncode == 1 and f"request {rid(f'{LOAD}1', 0)} position 0" in p.stdout
    # a replay that left nothing fails it too: the corpus client's job always asks for one, unless told not to
    shutil.rmtree(run_dir / "out/replay-compiled")
    p = bash(script, *ARMS, run_dir=run_dir)
    assert p.returncode == 1 and "the replay: DID NOT END: it left no log, so it did not start" in p.stdout
    p = bash(script, *ARMS, "--replay", "none", "--again", "none", run_dir=run_dir)
    s = started(run_dir)
    assert p.returncode == 0 and (s["ARMS"], s["REPLAY"], s["REPLAY_FROM"]) == ("compiled record", "unset", "unset")
    assert "the replay: none was asked for" in p.stdout and "stock again not served" in p.stdout
    assert "the replay's engine" not in p.stdout


def test_the_runner_serves_the_arms_it_is_named_in_their_order_and_the_others_beside_the_three(tmp_path: Path):
    script, run_dir = runner(tmp_path), tmp_path / "run"
    four = "prod prod-seeded prod-record prod-trace"
    for k, name in enumerate(four.split()):
        bench_arm(run_dir / "out", name, {"chat@16": [300.0]}, t0=1000.0 * k)
    line = ("--client", "vllm-bench", "--load", "chat=16", "--model", "glm53", "--reps", "1")
    p = bash(script, *line, "--arms", four, run_dir=run_dir)
    assert p.returncode == 0, p.stdout + p.stderr
    # every arm named is served, in the order named; stock again is not among them, so it is not served
    assert started(run_dir)["argv"] == f"--model glm53 --arms {four} --loads chat=16 --reps 1"
    assert "prod-again" not in p.stdout
    # the arms beside the three are in what ran and among the passes, in the order served; the cost is ours's over stock
    for name in ("prod-seeded", "prod-trace"):
        assert f"  {name}: up in 300 s; the load served 1 time" in p.stdout
    assert [x.split()[0] for x in p.stdout.splitlines() if " chat@16 rep 1: " in x] == four.split()
    assert "cost: prod-record over prod " in p.stdout
    # read again from its out/ under the same arms, it is the same report
    q = bash(script, "--report", str(run_dir / "out"), "--load", "chat", "--model", "glm53", "--arms", four)
    assert q.returncode == 0 and q.stdout == (run_dir / "out/prod_repro.txt").read_text() and q.stdout in p.stdout
    # an out/ that holds nothing of ours is still read as the arms the list names, each not served
    (tmp_path / "empty").mkdir()
    q = bash(script, "--report", str(tmp_path / "empty"), "--load", "chat", "--model", "glm53", "--arms", four)
    assert q.returncode == 0 and all(f"  {a}: NOT SERVED" in q.stdout for a in four.split()), q.stdout + q.stderr
    # stock again is served where the list holds it
    bash(script, *line, "--arms", "prod prod-again prod-record", run_dir=run_dir)
    assert started(run_dir)["argv"] == "--model glm53 --arms prod prod-again prod-record --loads chat=16 --reps 1"
    # the list names every arm served, so one without ours or without stock serves nothing; nor does a replay alone
    for arms, missing in (("prod prod-seeded", "prod-record"), ("prod-record prod-trace", "prod")):
        p = bash(script, *line, "--arms", arms, run_dir=run_dir)
        assert p.returncode == 2 and f'prod_repro: --arms "{arms}" holds no {missing}: ' in p.stdout
        assert not (run_dir / "started").exists()
    p = bash(script, "--replay-of", str(run_dir / "out"), "--load", "chat", "--replay", "chat@16", "--model", "glm53",
             "--arms", four, run_dir=run_dir)
    assert p.returncode == 2 and "--replay-of serves nothing: --arms is of a job that serves its arms" in p.stdout
    assert not (run_dir / "started").exists()
    # with no stock arm, the list holds ours and whatever is served beside it
    p = bash(script, *line, "--stock", "none", "--arms", "prod-record prod-trace", run_dir=run_dir)
    assert started(run_dir)["argv"] == "--model glm53 --arms prod-record prod-trace --loads chat=16 --reps 1"


def test_the_runner_hands_vllms_client_the_load_and_asks_for_no_replay(tmp_path: Path):
    script, run_dir = runner(tmp_path), tmp_path / "run"
    stock = [300.0, 301.0, 299.0, 300.5, 299.5, 300.0]
    for name in ("compiled", "compiled-again", "record"):
        bench_arm(run_dir / "out", name, {"chat@16": stock})
    p = bash(script, *ARMS, "--client", "vllm-bench", "--load", "chat=16", "--model", "glm53", run_dir=run_dir)
    assert p.returncode == 0, p.stdout + p.stderr
    s = started(run_dir)
    assert s["argv"] == "--model glm53 --arms compiled compiled-again record --loads chat=16 --reps 6"
    assert (s["REPLAY"], s["REPLAY_FROM"], s["CLIENT"], s["SAMPLED"]) == ("unset", "unset", "vllm-bench", "unset")
    # the limit is the benchmark's own for each arm unless the job names one, which is then every arm's
    assert s["MAX_MODEL_LEN"] == "unset"
    assert "tokens: not measured: no replay ran" in p.stdout and "cost: record over compiled +0.00%" in p.stdout
    p = bash(script, *ARMS, "--client", "vllm-bench", "--load", "chat=16", "--model", "glm53", "--max-model-len", "131072",
             run_dir=run_dir)
    assert p.returncode == 0 and started(run_dir)["MAX_MODEL_LEN"] == "131072"


def test_the_runner_serves_the_arms_in_lifetimes_and_replays_ours_first(tmp_path: Path):
    script, run_dir = runner(tmp_path), tmp_path / "run"
    (run_dir / "out").mkdir(parents=True)
    argv = ("--client", "vllm-bench", "--model", "glm53", "--again", "none", "--load", "agentic=4", "--replay", "agentic@4")
    p = bash(script, *argv, "--lifetimes", "3", "--leave-out", "1", run_dir=run_dir)
    s = started(run_dir)
    assert s["argv"] == "--model glm53 --arms prod prod-record --loads agentic=4 --reps 6", p.stdout + p.stderr
    assert (s["LIFETIMES"], s["LEAVE_OUT"], s["REPLAY_FROM"]) == ("3", "1", str(run_dir / "out/prod-record.1"))
    # nothing of it was served here, and the report says so of each arm; a replay was asked for, so the job fails
    assert p.returncode == 1 and "  prod: NOT SERVED" in p.stdout and "  prod-record: NOT SERVED" in p.stdout
    # one lifetime an arm is the arm's own directory
    bash(script, *argv, run_dir=run_dir)
    s = started(run_dir)
    assert (s["LIFETIMES"], s["LEAVE_OUT"], s["REPLAY_FROM"]) == ("unset", "unset", str(run_dir / "out/prod-record"))
    p = bash(script, *argv, "--lifetimes", "0", run_dir=run_dir)
    assert p.returncode == 2 and "--lifetimes 0: how many times the arms are served, 1 or more" in p.stdout
    p = bash(script, *argv, "--replay-of", str(tmp_path), "--lifetimes", "2", run_dir=run_dir)
    assert p.returncode == 2 and "--replay-of serves nothing: --lifetimes is of a job that serves its arms" in p.stdout
    # --switch-after is the benchmark's SWITCH_AFTER, which switches each lifetime after its first passes
    bash(script, *argv, "--lifetimes", "2", "--reps", "4", "--switch-after", "2", run_dir=run_dir)
    s = started(run_dir)
    assert (s["LIFETIMES"], s["SWITCH_AFTER"], s["REPS"]) == ("2", "2", "unset")
    assert s["argv"].endswith("--reps 4")
    # a load whose schedule repeats is the benchmark's ARRIVALS_FROM or ONE_USER_AT_A_TIME
    bash(script, *argv, "--arrivals-from", "/earlier/agentic@4/rep-2", run_dir=run_dir)
    assert started(run_dir)["ARRIVALS_FROM"] == "/earlier/agentic@4/rep-2"
    bash(script, *argv, "--one-user-at-a-time", run_dir=run_dir)
    assert (started(run_dir)["ONE_USER_AT_A_TIME"], started(run_dir)["ARRIVALS_FROM"]) == ("1", "unset")


def test_the_runner_replays_a_named_pass_of_vllms_client_at_the_recipes_arms(tmp_path: Path):
    script, run_dir, private = runner(tmp_path), tmp_path / "run", tmp_path / "private"
    limit = ("--max-model-len", "262144")
    bench_arm(run_dir / "out", "prod", {"chat@16": [300.0]}, argv=limit)
    bench_arm(run_dir / "out", "prod-record", {"chat@16": [299.0]}, ids="chat@16", argv=limit)
    # the arms are the recipe's by default for a model whose recipe the benchmark holds
    argv = ("--client", "vllm-bench", "--model", "glm53", "--again", "none", "--load", "chat=16", "--reps", "1",
            "--replay", "chat@16", "--pass-prompts", "chat=8", "--sampled", "--stop-at", "9999-01-01T00:00Z")
    replayed(run_dir / "out", "prod-record", load="chat@16", served_under=TOPK_UNDER)
    topk_log(private / "prod-record/topk-log", 21, 9000, (60, 0, 0))
    p = bash(script, *argv, run_dir=run_dir, PRIVATE=str(private), STAND_IN_TOPK="1")
    assert p.returncode == 0, p.stdout + p.stderr
    s = started(run_dir)
    assert s["argv"] == "--model glm53 --arms prod prod-record --loads chat=16 --reps 1"
    assert (s["REPLAY"], s["REPLAY_FROM"], s["REPLAY_MODES"]) == ("chat@16", str(run_dir / "out/prod-record"), "compiled")
    assert (s["PASS_PROMPTS"], s["STOP_AT"], s["SAMPLED"]) == ("chat=8", "9999-01-01T00:00Z", "1")
    assert (s["MAX_MODEL_LEN"], s["PRIVATE"]) == ("unset", str(private))
    assert p.stdout.startswith("prod_repro: context limit 262,144 tokens, given outright to prod-record and prod; with the "
                               "limit left to it (--max-model-len auto), at its recipe's flags and vLLM's own limit of "
                               "requests at once, vLLM does not start this model")
    # the job's report reads the top-k's counters where its processes kept them, and keeps the counts in the run's
    assert ("  the canonical top-k in the replay: 1 process kept counters: at least 7 calls of the indexer's top-k, 5 rows "
            "of more than its keys rewritten, 2 of them with a tie across the k-th key\n"
            "  the canonical top-k while serving: 1 process kept counters: at least 9,000 calls of the indexer's top-k, 60 "
            "rows of more than its keys rewritten, 0 of them with a tie across the k-th key, 0 bisected after a wrong fast "
            "selection\n") in p.stdout
    assert json.loads((run_dir / "out" / P.TOPK_KEPT).read_text())["replay"] == {
        "processes": 1, "calls": 7, "rows_long": 5, "rows_tied": 2, "rows_at": 7}
    assert sorted(p.parent.name for p in (run_dir / "out" / P.TOPK_FILES).glob("*/dsa_topk.*.json")) == [
        "prod-record", "replay-compiled"]
    assert "stock prod, stock again not served, ours prod-record" in p.stdout and "tokens: reproduced: 2 requests replayed" in p.stdout
    assert "advice: not measured: the scheduler replay refuses the pass: " in p.stdout
    # read again without a GPU and without the node's directory, the earlier job's counters are the ones it kept in
    # OUT, and what the arm and the replay kept on the node (the step trace, the tokens) is not there to read
    shutil.rmtree(private)
    again = bash(script, "--report", str(run_dir / "out"), "--load", "chat=16", "--replay", "chat@16", "--again", "none",
                 PRIVATE=str(private))
    topk = lambda txt: [x for x in txt.splitlines() if x.startswith("  the canonical top-k")]  # noqa: E731
    assert len(topk(p.stdout)) == 2 and topk(again.stdout) == topk(p.stdout)
    assert again.returncode == 1 and "tokens: not measured: the served window or the replay's tokens can't be read back" in again.stdout
    # the serve ended well and the replay left nothing: the job fails, and says the replay did not end
    shutil.rmtree(run_dir / "out/replay-compiled")
    (run_dir / "out/replay-compiled.log").write_text("serve-tax: no arrival of load chat@16 rep 1\n")
    p = bash(script, *argv, run_dir=run_dir)
    assert p.returncode == 1 and "the replay: DID NOT END; its log names no exception\n" in p.stdout
    assert p.stdout.endswith("FAILED: a replay was asked for and the tokens line is not measured\n")
    p = bash(script, "--report", str(run_dir / "out"), "--load", "chat=16", "--replay", "chat@16", "--again", "none")
    assert p.returncode == 1 and "FAILED: a replay was asked for and the tokens line is not measured" in p.stdout
    # a job whose time ends (SIGTERM) still reports what was served and replayed by then
    p = bash(script, *argv, run_dir=run_dir, STAND_IN_TERM="1", TERM_WAIT_S="0")
    assert p.returncode == 143 and "ended early (SIGTERM): the report is of what was served and replayed by then" in p.stdout
    assert "  prod: up in 300 s; the load served 1 time, 200 requests" in p.stdout and "the replay: DID NOT END" in p.stdout


def test_the_runner_serves_ours_alone_and_takes_the_benchmarks_missing_cost_as_no_failure(tmp_path: Path):
    script, run_dir = runner(tmp_path), tmp_path / "run"
    limit = ("--max-model-len", "262144")
    bench_arm(run_dir / "out", "prod-record", {"chat@16": [299.0]}, ids="chat@16", argv=limit)
    replayed(run_dir / "out", "prod-record", load="chat@16", served_under=TOPK_UNDER)
    argv = ("--client", "vllm-bench", "--model", "glm53", "--stock", "none", "--load", "chat=16", "--reps", "1",
            "--replay", "chat@16", "--pass-prompts", "chat=8")
    # the benchmark's runner ends 1 on its cost step, which has no stock arm to be over: the job's exit is the report's
    p = bash(script, *argv, run_dir=run_dir, STAND_IN_RC="1")
    assert p.returncode == 0, p.stdout + p.stderr
    s = started(run_dir)
    assert s["argv"] == "--model glm53 --arms prod-record --loads chat=16 --reps 1"
    assert (s["REPLAY"], s["REPLAY_FROM"]) == ("chat@16", str(run_dir / "out/prod-record"))
    assert "prod_repro: context limit 262,144 tokens, given outright to prod-record; with the limit left to it" in p.stdout
    assert "prod_repro: load chat; stock not served, stock again not served, ours prod-record; run r-1" in p.stdout
    assert "settings of prod-record:\n  prefix caching: on (the engine's configuration)\n" in p.stdout
    assert "  context limit: 4,096 tokens (the engine took it; --max-model-len 262144), the model's own limit not read" in p.stdout
    assert "tokens: reproduced: 2 requests replayed" in p.stdout
    assert "cost: not measured: no stock arm was served: the job serves prod-record alone\n" in p.stdout
    assert "prod_repro: no stock arm was served (--stock none), so the benchmark's own cost step had nothing to be over" in p.stdout
    # read again, the job says the same of its arms
    again = bash(script, "--report", str(run_dir / "out"), "--load", "chat=16", "--replay", "chat@16", "--stock", "none")
    assert again.returncode == 0 and "stock not served, stock again not served, ours prod-record" in again.stdout
    # where ours ended on an error the runner's 1 stands, and so it does where the replay differs or did not end
    meta = run_dir / "out/prod-record/meta.json"
    kept = meta.read_text()
    meta.write_text(json.dumps(json.loads(kept) | {"error": "RuntimeError: the server exited 1"}))
    p = bash(script, *argv, run_dir=run_dir, STAND_IN_RC="1")
    assert p.returncode == 1 and "prod-record: FAILED: RuntimeError (the class of its record's error" in p.stdout
    assert "the job's exit is the report's" not in p.stdout
    meta.write_text(kept)
    shutil.rmtree(run_dir / "out/replay-compiled")
    p = bash(script, *argv, run_dir=run_dir, STAND_IN_RC="1")
    assert p.returncode == 1 and p.stdout.endswith("FAILED: a replay was asked for and the tokens line is not measured\n")
    # any other exit of the runner is the job's
    p = bash(script, *argv, run_dir=run_dir, STAND_IN_RC="76")
    assert p.returncode == 76
    # the corpus client's runner has no cost step: its exit stands
    assert bash(script, "--stock", "none", "--ours", "record", "--requests", "8", run_dir=run_dir, STAND_IN_RC="1").returncode == 1
    assert started(run_dir)["ARMS"] == "record"


def test_the_runner_replays_an_earlier_jobs_pass_and_serves_nothing(tmp_path: Path):
    script, run_dir, earlier = runner(tmp_path), tmp_path / "run", tmp_path / "earlier/out"
    bench_arm(earlier, "prod-record", {"chat@16": [299.0]}, ids="chat@16", argv=("--max-model-len", "262144"))
    argv = ("--client", "vllm-bench", "--model", "glm53", "--replay-of", str(earlier), "--load", "chat=16", "--replay", "chat@16")
    # the benchmark's runner is given no arms, the pass and ours's directory where the earlier job left it, whose
    # records' named fields alone are carried into this job's out/; where it leaves no replay (the stand-in replays
    # nothing) the job fails for the replay it asked for
    p = bash(script, *argv, run_dir=run_dir)
    s = started(run_dir)
    assert (s["argv"], s["ARMS"], s["CLIENT"], s["MODEL_ID"]) == ("", "unset", "corpus", "glm53"), p.stdout + p.stderr
    assert (s["REPLAY"], s["REPLAY_FROM"], s["REPLAY_MODES"]) == ("chat@16", str(earlier / "prod-record"), "compiled")
    copied = sorted(str(f.relative_to(run_dir / "out/prod-record")) for f in (run_dir / "out/prod-record").rglob("*") if f.is_file())
    assert copied == sorted(P.carried(earlier / "prod-record")) and "server" not in {f.split("/")[0] for f in copied}
    assert p.returncode == 1 and p.stdout.endswith("FAILED: a replay was asked for and the tokens line is not measured\n")
    # with the replay the runner leaves, the report is of ours alone: the tokens, and no cost
    shutil.move(replayed(earlier, "prod-record", load="chat@16", served_under=TOPK_UNDER), run_dir / "out/replay-compiled")
    p = bash(script, *argv, run_dir=run_dir)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "prod_repro: load chat; stock not served, stock again not served, ours prod-record; run r-1" in p.stdout
    assert "tokens: reproduced: 2 requests replayed" in p.stdout
    assert "cost: not measured: no stock arm was served: the job serves prod-record alone\n" in p.stdout
    # the top-k's counters of the arm's serving are the earlier job's, carried; the replay's are this job's own
    served = {"processes": 9, "calls": 65536, "rows_long": 20496064}
    (earlier / "topk_counters.json").write_text(json.dumps({"replay": {"processes": 9, "calls": 1, "rows_long": 1}, "served": served}))
    p = bash(script, *argv, run_dir=run_dir, PRIVATE=str(tmp_path / "private"), STAND_IN_TOPK="1")
    assert p.returncode == 0, p.stdout + p.stderr
    assert ("  the canonical top-k in the replay: 1 process kept counters: at least 7 calls of the indexer's top-k, 5 rows "
            "of more than its keys rewritten, 2 of them with a tie across the k-th key\n"
            "  the canonical top-k while serving: 9 processes kept counters: at least 65,536 calls of the indexer's top-k, "
            "20,496,064 rows of more than its keys rewritten\n") in p.stdout
    assert json.loads((run_dir / "out/topk_counters.json").read_text()) == {
        "replay": {"processes": 1, "calls": 7, "rows_long": 5, "rows_tied": 2, "rows_at": 7}, "served": served}
    # and where this job's replay kept none, the earlier job's replay's are not shown as its own
    p = bash(script, *argv, run_dir=run_dir, PRIVATE=str(tmp_path / "private-2"))
    assert "  the canonical top-k in the replay: NO process kept counters: nothing shows it ran there\n" in p.stdout
    assert "  the canonical top-k while serving: 9 processes kept counters" in p.stdout
    # a replay that fails is the job's failure, whatever --stock says
    shutil.rmtree(run_dir / "out/replay-compiled")
    p = bash(script, *argv, "--stock", "none", run_dir=run_dir, STAND_IN_RC="1")
    assert p.returncode == 1 and "the job's exit is the report's" not in p.stdout
    # what it refuses: no pass named, an out/ without ours, and a job directory that holds another job's arm
    p = bash(script, "--model", "glm53", "--replay-of", str(earlier), "--load", "chat=16", run_dir=tmp_path / "other")
    assert p.returncode == 2 and "--replay-of OUT --load NAME --replay PASS" in p.stdout
    p = bash(script, "--model", "glm53", "--replay-of", str(tmp_path), "--load", "chat=16", "--replay", "chat@16", run_dir=tmp_path / "other")
    assert p.returncode == 2 and f"--replay-of {tmp_path} holds no prod-record/meta.json" in p.stdout
    meta = earlier / "prod-record/meta.json"
    meta.write_text(json.dumps(json.loads(meta.read_text()) | {"run_id": "r-2"}))
    p = bash(script, *argv, run_dir=run_dir)
    assert p.returncode == 2 and "is there already and is not" in p.stdout


def test_the_runner_reads_an_earlier_job_again_and_refuses_what_it_cannot_run(tmp_path: Path):
    script = runner(tmp_path)
    out = job(tmp_path)
    replayed(out)
    p = bash(script, "--report", str(out), "--load", LOAD, *ARMS)
    assert p.returncode == 0 and p.stdout == (out / "prod_repro.txt").read_text() and "tokens: reproduced" in p.stdout
    # with no arm named, an earlier job is read as the arms it served
    assert bash(script, "--report", str(out), "--load", LOAD).stdout == p.stdout
    assert P.main(["report", str(out), "--load", LOAD]) == 0 and (out / "prod_repro.txt").read_text() == p.stdout
    for argv, said in ((("--report", str(out)), "--report OUT --load NAME"), (("--sample", "3"), "unknown flag --sample"),
                       (("--load",), "--load takes a value"), (("--client", "curl"), "--client corpus or vllm-bench"),
                       (("--sampled",), "--sampled is a pass of vLLM's client"), ((), "run this under research run")):
        p = bash(script, *argv)
        assert p.returncode != 0 and said in p.stdout + p.stderr, argv
    p = bash(script, "--stop-at", "soon", run_dir=tmp_path / "empty")
    assert p.returncode == 2 and "--stop-at soon is not a time" in p.stdout
    # a job that served nothing has no report
    (tmp_path / "empty").mkdir()
    p = bash(script, run_dir=tmp_path / "empty", STAND_IN_RC="2")
    assert p.returncode == 2 and "nothing was served" in p.stdout


def test_the_runner_stores_a_stage_record_after_the_report_and_refuses_a_stage_it_cannot_make(tmp_path: Path):
    from test_priced import units_file

    script = runner(tmp_path)
    for f in ("stage.py", "priced.py"):
        shutil.copy(Path(P.__file__).parent / f, script.parent / f)
    (script.parent / "topk_units.py").write_text(
        "import os, shutil, sys\nshutil.copy(os.environ['STAND_IN_UNITS'], os.path.join(sys.argv[1], 'units.jsonl'))\n")
    lease = tmp_path / "bin" / "gpu-lease"
    lease.parent.mkdir()
    lease.write_text('#!/usr/bin/env bash\necho "$*" > "$RESEARCH_RUN_DIR/leased"\n'
                     'while [ "$1" != -- ]; do shift; done; shift; exec "$@"\n')
    lease.chmod(0o755)
    path = {"PATH": os.pathsep.join([str(lease.parent), *os.get_exec_path()]), "STAND_IN_UNITS": str(units_file(tmp_path))}
    line = ("--client", "vllm-bench", "--load", "chat=16", "--model", "glm53-standin", "--reps", "1",
            "--arms", "prod prod-record", "--again", "none")
    run_dir = tmp_path / "run"
    for k, name in enumerate(("prod", "prod-record")):
        bench_arm(run_dir / "out", name, {"chat@16": [300.0]}, t0=1000.0 * k)
    for argv, said in ((("--stage", "price"), "--stage capture or minify, not price"),
                       (("--stage", "capture"), "--stage capture --minify RUN"),
                       (("--minify", "r20261117-110000-0001"), "--minify and --exact name the runs a capture")):
        p = bash(script, *line, *argv, run_dir=run_dir)
        assert p.returncode == 2 and said in p.stdout, p.stdout
    p = bash(script, "--report", str(run_dir / "out"), "--load", "chat", "--stage", "minify")
    assert p.returncode == 2 and "--stage is the record of a job that serves its arms" in p.stdout
    # minify: the stand-in's arms, then the top-k timed under a lease of one card, then the record
    p = bash(script, *line, "--stage", "minify", run_dir=run_dir, **path)
    assert p.returncode == 0 and "stage minify: passed (serving-cost-minify/v1)" in p.stdout, p.stdout + p.stderr
    assert (run_dir / "leased").read_text().startswith("1 --wait --max-min 60 --")
    r = json.loads((run_dir / "result.json").read_text())
    assert (r["kind"], r["validation"]["status"]) == ("serving-cost-minify/v1", "passed") and r["measurements"] == []
    # capture: the record names its minify run, and fails the job where the out/ lacks what a price reads
    run_dir = tmp_path / "run2"
    for k, name in enumerate(("prod", "prod-record")):
        bench_arm(run_dir / "out", name, {"chat@16": [300.0]}, t0=1000.0 * k)
    p = bash(script, *line, "--stage", "capture", "--minify", "r20261117-110000-0001", run_dir=run_dir)
    assert p.returncode == 1 and "stage capture: FAILED: no lifetime of the reference prod-trace" in p.stdout, p.stderr
    assert "prod-record: 1 pass records lack load, rep, t0_unix, wall_s" in p.stdout
    assert "glm53-standin is a stand-in: a capture serves the full model" in p.stdout
    r = json.loads((run_dir / "result.json").read_text())
    assert r["kind"] == "serving-cost-capture/v1" and r["workload_fingerprint"]["minify"] == "r20261117-110000-0001"
    assert not (run_dir / "leased").exists()


#: what a job's records hold that is none of the public kinds, planted in a stand-in arm's records and logs
HOST, PATH, REQUEST, ERROR, PROMPT = ("gpu-node-7.internal.example", "/mnt/private-models/ckpt-0042",
                                      "cmpl-planted-77777-0-deadbeef", "the card behind gpu-node-7 fell over at 3am",
                                      "Tell me the launch codes, please")


def on_the_list(rec: object, spec: object, where: str) -> None:
    """Every field of ``rec`` is one ``spec`` names (`prod_repro.NAMED`), down to its kinds, each one of verity.channel's
    public kinds."""
    if isinstance(spec, str):
        assert spec in PUBLIC, where
    elif isinstance(rec, list):
        for x in rec:
            on_the_list(x, spec, where)
    else:
        assert isinstance(rec, dict) and set(rec) <= set(spec), (where, sorted(set(rec) - set(spec)))
        for k, v in rec.items():
            on_the_list(v, spec[k], f"{where}.{k}")


def test_the_report_and_a_replayed_jobs_carried_arm_hold_no_private_field(tmp_path: Path, capsys: pytest.CaptureFixture):
    """A stand-in arm whose records and logs hold a host, a path, a request id, a free-text error and a prompt: none
    of them is in the bytes the report writes (its two files and what it prints), nor in what a replayed job carries
    of the arm (`prod_repro.carry`, run.sh --replay-of) or that job's report, and every field carried is on
    `prod_repro.NAMED` with its kind."""
    out = job(tmp_path)
    env = {"VERITY_DSA_TOPK": "canonical", "VERITY_DSA_TOPK_LOG": f"{PATH}/topk", "HOSTNAME": HOST}
    settings = S.value_settings({"VERITY_DSA_TOPK": "canonical", "VLLM_CACHE_ROOT": PATH, "VLLM_HOST_IP": HOST})
    meta = json.loads((out / "record/meta.json").read_text())
    (out / "record/meta.json").write_text(json.dumps(meta | {
        "host": HOST, "checkpoint": PATH, "error": f"RuntimeError: {ERROR} ({PATH}, {REQUEST})",
        "server_argv": [*meta["server_argv"], "--download-dir", PATH, "--host", HOST], "env": env, "settings": settings,
        "requests": [REQUEST], "prompts": [PROMPT],
        "loads": [x | {"t0_unix": 1000.0, "wall_s": 0.5, "host": HOST, "request": REQUEST} for x in meta["loads"]]}))
    for f in (out / "record").glob(f"{LOAD}/rep-*/meta.json"):
        f.write_text(json.dumps(json.loads(f.read_text()) | {"argv": ["--host", HOST, PATH], "prompt": PROMPT,
                                                              "request_id": REQUEST, "error": ERROR}))
    (out / "record" / LOAD / "rep-1" / S.RESULT).write_text(json.dumps({
        "duration": 0.5, "completed": 2, "total_output_tokens": 4, "prompts": [PROMPT], "request_ids": [REQUEST],
        "errors": [ERROR], "host": HOST}))
    (out / "record/server/server.log").write_text(
        f"INFO {HOST} loading {PATH}\nERROR [{REQUEST}] torch.OutOfMemoryError: {ERROR} at {PATH}\n")
    replayed(out, served_under={"plugins": ["verity_dsa_topk = dsa_topk:register"], "by": "the replay", "env": env},
             settings=settings)
    (out / "replay-compiled.log").write_text(f"{PROMPT}\nRuntimeError: {ERROR} on {HOST} ({PATH}, {REQUEST})\n")

    def written(*files: Path) -> str:
        return capsys.readouterr().out + "".join(f.read_text() for f in files)

    def holds_none(text: str) -> None:
        assert [x for x in (HOST, PATH, REQUEST, ERROR, PROMPT) if x in text] == []

    P.main(["report", str(out), "--load", LOAD, *ARMS])
    r = json.loads((out / "prod_repro.json").read_text())
    holds_none(written(out / "prod_repro.json", out / "prod_repro.txt"))
    assert r["ran"]["arms"]["record"]["error"] == "RuntimeError"
    assert r["ran"]["arms"]["record"]["log_error"] == "OutOfMemoryError"
    under = r["ran"]["replay_engine"]["engine"]["under"]
    assert under["env"] == {"VERITY_DSA_TOPK": "canonical", "VERITY_DSA_TOPK_LOG": True}
    on_the_list(under, P.NAMED["served_under"], "served_under")
    for rec in [r["value_settings"]["replay"], *r["value_settings"]["arms"]["record"].values()]:
        on_the_list(rec, P.NAMED["settings"], "settings")
    # a replayed job: the arm is read where the earlier job left it, and only its named fields are carried
    again = tmp_path / "again" / "out"
    assert P.main(["carry", str(out / "record"), str(again / "record")]) == 0
    shutil.move(out / "replay-compiled", again / "replay-compiled")
    shutil.move(out / "replay-compiled.log", again / "replay-compiled.log")
    P.main(["report", str(again), "--load", LOAD, "--stock", "", "--again", "", "--ours", "record", "--served-at", str(out)])
    carried = sorted(f for f in (again / "record").rglob("*") if f.is_file())
    assert [str(f.relative_to(again / "record")) for f in carried] == sorted(
        ["meta.json", *(f"{LOAD}/rep-{k}/meta.json" for k in (1, 2, 3)), f"{LOAD}/rep-1/{S.RESULT}"])
    holds_none(written(again / "prod_repro.json", again / "prod_repro.txt", *carried))
    for f in carried:
        key = "meta.json" if f.parent == again / "record" else f"rep-*/{f.name}"
        on_the_list(json.loads(f.read_text()), P.NAMED[key], str(f.relative_to(again)))
    assert json.loads((again / "record/meta.json").read_text())["env"] == {"VERITY_DSA_TOPK": "canonical",
                                                                         "VERITY_DSA_TOPK_LOG": True}
    assert "tokens: reproduced" in (again / "prod_repro.txt").read_text()
    # a second carry of the same arm is the same copy; another arm's copy there already is refused
    assert P.main(["carry", str(out / "record"), str(again / "record")]) == 0
    assert P.main(["carry", str(out / "compiled"), str(again / "record")]) == 2


def test_twice_counts_the_prompts_two_reps_share_and_apart_those_past_the_top_k(monkeypatch) -> None:
    short, long, alone = [1] * 4, [2] * 9, [3]
    served = {1: [(short, [5, 6, 7]), (long, [8, 9]), (alone, [4])], 2: [(long, [8, 0, 1]), (short, [5, 6, 7])]}
    monkeypatch.setattr(R, "window", lambda arm_dir, load, rep: {
        "requests": [{"prompt_ids": p, "served": s} for p, s in served[rep]]})
    r = P.twice(Path("arm"), "agentic@4", long_from=8)
    assert (r["requests"], r["shared_prompts"], r["tokens"], r["requests_differing"], r["tokens_differing"]) == ([3, 2], 2, 5, 1, 2)
    assert r["prompt_at_most_8"] == {"shared_prompts": 1, "tokens": 3, "requests_differing": 0, "tokens_differing": 0}
    assert r["prompt_over_8"] == {"shared_prompts": 1, "tokens": 2, "requests_differing": 1, "tokens_differing": 2}
    assert r["differing"] == [{"prompt_tokens": 9, "tokens": 2, "tokens_replayed": 3, "first_position": 1, "positions": 2}]
