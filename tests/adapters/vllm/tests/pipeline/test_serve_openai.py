"""`verity-vllm serve-openai` on CPU: request parsing and SSE framing as vLLM's OpenAI server does them, and, over a stand-in
engine and committer, the HTTP stream, the HTTP id -> engine id -> runner id map and the check of committed ids against
streamed ones."""
from __future__ import annotations

import asyncio
import collections
import json
import socket
import threading
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from verity import hooks as H
from verity.protocols.run import schemes as declarations
from verity_vllm.pipeline import ids_protocol as idp
from verity.protocols.accounting.network.verifier import id_form as IDF
from verity.protocols.accounting.network.verifier import io_tie as IT
from verity import release as REL
from verity.protocols.accounting.network.verifier.link_frame import HEADER
from verity.protocols.accounting.scheme import Lacks

from tests.pipeline import predicted
from verity_vllm.commit import served_record as SR
from verity_vllm.compiler import compile_slice as CS
from verity_vllm.compiler import served_rows as SRW
from verity_vllm.engine import served_seed
from verity_vllm.engine.served_seed import DEFAULT_SEED, UNSEEDED, derived
from verity_vllm.engine.step_trace import scheduler_config
from verity_vllm import messages as M
from verity_vllm.pipeline import cli
from verity_vllm.pipeline import serve_commit as sc
from verity_vllm.pipeline import serve_openai as so
from verity_vllm.pipeline import serve_protocol as proto
from verity_vllm.pipeline import serve_row as RW
from verity_vllm.pipeline import serve_seal as ss
from verity_vllm.pipeline.serve_admit import Admission, Delta
from verity_vllm.records.predicted_row import FILE

CERTIFIER_BODY = {"model": "m", "prompt": [128000, 791, 4062], "max_tokens": 4, "min_tokens": 4, "stream": True,
                  "ignore_eos": True, "temperature": 0}


# ---------------------------------------------------------------------------------------------------------------- protocol

def test_certifier_body_parses_to_its_sampling():
    p = proto.PlainProtocol()
    req = p.parse(dict(CERTIFIER_BODY, seed=0))
    assert (req.prompt, req.stream, req.max_tokens, req.include_usage) == ([128000, 791, 4062], True, 4, False)
    sp = p.sampling_params(req, p.max_tokens(req, 512, 3, {"temperature": 0.6}), {"temperature": 0.6})
    assert sp == {"max_tokens": 4, "min_tokens": 4, "ignore_eos": True, "temperature": 0, "top_p": 1.0, "top_k": 0, "seed": 0,
                  "output_kind": "delta"}


def test_text_prompt_and_defaults():
    p = proto.PlainProtocol()
    req = p.parse({"prompt": ["hello"], "stream": False})
    assert (req.prompt, req.stream, req.max_tokens, req.add_special_tokens) == ("hello", False, 16, True)
    assert p.sampling_params(req, 16, {"temperature": 0.6})["temperature"] == 0.6
    assert p.sampling_params(req, 16, {})["output_kind"] == "final_only"


def test_max_tokens_as_vllm_bounds_it():
    p = proto.PlainProtocol()
    assert p.max_tokens(p.parse({"prompt": [1] * 500, "max_tokens": 64}), 512, 500, {}) == 12
    assert p.max_tokens(p.parse({"prompt": [1], "max_tokens": None}), 512, 1, {"max_tokens": 7}) == 7
    with pytest.raises(ValueError, match="exceeds model's maximum context length"):
        p.max_tokens(p.parse({"prompt": [1] * 600}), 512, 600, {})


@pytest.mark.parametrize("body", [{"prompt": []}, {"prompt": [1, -2]}, {"prompt": [[1], [2]]}, {"prompt": 3}, {"prompt": [1], "n": 2},
                                  {"prompt": [1], "echo": True}, {"prompt": [1], "logprobs": 1},
                                  {"prompt": [1], "stream_options": {"include_usage": True}}])
def test_refused_bodies(body):
    with pytest.raises(proto.RequestError):
        proto.PlainProtocol().parse(body)


def test_usage_rule_is_vllms():
    assert proto.should_include_usage(None, True) == (True, True)
    assert proto.should_include_usage(None, False) == (False, False)
    assert proto.should_include_usage({"include_usage": True}, False) == (True, False)
    assert proto.should_include_usage({"include_usage": True, "continuous_usage_stats": True}, False) == (True, True)
    assert proto.should_include_usage({"include_usage": False, "continuous_usage_stats": True}, False) == (False, False)


def test_frames_are_vllms_serialization():
    """vLLM's `completion_stream_generator` at d9105ea80: a choice chunk is `model_dump_json(exclude_unset=True)` of a
    CompletionStreamResponse whose choice sets every field it names (so its nulls stay), the usage chunk
    `exclude_unset=False, exclude_none=True` with `choices=[]`; UsageInfo's field order is prompt, total, completion."""
    p = proto.PlainProtocol()
    base = dict(request_id="cmpl-1-0", created=7, model="m")
    assert p.chunk(**base, text=" é", finish_reason=None, stop_reason=None, prompt_token_ids=None, token_ids=None, usage=None) == (
        '{"id":"cmpl-1-0","object":"text_completion","created":7,"model":"m","choices":[{"index":0,"text":" é","logprobs":null,'
        '"finish_reason":null,"stop_reason":null,"prompt_token_ids":null,"token_ids":null}]}')
    assert p.chunk(**base, text="x", finish_reason="length", stop_reason=None, prompt_token_ids=None, token_ids=[5],
                   usage=proto.usage_of(3, 4)).endswith('"token_ids":[5]}],"usage":{"prompt_tokens":3,"total_tokens":7,"completion_tokens":4}}')
    assert p.usage_chunk(**base, usage=proto.usage_of(128, 16)) == (
        '{"id":"cmpl-1-0","object":"text_completion","created":7,"model":"m","choices":[],'
        '"usage":{"prompt_tokens":128,"total_tokens":144,"completion_tokens":16}}')
    assert proto.sse("{}") == b"data: {}\n\n" and proto.SSE_DONE == b"data: [DONE]\n\n"
    assert proto.http_chunk(b"data: x\n\n") == b"9\r\ndata: x\n\n\r\n"


def test_plain_frames_agree_with_vllm():
    """Where vLLM is installed (the GPU nodes' env), the plain frames are its frames."""
    pytest.importorskip("vllm.entrypoints.openai.completion.protocol")
    got = proto.framing_agrees(proto.VllmProtocol())
    assert got["agrees"], got["differences"]


#: a two-token id-form stream at P = 140, every byte: each event 138 bytes and two spaces, then the end
TWO_IDS_AT_140 = (
    b'data: {"object":"chat.completion.chunk","created":0,"model":"verity","choices":[{"index":0,"token_id":      4853,'
    b'"finish_reason":null}]}  \n\n'
    b'data: {"object":"chat.completion.chunk","created":0,"model":"verity","choices":[{"index":0,"token_id":      4884,'
    b'"finish_reason":null}]}  \n\n'
    b"data: [DONE]\n\n")


def test_ids_frames_are_the_scans_id_events():
    """`IdsProtocol`: each id its own `io_tie.id_event` of P bytes, however many ids a delta carries; the stream's end
    is the scan's trailer; no usage, and a stream returns its ids, whatever the request asks; P below an event's 138
    bytes is refused."""
    p = idp.IdsProtocol(payload=140, base=proto.PlainProtocol(True))
    assert (p.name, p.http, proto.PlainProtocol.http) == ("ids", False, True)
    assert p.events(token_ids=[4853, 4884], text="ab", finish_reason=None) + proto.SSE_DONE == TWO_IDS_AT_140
    assert proto.SSE_DONE == IT.TRAILER and p.events(token_ids=[]) == b""
    req = p.parse(dict(CERTIFIER_BODY, stream_options={"include_usage": True, "continuous_usage_stats": True}))
    assert (req.include_usage, req.continuous_usage, req.return_token_ids) == (False, False, True)
    assert not p.parse(dict(CERTIFIER_BODY, stream=False)).return_token_ids
    assert "ids" in proto.framings() and idp.ID_PAYLOAD == 512 - HEADER.size
    with pytest.raises(ValueError, match="at least 138"):
        idp.IdsProtocol(payload=137, base=proto.PlainProtocol())


def test_command_is_registered_and_defaults_to_the_setting_that_fits_network_certifications_plan():
    opts = cli.parse("serve-openai", ["--model", "m", "--revision", "r", "--out", "/tmp/x", "--no-commit", "--port", "0"], environ={})
    assert (opts.port, opts.commit, opts.precision, opts.window_steps, opts.scheme) == (0, False, "verity_int8", 64, "rows-sha512")
    assert (opts.protocol, opts.run_id, opts.hf_home) == ("vllm", "local", None)
    assert so.engine_options(opts)["quantization"] == "verity_int8" and "attention_backend" not in so.engine_options(opts)
    exact = cli.parse("serve-openai", ["--model", "m", "--revision", "r", "--precision", "int8_exact"], environ={})
    assert so.engine_options(exact)["attention_backend"] == "CUSTOM"
    assert "enable_prefix_caching" not in so.engine_options(opts)
    cached = cli.parse("serve-openai", ["--model", "m", "--revision", "r", "--prefix-caching"], environ={})
    assert so.engine_options(cached)["enable_prefix_caching"] is True
    env = cli.parse("serve-openai", ["--model", "m", "--revision", "r"], environ={"RESEARCH_RUN_ID": "r1", "HF_HOME": "/h"})
    assert (env.run_id, env.hf_home) == ("r1", "/h")
    with pytest.raises(SystemExit):
        cli.parse("serve-openai", ["--out", "/tmp/x"], environ={})


@pytest.mark.parametrize("kw", [{"tensor_parallel_size": 2}, {"tensor_parallel_size": 8}, {"pipeline_parallel_size": 2}])
def test_an_engine_over_more_than_one_gpu_is_refused_by_name(kw):
    opts = cli.parse("serve-openai", ["--model", "m", "--revision", "r"], environ={})
    assert so.one_gpu(so.engine_options(opts)) == so.engine_options(opts)
    with pytest.raises(so.UsageError, match="the multi-GPU model is not served"):
        so.one_gpu({**so.engine_options(opts), **kw})


@pytest.mark.parametrize("precision, parts, scope", [("verity_int8", ("linears",), "linears"),
                                                     ("int8_exact", ("linears", "attention"), "all"), ("pin", ("linears",), None),
                                                     ("bfloat16", ("linears",), None)])
def test_every_precision_registers_the_verity_int8_method_before_the_engine(precision, parts, scope):
    got: list = []
    assert so.register_int8(precision, got.append) == scope
    assert got == [parts] and "linears" in got[0]
    assert set(so.INT8_PARTS) == set(so.PRECISIONS)


def test_preflight_refuses_a_commit_without_ninja_before_the_model_loads(tmp_path):
    man = predicted.row(tmp_path)
    opts = cli.parse("serve-openai", ["--model", "m", "--revision", "r", "--row-build", str(man), "--out", str(tmp_path),
                                      *CLASS], environ={})
    with pytest.raises(cli.UsageError, match=r"ninja is\) on PATH, or pass --no-commit$"):
        so.preflight(opts, which=lambda _: None)
    so.preflight(opts, which=lambda _: "/v/bin/ninja")
    so.preflight(cli.parse("serve-openai", ["--model", "m", "--revision", "r", "--no-commit", "--out", str(tmp_path)], environ={}),
                 which=lambda _: None)
    with pytest.raises(cli.UsageError, match="window-steps"):
        so.preflight(cli.parse("serve-openai", ["--model", "m", "--revision", "r", "--window-steps", "0"], environ={}),
                     which=lambda _: "/v/bin/ninja")


def test_an_out_in_the_runs_directory_is_refused_by_name_and_none_names_the_flag(tmp_path):
    """The serve's directory holds its private records (requests, step traces, salts), which a run uploads with no filter by
    name: ``--out`` is refused as ``$RESEARCH_RUN_DIR`` or ``$OUT`` or inside either, and has no default."""
    run = tmp_path / "run"
    env = {"RESEARCH_RUN_DIR": str(run), "OUT": str(run / "out")}

    def refusal(*out: str) -> str | None:
        try:
            so.preflight(cli.parse("serve-openai", ["--model", "m", "--revision", "r", "--no-commit", *out], environ={}),
                         which=lambda _: None, environ=env)
        except cli.UsageError as e:
            return str(e)
        return None

    assert refusal().startswith("--out DIR is required")
    for inside in (run, run / "serve", run / "out"):
        assert refusal("--out", str(inside)).startswith(f"--out {inside} is $RESEARCH_RUN_DIR ({run}) or inside it"), inside
    assert refusal("--out", str(tmp_path / "serve")) is None


def _stand_in(name: str, log: list) -> SimpleNamespace:
    """A declared scheme's stand-in: its attach files a kernel that logs entering and leaving each block it wraps, and
    returns a report whose release logs."""
    def kernel(due, inner):
        log.append(("in", name))
        out = inner(None)
        log.append(("out", name))
        return out

    def attach(ex, ctx):
        log.append(("attach", name, dict(ctx["settings"])))
        ex.request(name, H.ComputeBlockWith(kernel))
        return SimpleNamespace(release=lambda: log.append(("release", name)))
    return SimpleNamespace(name=name, option="", settings={"k": 0}, depends=(), resource=Lacks("a stand-in"), kernels=Lacks("a stand-in"), check_settings=lambda own: None, attach=attach,
                           requests=lambda ctx: (), messages=())


def _listing(monkeypatch, tmp_path, protocols: str, log: list) -> Any:
    stand = {n: _stand_in(n, log) for n in ("a", "b")}
    monkeypatch.setattr(declarations, "DECLARATIONS", dict.fromkeys(stand, "stand-in"))
    monkeypatch.setattr(declarations, "get", stand.__getitem__)
    return cli.parse("serve-openai", ["--model", "m", "--revision", "r", "--out", str(tmp_path), "--protocols", protocols,
                                      "--protocols-config", json.dumps({"a": {"k": 1}})], environ={})


def test_a_serve_attaches_each_listed_scheme_by_name_the_earlier_outer_and_releases_each(monkeypatch, tmp_path):
    """``--protocols a,b`` attaches both declared schemes, each with its settings under its own name, through
    `messages.attach_listed`; at a block both wrap, ``a``, listed first, is the outer; shutdown's `write_reports`
    releases both."""
    from verity_vllm.pipeline.scheme_plugin import write_reports

    log: list = []
    found = so.listed(_listing(monkeypatch, tmp_path, "a,b", log), tmp_path)
    assert [(s.name, given) for s, given in found] == [("a", {"k": 1}), ("b", {})]
    ex = M.Exchange()
    assert [r.release is not None for r in M.attach_listed(ex, found)] == [True, True]
    assert ex.attached == {"b": {"k": 0}, "a": {"k": 1}}
    log.clear()
    ex.compute(H.BlockDue("l0", 0, {}, "bf16", {}), lambda inputs: log.append(("block",)))
    assert log == [("in", "a"), ("in", "b"), ("block",), ("out", "b"), ("out", "a")]
    log.clear()
    write_reports(ex, tmp_path)
    assert sorted(log) == [("release", "a"), ("release", "b")]
    with pytest.raises(M.Refused, match="a is listed 2 times"):
        M.attach_listed(M.Exchange(), so.listed(_listing(monkeypatch, tmp_path, "a,a", log), tmp_path))


def test_a_listed_scheme_that_is_not_declared_is_refused_by_name(monkeypatch, tmp_path):
    with pytest.raises(cli.UsageError, match="--protocols a,nope: nope names no declared scheme"):
        so.listed(_listing(monkeypatch, tmp_path, "a,nope", []), tmp_path)


@pytest.mark.parametrize("protocols", ["pouw:eps1-sm120-h1fx1", "pouw"])
def test_the_first_stage_is_refused_by_name_before_the_model_loads(tmp_path, protocols):
    opts = cli.parse("serve-openai", ["--model", "m", "--revision", "r", "--out", str(tmp_path / "serve"), "--no-commit",
                                      "--protocols", protocols], environ={})
    with pytest.raises(cli.UsageError, match=f"--protocols {protocols}: {protocols}: the first stage is deleted; useful work "
                                             "is Pearl\\+'s, attached by its declared name"):
        so.preflight(opts, which=lambda _: None)


def test_a_declared_schemes_option_is_refused_naming_its_name(tmp_path):
    opts = cli.parse("serve-openai", ["--model", "m", "--revision", "r", "--out", str(tmp_path),
                                      "--protocols", "pouw:pearl-c-h100-v1-h3"])
    with pytest.raises(cli.UsageError, match="pouw:pearl-c-h100-v1-h3 is pearl-plus's option: list it as --protocols "
                                             "pearl-plus, its settings under 'pearl-plus'"):
        so.listed(opts, tmp_path)


def test_salt_pipes_take_pearl_plus_salt_from_the_run_before_serving_its_one_source(monkeypatch, tmp_path):
    """``--salt-pipes DIR`` lists Pearl+ with ``coins`` ``run``, its salt the serving job's run's (`commit_coins.SaltPipes`);
    beside ``--challenger-gate``, outside ``VERITY_PROTOCOLS_CONFIG``'s private, or with no scheme listed, refused."""
    (pipes := tmp_path / "private" / "pearl-plus" / "salt").mkdir(parents=True)
    monkeypatch.setenv("VERITY_PROTOCOLS_CONFIG", json.dumps({"private": str(tmp_path / "private")}))

    def opts(*more: str) -> so.Options:
        return cli.parse("serve-openai", ["--model", "m", "--revision", "r", "--out", str(tmp_path / "serve"),
                                          "--precision", "bfloat16", *more], environ={})

    def refusal(*more: str) -> str | None:
        return so.scheme_refusal(opts("--protocols", "pearl-plus", *more), so.listed(opts("--protocols", "pearl-plus", *more),
                                                                                    tmp_path))

    [(scheme, given)] = so.listed(opts("--protocols", "pearl-plus", "--salt-pipes", str(pipes)), tmp_path)
    assert (scheme.name, given["coins"], given["challenger"]) == ("pearl-plus", "run", "")
    assert refusal("--salt-pipes", str(pipes), "--challenger-gate", "g", "--challenger-peer", "p") == (
        "--salt-pipes and --challenger-gate are two sources of the salt coin: it has one")
    assert refusal("--salt-pipes", str(tmp_path)).startswith(f"--salt-pipes {tmp_path}: a directory under "
                                                             "VERITY_PROTOCOLS_CONFIG's private")
    assert so.unlisted_refusal(opts("--salt-pipes", str(pipes))) == (
        "--salt-pipes carries a listed scheme's salt coin: it needs --protocols")


def test_the_served_commit_is_rows_sha512_alone(tmp_path):
    """rows-sha512 is the one served scheme: a committing run is refused before the model loads until it names its bench
    row's Build of record, and by the committer before it builds anything; vllm-v1 (SHA-256) is no longer a choice."""
    def parse(*more: str) -> so.Options:
        return cli.parse("serve-openai", ["--model", "m", "--revision", "r", "--out", str(tmp_path), *CLASS, *more], environ={})

    def refusal(opts: so.Options) -> str | None:
        try:
            so.preflight(opts, which=lambda _: "/v/bin/ninja")
        except cli.UsageError as e:
            return str(e)
        return None

    man = predicted.row(tmp_path)
    assert parse().scheme == ss.ROWS == "rows-sha512" and ss.SCHEMES == (ss.ROWS,)
    assert "pass --row-build DIR" in refusal(parse())
    assert refusal(parse("--row-build", str(man))) is None and refusal(parse("--no-commit")) is None
    bare = cli.parse("serve-openai", ["--model", "m", "--revision", "r", "--out", str(tmp_path), "--row-build", str(man)],
                     environ={})
    assert "sizes the Commit's arena from the window class the configuration declares: pass --window-class S,P,O" in refusal(bare)
    assert "is not S,P,O[,LANES,EVERY]" in refusal(parse("--row-build", str(man), "--window-class", "4,27"))
    assert refusal(parse("--row-build", str(man), "--window-class", "4,27,2")) == (
        "--window-class 4,27,2 bounds a step at 4 sequences of 29 positions, and the engine admits 8 of 512: pass "
        "--max-num-seqs 4 --max-model-len 29")
    assert refusal(parse("--row-build", str(man), "--window-class", "4,27,2", "--max-num-seqs", "4", "--max-model-len",
                         "29")) is None
    with pytest.raises(cli.UsageError, match="pass --row-build DIR"):
        ss.committer(parse(), llm=None)
    with pytest.raises(SystemExit):
        parse("--scheme", "vllm-v1")


def test_the_served_commit_binds_only_the_build_of_record_predict_wrote(tmp_path):
    """The row's Build of record is the ahead-of-time compiler's (`predict row`): a dir with no record of predict's (a traced
    Build's), another schema's, or a record binding another compiler than this tree's is refused before the model loads,
    committing or not; the Build is the dir itself (no --programs-root)."""
    def parse(*more: str) -> so.Options:
        return cli.parse("serve-openai", ["--model", "m", "--revision", "r", "--out", str(tmp_path), *CLASS, *more], environ={})

    def refusal(*more: str) -> str | None:
        try:
            so.preflight(parse(*more), which=lambda _: "/v/bin/ninja")
        except cli.UsageError as e:
            return str(e)
        return None

    (traced := tmp_path / "traced").mkdir()
    (traced / "build_summary.json").write_text("{}")
    for more in ((), ("--no-commit",)):
        why = refusal("--row-build", str(traced), *more)
        assert "no record of predict's in it" in why and "`verity-vllm predict row --row ROW --out DIR`" in why, more
    (row := tmp_path / "row").mkdir()
    assert refusal("--row-build", str(predicted.row(row))) is None
    rec = json.loads((row / FILE).read_text())
    (row / FILE).write_text(json.dumps(rec | {"schema": "verity-vllm/aot-comparison/v1"}))
    assert "'schema' is 'verity-vllm/aot-comparison/v1'" in refusal("--row-build", str(row))
    predicted.row(row, {"name": "other", "digest": "0" * 128})
    assert "binds compiler other 0000000000000000…, not this tree's" in refusal("--row-build", str(row))
    opts = parse("--row-build", str(predicted.row(row)))
    assert RW.programs_root_of(opts) == str(row.resolve())
    with pytest.raises(SystemExit):
        parse("--row-build", str(row), "--programs-root", str(traced))


def test_retain_exclude_takes_the_attention_interiors_only_under_the_rows_sha512_commit(tmp_path):
    """``--retain-exclude`` (default off, and $VERITY_RETAIN_EXCLUDE's value when set) names the attention interiors only, the
    values no reader of a sealed window opens; anything else, and a run with no rows-sha512 Commit, is refused before the model
    loads, and by the committer before it builds anything."""
    man = predicted.row(tmp_path)
    rows = ("--model", "m", "--revision", "r", "--row-build", str(man), "--out", str(tmp_path), *CLASS)

    def refusal(*more: str, environ: dict[str, str] | None = None) -> str | None:
        try:
            so.preflight(cli.parse("serve-openai", [*rows, *more], environ=environ or {}), which=lambda _: "/v/bin/ninja")
        except cli.UsageError as e:
            return str(e)
        return None

    assert cli.parse("serve-openai", list(rows), environ={}).retention.retain_exclude == ""
    assert cli.parse("serve-openai", list(rows), environ={"VERITY_RETAIN_EXCLUDE": "hidden_m1"}).retention.retain_exclude == "hidden_m1"
    for ok in ("hidden_m1", "hidden", "fa3_hidden_m1", "fa2_hidden_m1_stream,fa3_hidden_m1"):
        assert refusal("--retain-exclude", ok) is None, ok
    assert "['gemm_qkv'] aren't attention interiors" in refusal("--retain-exclude", "hidden_m1,gemm_qkv")
    assert "aren't attention interiors" in refusal(environ={"VERITY_RETAIN_EXCLUDE": "weights"})
    assert "needs the Commit (drop --no-commit)" in refusal("--retain-exclude", "hidden_m1", "--no-commit")
    with pytest.raises(cli.UsageError, match="aren't attention interiors"):
        ss.committer(cli.parse("serve-openai", [*rows, "--retain-exclude", "weights"], environ={}), llm=None)


# ---------------------------------------------------------------------------------------------------------------- stand-ins

class Runner:
    """Model Runner V2 as the committer reads it: ``execute_model`` runs a step's input batch, ``sample`` returns its sampled
    ids, and ``sampler.sampling_states.seeds`` holds each request's seed in its state slot."""

    def __init__(self) -> None:
        self.sampler = SimpleNamespace(sampling_states=SimpleNamespace(seeds=SimpleNamespace(gpu=torch.zeros(64, dtype=torch.int64))))

    def execute_model(self, sched: Any) -> None:
        pass

    def sample(self, ib: Any, sampled: list[int]) -> list[int]:
        return sampled


class Engine:
    """vLLM's ``LLMEngine`` as the loop drives it: each ``step`` is one forward over every live request (its whole prompt
    at its first step, else its last sampled token), whose sample is a function of its inputs; outputs are DELTA, one
    token each, under the engine id, while the runner sees vLLM's internal id ``<id>-<8 hex>``. Each request's seed goes to
    its state slot (``seed_override``: a seed other than the one admitted). With ``block``, a prefix cache: a request's first
    row starts after the longest whole-block prefix (at most its prompt but one) of the ids a finished request computed."""

    def __init__(self, runner: Runner, seed_override: int | None = None, block: int | None = None) -> None:
        self.runner, self.reqs, self.n, self.seed_override, self.block, self.computed = runner, {}, 0, seed_override, block, []

    def cached(self, prompt: list[int]) -> int:
        if not self.block:
            return 0
        common = max((next((k for k, (a, b) in enumerate(zip(c, prompt)) if a != b), min(len(c), len(prompt))) for c in self.computed),
                     default=0)
        return min(common, len(prompt) - 1) // self.block * self.block

    def add_request(self, request_id: str, prompt: dict, params: Any) -> None:
        self.n += 1
        slot = self.n % 64
        self.runner.sampler.sampling_states.seeds.gpu[slot] = params["seed"] if self.seed_override is None else self.seed_override
        ids = list(prompt["prompt_token_ids"])
        self.reqs[request_id] = {"internal": f"{request_id}-{self.n:08x}", "prompt": ids, "out": [],
                                 "max": params["max_tokens"], "slot": slot, "hit": self.cached(ids)}

    def abort_request(self, ids: list[str]) -> None:
        for i in ids:
            self.reqs.pop(i, None)

    def has_unfinished_requests(self) -> bool:
        return bool(self.reqs)

    def step(self) -> list[Any]:
        live = list(self.reqs.items())
        ids, qsl, pos, starts = [], [0], [], []
        for _, r in live:
            P = len(r["prompt"])
            rows, start = (r["prompt"][r["hit"]:], r["hit"]) if not r["out"] else (r["out"][-1:], P + len(r["out"]) - 1)
            ids += rows
            qsl.append(len(ids))
            pos += range(start, start + len(rows))
            starts.append(start)
        ib = SimpleNamespace(num_reqs=len(live), req_ids=[r["internal"] for _, r in live], query_start_loc_np=np.array(qsl),
                             idx_mapping=torch.tensor([r["slot"] for _, r in live], dtype=torch.int32), positions=torch.tensor(pos),
                             logits_indices=torch.tensor(qsl[1:]) - 1, num_computed_tokens_np=np.array(starts),
                             prefill_len_np=np.array([len(r["prompt"]) for _, r in live]))
        self.runner.execute_model(SimpleNamespace(ib=ib, ids=ids))
        sampled = [(sum(ids[qsl[i]:qsl[i + 1]]) + 31 * len(r["out"])) % 32000 for i, (_, r) in enumerate(live)]
        self.runner.sample(ib, sampled)
        outs = []
        for (eid, r), t in zip(live, sampled):
            r["out"].append(t)
            done = len(r["out"]) >= r["max"]
            outs.append(SimpleNamespace(request_id=eid, finished=done, prompt_token_ids=r["prompt"],
                                        outputs=[SimpleNamespace(token_ids=[t], text=f" w{t}", finish_reason="length" if done else None,
                                                                 stop_reason=None)]))
            if done:
                self.computed.append(r["prompt"] + r["out"][:-1])
                del self.reqs[eid]
        return outs


class Committer:
    """`NativeHostCommitter` as `CommitWindows` uses it: its patches of the runner begin a step at ``execute_model`` and
    commit the embedding's input ids there, and the sampled ids at ``sample``, where its sources bind the sample's inputs
    (`served_record.SamplerInputsSource`), all host-retained; ``flip`` changes one committed sampled id, at (step, row) of
    the first window that reaches that step."""

    def __init__(self, runner: Runner, flip: tuple[int, int] | None = None) -> None:
        self.runner, self.flip, self.sources, self.errors = runner, flip, [], []
        self.attach_source(SR.SamplerInputsSource(self))
        self.reset()

    def attach_source(self, src: Any) -> None:
        self.sources.append(src)

    def reset(self) -> None:
        self._layouts, self._step_index = {}, 0

    def _commit(self, step: int, name: str, values: list[int], dtype: str) -> None:
        raw = np.asarray(values, dtype=dtype).tobytes()
        self._layouts.setdefault(step, []).append(
            SimpleNamespace(name=name, dtype=dtype, nbytes=len(raw), host=memoryview(raw), dev_off=-1, stream_off=-1))

    def _acquire(self, name: str, t: Any, job: Any) -> None:
        self._commit(job.step, name, t.tolist(), "int64")

    def install(self) -> None:
        orig_exec, orig_sample = self.runner.execute_model, self.runner.sample

        def execute_model(sched: Any) -> Any:
            self._step_index += 1
            self._commit(self._step_index - 1, "model.embed_tokens/in", sched.ids, "int64")
            return orig_exec(sched)

        def sample(ib: Any, sampled: list[int]) -> Any:
            step, vals = self._step_index - 1, list(sampled)
            if self.flip and self.flip[0] == step:
                vals[self.flip[1]] += 1
                self.flip = None
            self._commit(step, SR.SAMPLED, vals, "int32")
            for s in self.sources:
                s.on_sample(ib, len(vals), SimpleNamespace(step=step))
            return orig_sample(ib, sampled)

        self.runner.execute_model, self.runner.sample = execute_model, sample

    def uninstall(self) -> None:
        del self.runner.execute_model, self.runner.sample

    def finalize(self) -> Any:
        steps = [SimpleNamespace(root=bytes([s + 1]) * 64, n_bytes=sum(m.nbytes for m in self._layouts[s])) for s in range(self._step_index)]
        return SimpleNamespace(run_root=b"\x01" * 64, steps=steps, extra={"errors": [], "errors_n": 0, "identity_check": {"ok": True}})


class Tokenizer:
    eos_token_id = 2

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return ([1] if add_special_tokens else []) + [100 + len(w) for w in text.split()]

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        return [f"t{i}" for i in ids]


class Serving:
    """The server over the stand-ins, its engine loop on a thread of its own, as `main` runs it; ``runner`` the model runner
    (a `Runner`, by default a fresh one)."""

    def __init__(self, out: Path, *, commit: bool = True, flip: tuple[int, int] | None = None, window_steps: int = 64,
                 idle_close_steps: int = 1, force_include_usage: bool = True, seed_override: int | None = None,
                 served: dict | None = None, marks: Any = None, block: int | None = None, protocol: Any = None,
                 runner: Runner | None = None,
                 no_slice: str | None = None) -> None:
        self.runner = runner if runner is not None else Runner()
        self.windows = sc.CommitWindows(Committer(self.runner, flip), out, run_id="t", window_steps=window_steps,
                                       idle_close_steps=idle_close_steps, eos_ids=[Tokenizer.eos_token_id],
                                       clock=lambda: 0.0, wall=lambda: 0.0, served=served, no_slice=no_slice, marks=marks) if commit else None
        self.loop = so.EngineLoop(Engine(self.runner, seed_override), self.windows)
        self.server = so.Server(proto=protocol or proto.PlainProtocol(force_include_usage), served_name="m", max_model_len=512,
                                tokenizer=Tokenizer(),
                                defaults={"temperature": 1.0}, submit=self.loop.submit, abort=self.loop.abort, clock=lambda: 7)
        self.http = so.HttpThread(self.server, "127.0.0.1", 0)
        self.loop.engine.block = block

    def __enter__(self) -> Serving:
        self.engine_thread = threading.Thread(target=self.loop.run, daemon=True)
        self.engine_thread.start()
        self.http.start()
        self.http.ready.wait()
        host, port = self.http.address
        self.url = f"http://{host}:{port}"
        return self

    def __exit__(self, *exc: Any) -> None:
        self.loop.stop()
        self.engine_thread.join()
        self.http.shutdown()

    def post(self, path: str, body: dict) -> tuple[int, bytes]:
        req = urllib.request.Request(self.url + path, json.dumps(body).encode(), {"content-type": "application/json"})
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    def send(self, request: bytes) -> bytes:
        """``request``'s bytes on a connection of its own, and every byte the server sends until it closes."""
        host, port = self.http.address
        with socket.create_connection((host, port)) as c:
            c.sendall(request)
            got = b""
            while chunk := c.recv(65536):
                got += chunk
        return got


def events(raw: bytes) -> list[str]:
    assert raw.endswith(proto.SSE_DONE)
    return [e[len("data: "):] for e in raw.decode().split("\n\n") if e]


# ---------------------------------------------------------------------------------------------------------------- serving

def test_stream_is_the_certifiers(tmp_path):
    with Serving(tmp_path, commit=False) as s:
        models = json.loads(urllib.request.urlopen(s.url + "/v1/models").read())
        assert [m["id"] for m in models["data"]] == ["m"]
        status, raw = s.post("/tokenize", {"model": "m", "prompt": "a bb ccc"})
        assert status == 200 and json.loads(raw)["tokens"] == [1, 101, 102, 103]
        status, raw = s.post("/v1/completions", CERTIFIER_BODY)
    assert status == 200
    ev = events(raw)
    assert ev[-1] == "[DONE]"
    chunks = [json.loads(e) for e in ev[:-1]]
    text = [c for c in chunks if c["choices"]]
    assert len(text) == 4 and text[-1]["choices"][0]["finish_reason"] == "length"
    assert all(c["choices"][0]["text"].startswith(" w") for c in text)
    assert chunks[-1]["choices"] == [] and chunks[-1]["usage"] == {"prompt_tokens": 3, "total_tokens": 7, "completion_tokens": 4}
    assert len({c["id"] for c in chunks}) == 1 and chunks[0]["id"].startswith("cmpl-")


def test_without_forced_usage_no_usage_chunk(tmp_path):
    with Serving(tmp_path, commit=False, force_include_usage=False) as s:
        _, raw = s.post("/v1/completions", CERTIFIER_BODY)
        _, raw_u = s.post("/v1/completions", dict(CERTIFIER_BODY, stream_options={"include_usage": True}))
    assert all(json.loads(e)["choices"] for e in events(raw)[:-1])
    assert json.loads(events(raw_u)[-2])["usage"]["completion_tokens"] == 4


def test_errors_and_whole_response(tmp_path):
    with Serving(tmp_path, commit=False) as s:
        status, raw = s.post("/v1/completions", dict(CERTIFIER_BODY, model="other"))
        assert status == 404 and json.loads(raw)["error"]["type"] == "NotFoundError"
        status, raw = s.post("/v1/completions", dict(CERTIFIER_BODY, prompt=[1] * 600))
        assert status == 400 and "maximum context length" in json.loads(raw)["error"]["message"]
        whole = {"model": "m", "prompt": "a bb", "max_tokens": 3, "return_token_ids": True}
        status, raw = s.post("/v1/completions", whole)          # stochastic at the default temperature, unseeded, no user
        err = json.loads(raw)["error"]
        assert status == 400 and err["param"] == "user" and err["message"] == UNSEEDED
        status, raw = s.post("/v1/completions", {**whole, "user": "u1"})
    body = json.loads(raw)
    assert status == 200 and body["usage"]["completion_tokens"] == 3 and body["choices"][0]["prompt_token_ids"] == [1, 101, 102]
    assert body["choices"][0]["text"] == "".join(f" w{t}" for t in body["choices"][0]["token_ids"])


def id_request(payload: int = idp.ID_PAYLOAD) -> bytes:
    """The network attester's id request in cells of P + 9 bytes (`id_form.id_request`, offset 0)."""
    return IDF.id_request(model="m", user="u", prompt=[128000, 791, 4062], max_tokens=2, frame_bytes=payload + HEADER.size,
                        offset=0)


def shims_request(port: int) -> bytes:
    """An id request as a shim in front of the endpoint sends it straight there: its fields, the user forwarded and
    ``return_token_ids`` added, compact, in a POST of the shim's own head with a release."""
    body = json.loads(id_request().partition(b"\r\n\r\n")[2])
    name = body.pop("user")
    raw = json.dumps(body | {"user": name} | {"return_token_ids": True}, separators=(",", ":")).encode()
    return (b"POST /v1/completions HTTP/1.1\r\nhost: 127.0.0.1:%d\r\ncontent-type: application/json\r\n" % port
            + REL.release_head(0, b"run") + b"content-length: %d\r\nconnection: close\r\n\r\n" % len(raw) + raw)


def dechunked(raw: bytes) -> tuple[bytes, bytes]:
    """An HTTP response's head and its chunked body's bytes."""
    head, _, rest = raw.partition(b"\r\n\r\n")
    body = b""
    while (size := int(rest[:rest.index(b"\r\n")], 16)):
        start = rest.index(b"\r\n") + 2
        body, rest = body + rest[start:start + size], rest[start + size + 2:]
    return head, body


def test_ids_answers_in_id_form_exactly_the_network_attesters_id_requests():
    """`IdsProtocol.of`: itself for an id request in its P + 9-byte cells, with or without the network attester's release
    headers (`release.with_release`: the release, the run and, as the network attester sends it, the release's bucket); its
    base for anything else, the shim's rebuilt POST, an id request in other cells, or bytes that aren't a request."""
    p = idp.IdsProtocol(payload=idp.ID_PAYLOAD, base=proto.PlainProtocol())
    assert p.of(id_request()) is p and p.of(REL.with_release(id_request(), 3, b"run")) is p
    assert p.of(REL.with_release(id_request(), 3, b"run", 7)) is p
    assert p.of(shims_request(18097)) is p.base and p.of(id_request(140)) is p.base
    assert p.of(b"") is p.base and p.of(id_request()[:-1]) is p.base
    assert proto.PlainProtocol().of(id_request()).name == "plain"


def test_under_ids_the_network_attesters_id_request_streams_raw_id_events_then_done(tmp_path):
    """``--protocol ids`` on the network attester's own id request (`id_form.id_request` in its P + 9-byte cells, offset 0, with the
    release headers it adds) with the usage forced: the server sends no HTTP head, no chunking and no usage,
    each sampled id one event of P bytes, then ``data: [DONE]``, every byte as `TWO_IDS_AT_140` at P = 140. At the
    scan's P = 503 every P bytes are one id event, the cells the network attester makes of them, and the whole is what
    network_attester_serve's id-form parser (`parse_id_response`) takes: `io_tie.id_event`s, then `io_tie.TRAILER`. A whole
    response under ids is still the JSON one."""
    for payload in (140, idp.ID_PAYLOAD):
        ids = idp.IdsProtocol(payload=payload, base=proto.PlainProtocol(True))
        with Serving(tmp_path / str(payload), commit=False, protocol=ids) as s:
            raw = s.send(REL.with_release(id_request(payload), 0, b"run", 5))
            assert s.send(id_request(payload)) == raw
            status, whole = s.post("/v1/completions", dict(CERTIFIER_BODY, stream=False, max_tokens=2))
        assert raw == b"".join(IT.id_event(t, payload) for t in (4853, 4884)) + IT.TRAILER
        if payload == 140:
            assert raw == TWO_IDS_AT_140
        else:
            cells = [raw[k:k + payload] for k in range(0, len(raw), payload)]
            assert [len(c) for c in cells] == [payload, payload, len(IT.TRAILER)]
            assert [int(c[len(IT.ID_EVENT_HEAD):len(IT.ID_EVENT_HEAD) + IT.ID_DIGITS]) for c in cells[:2]] == [4853, 4884]
        assert status == 200 and json.loads(whole)["usage"]["completion_tokens"] == 2


class Written:
    """A stream writer that keeps what the server writes, and what it had written when it closed."""

    def __init__(self) -> None:
        self.raw = b""
        self.at_close: bytes | None = None

    def write(self, data: bytes) -> None:
        self.raw += data

    async def drain(self) -> None:
        pass

    def close(self) -> None:
        self.at_close = self.raw

    async def wait_closed(self) -> None:
        pass


def failed_stream(protocol: Any, error: str) -> tuple[bytes, so.Server]:
    """What `Server.handle` writes before it closes the connection, for the network attester's id request (in cells of
    140 + 9 bytes) whose engine sends one token, then fails with ``error``."""
    def submit(adm: Admission) -> None:
        adm.deliver(Delta([4853], " w"))
        adm.deliver(Delta([], "", error=error))
    server = so.Server(proto=protocol, served_name="m", max_model_len=512, tokenizer=Tokenizer(), defaults={"temperature": 1.0},
                       submit=submit, abort=lambda _: None, clock=lambda: 7)
    w = Written()

    async def serve() -> None:
        reader = asyncio.StreamReader()
        reader.feed_data(id_request(140))
        reader.feed_eof()
        await server.handle(reader, w)
    asyncio.run(serve())
    assert w.at_close == w.raw
    return w.raw, server


def test_under_ids_a_failed_stream_stops_unterminated():
    """``--protocol ids``: a stream the engine fails mid-way sends its ids so far and the connection closes, without
    `io_tie.TRAILER` or any text, the same bytes whatever the error says: the network attester then sees an unterminated
    stream and fails it, where an END before the stop rule's position would read as a valid end. The reason is in the
    server's record. Under vLLM's framing (``--protocol vllm``, here its twin `PlainProtocol`) the error event is still
    sent before ``data: [DONE]``."""
    ids = idp.IdsProtocol(payload=140, base=proto.PlainProtocol(True))
    raw, server = failed_stream(ids, "RuntimeError: the engine broke")
    assert raw == IT.id_event(4853, 140) == failed_stream(ids, "the endpoint is stopping: SIGTERM")[0]
    assert IT.TRAILER not in raw
    assert server.stream_errors["n"] == 1
    assert server.stream_errors["first"][0] | {"http_id": None, "engine_id": None} == {
        "http_id": None, "engine_id": None, "protocol": "ids", "error": "RuntimeError: the engine broke"}

    raw, server = failed_stream(proto.PlainProtocol(True), "RuntimeError: the engine broke")
    head, body = dechunked(raw)
    assert head.startswith(b"HTTP/1.1 200 OK\r\n")
    ev = events(body)
    assert json.loads(ev[0])["choices"][0]["text"] == " w"
    assert json.loads(ev[1]) == {"error": {"message": "RuntimeError: the engine broke", "type": "InternalServerError", "param": None,
                                           "code": 500}}
    assert json.loads(ev[2])["usage"]["completion_tokens"] == 1 and ev[3] == "[DONE]" and len(ev) == 4
    assert server.stream_errors["n"] == 1 and server.stream_errors["first"][0]["protocol"] == "plain"


def test_under_ids_the_network_attesters_clients_get_vllms_http_and_json(tmp_path):
    """The same endpoint under ``--protocol ids`` for the network attester (a shim straight to the
    endpoint): ``/v1/models`` and ``/tokenize`` as ever, its shim's streamed POST (the id request's fields with
    ``return_token_ids``) an HTTP response, chunked, of vLLM's JSON chunks carrying the token ids, and its probe's
    (urllib) the same."""
    ids = idp.IdsProtocol(payload=idp.ID_PAYLOAD, base=proto.PlainProtocol(True))
    with Serving(tmp_path, commit=False, protocol=ids) as s:
        assert [m["id"] for m in json.loads(urllib.request.urlopen(s.url + "/v1/models").read())["data"]] == ["m"]  # noqa: S310 (the test's own 127.0.0.1 endpoint)
        assert json.loads(s.post("/tokenize", {"model": "m", "prompt": "a bb ccc"})[1])["tokens"] == [1, 101, 102, 103]
        head, body = dechunked(s.send(shims_request(s.http.address[1])))
        status, probed = s.post("/v1/completions", dict(CERTIFIER_BODY, max_tokens=2, return_token_ids=True))
    assert head.startswith(b"HTTP/1.1 200 OK\r\n") and b"transfer-encoding: chunked" in head
    for raw in (body, probed):
        chunks = [json.loads(e) for e in events(raw)[:-1]]
        assert [t for c in chunks for ch in c["choices"] for t in ch["token_ids"]] == [4853, 4884]
        assert chunks[-1]["usage"]["completion_tokens"] == 2
    assert status == 200


def records(out: Path, name: str) -> list[dict]:
    return [json.loads(line) for line in (out / name).read_text().splitlines()]


def serve_concurrently(s: Serving, bodies: list[dict]) -> list[bytes]:
    got: list[Any] = [None] * len(bodies)

    def one(i: int) -> None:
        got[i] = s.post("/v1/completions", bodies[i])[1]

    threads = [threading.Thread(target=one, args=(i,)) for i in range(len(bodies))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return got


@pytest.mark.parametrize("window_steps", [64, 2])
def test_commit_record_maps_and_checks_every_request(tmp_path, window_steps):
    bodies = [dict(CERTIFIER_BODY, prompt=[128000, 10 + i, 20 + i], max_tokens=3 + i, min_tokens=3 + i) for i in range(4)]
    bodies.append({"model": "m", "prompt": "x yy zzz", "max_tokens": 5, "stream": True, "ignore_eos": True, "temperature": 0})
    with Serving(tmp_path, window_steps=window_steps) as s:
        raws = serve_concurrently(s, bodies)
    reqs = {r["http_id"]: r for r in records(tmp_path, "requests.jsonl")}
    assert len(reqs) == len(bodies)
    for body, raw in zip(bodies, raws):
        chunks = [json.loads(e) for e in events(raw)[:-1]]
        rec = reqs[chunks[0]["id"]]
        assert rec["engine_id"] == rec["http_id"] + "-0"
        assert len(rec["runner_ids"]) == 1 and rec["runner_ids"][0].startswith(rec["engine_id"] + "-")
        prompt = body["prompt"] if isinstance(body["prompt"], list) else Tokenizer().encode(body["prompt"])
        assert rec["prompt_ids"] == prompt
        streamed_text = "".join(c["choices"][0]["text"] for c in chunks if c["choices"])
        assert streamed_text == "".join(f" w{t}" for t in rec["streamed_ids"]) and len(rec["streamed_ids"]) == body["max_tokens"]
        assert rec["check"]["passed"], rec["check"]
        assert len(rec["rows"]) == body["max_tokens"] and rec["rows"][0][3] - rec["rows"][0][2] == len(prompt)
        assert rec["finish"] == {"reason": "length", "stop_reason": None} and rec["committed_seeds"] == [DEFAULT_SEED]
    wins = records(tmp_path, "windows.jsonl")
    assert all(w["passed"] for w in wins)
    assert {e for w in wins for e in w["requests"]} == {r["engine_id"] for r in reqs.values()}
    assert all(w["ids_name"] == "model.embed_tokens/in" for w in wins if not w.get("empty"))
    trace = records(tmp_path, "step_trace.jsonl")
    assert [(t["window"], t["step_root"]) for t in trace] == [(w["window"], r) for w in wins for r in w.get("step_roots", [])]
    assert all(t["rows"] and t["t_end"] is not None for t in trace)
    if window_steps == 2:
        assert len([w for w in wins if not w.get("empty")]) > 1 and any(len(r["windows"]) > 1 for r in reqs.values())
    assert s.windows.summary()["passed"]


def test_a_later_turn_read_from_the_prefix_cache_is_checked_against_the_turns_that_committed_it(tmp_path):
    def turn(s: Serving, prompt: list[int]) -> list[int]:
        body = dict(CERTIFIER_BODY, prompt=prompt, max_tokens=3, min_tokens=3, stream=False, return_token_ids=True)
        return prompt + json.loads(s.post("/v1/completions", body)[1])["choices"][0]["token_ids"]

    with Serving(tmp_path, block=4) as s:
        turn(s, turn(s, turn(s, [128000] + list(range(10, 19))) + [40, 41]) + [50])
    a, b, c = records(tmp_path, "requests.jsonl")
    assert a["check"]["passed"] and a["check"]["cache_hit"] == 0
    assert b["check"]["passed"] and b["check"]["cache_hit"] == 12 and b["check"]["prefix_spans"] == [[a["engine_id"], 0, 12]], b["check"]
    assert c["check"]["passed"] and c["check"]["cache_hit"] == 16, c["check"]
    assert c["check"]["prefix_spans"] == [[a["engine_id"], 0, 12], [b["engine_id"], 12, 16]]
    got = s.windows.summary()
    assert got["passed"] and (got["cache_hits"], got["cached_positions"]) == (2, 28), got


def test_each_request_records_when_it_was_received_submitted_admitted_and_first_streamed(tmp_path):
    """The wall-clock stamps that tell late bytes (``received``) from a hold before the engine (``submitted``,
    ``admitted``), on one clock the server, the engine loop and the windows share."""
    ticks, lock = iter(range(1, 1_000_000)), threading.Lock()

    def clock() -> float:
        with lock:
            return float(next(ticks))

    s = Serving(tmp_path)
    s.server.clock = s.loop.clock = s.windows.wall = clock
    with s:
        assert s.post("/v1/completions", dict(CERTIFIER_BODY, prompt=[1, 2, 3]))[0] == 200
    (rec,) = records(tmp_path, "requests.jsonl")
    order = ["head", "received", "submitted", "admitted", "first_token"]
    assert set(rec["times"]) == set(order), rec["times"]
    stamps = [rec["times"][k] for k in order]
    assert stamps == sorted(stamps) and len(set(stamps)) == len(stamps), rec["times"]


@pytest.mark.parametrize("idle_close_steps, windows", [(1, 3), (100, 1)])
def test_a_window_closes_at_idle_once_it_holds_idle_close_steps(tmp_path, idle_close_steps, windows):
    with Serving(tmp_path, idle_close_steps=idle_close_steps) as s:
        for i in range(3):
            assert s.post("/v1/completions", dict(CERTIFIER_BODY, prompt=[1, 2 + i]))[0] == 200
    wins = [w for w in records(tmp_path, "windows.jsonl") if not w.get("empty")]
    assert len(wins) == windows and all(w["passed"] and w["seconds"] == {"open": 0.0, "close": 0.0} for w in wins)
    assert s.windows.summary()["passed"] and s.windows.summary()["requests_checked"] == 3


class LoopSpy:
    """`CommitWindows` as the engine loop drives it, recording the order requests reach the engine and each step's live ones."""

    is_open = False

    def __init__(self) -> None:
        self.admitted_order: list[str] = []
        self.live_at_steps: list[list[str]] = []

    def admitted(self, adm: Any) -> None:
        self.admitted_order.append(adm.engine_id)

    def before_step(self, live: Any = ()) -> None:
        self.live_at_steps.append(sorted(live))

    def streamed(self, *_a: Any) -> None:
        pass

    def aborted(self, *_a: Any) -> None:
        pass

    def idle(self) -> None:
        pass

    def stepped(self) -> None:
        pass


def test_window_requests_holds_the_engine_to_its_cap_and_serves_the_rest_in_admission_order():
    spy, got = LoopSpy(), {}
    loop = so.EngineLoop(Engine(Runner()), spy, cap=2)
    eids, lengths = [f"cmpl-{i}-0" for i in range(5)], [3, 1, 4, 2, 2]
    for i, (eid, n) in enumerate(zip(eids, lengths)):
        loop.submit(Admission(f"cmpl-{i}", eid, [1, 2 + i], {"max_tokens": n, "seed": 0},
                              lambda d, e=eid: got.setdefault(e, []).append(d), {}))
    loop.abort(eids[4])                                  # held, so it never reaches the engine
    loop.drain("done")
    loop.run()
    assert spy.admitted_order == eids[:4], "held requests go in in admission order, the aborted one never"
    assert max(len(live) for live in spy.live_at_steps) == 2 and loop.held == collections.deque()
    assert {e: sum(len(d.token_ids) for d in ds) for e, ds in got.items()} == dict(zip(eids[:4], lengths[:4]))
    assert all(ds[-1].finished and ds[-1].error is None for ds in got.values())


def test_a_window_closes_before_a_step_that_would_bring_in_more_than_window_requests(tmp_path):
    com = SimpleNamespace(_step_index=0, reset=lambda: None, install=lambda: None)
    w = sc.CommitWindows(com, tmp_path, run_id="t", window_steps=64, request_cap=2)
    closed: list[list[str]] = []

    def close() -> None:
        closed.append(sorted(w.in_window))
        w.is_open = False

    w.close = close
    for live in (["a"], ["a", "b"], ["b"], ["b", "c"], ["c"], ["c", "d"], ["d", "e"]):
        w.before_step(live)
        com._step_index += 1
    close()
    assert closed == [["a", "b"], ["b", "c"], ["c", "d"], ["d", "e"]], "each window at most 2, a running request carried on"
    unbounded = sc.CommitWindows(com, tmp_path, run_id="t", window_steps=64)
    for live in (["a"], ["a", "b"], ["b", "c"]):
        unbounded.before_step(live)
    assert sorted(unbounded.in_window) == ["a", "b", "c"], "without the cap nothing closes on a third request"


def test_check_fails_on_a_committed_id_that_was_not_served(tmp_path):
    with Serving(tmp_path, flip=(1, 0)) as s:
        serve_concurrently(s, [CERTIFIER_BODY, dict(CERTIFIER_BODY, prompt=[5, 6])])
    failed = [r["check"] for r in records(tmp_path, "requests.jsonl") if not r["check"]["passed"]]
    assert len(failed) == 1 and any(p.startswith("samples: 1 position(s) differ") for p in failed[0]["problems"]), failed
    assert not s.windows.summary()["passed"]


HOT = dict(CERTIFIER_BODY, temperature=0.8, user="u-hot")


def test_a_seedless_greedy_request_commits_the_default_a_stochastic_one_its_derived_seed_and_a_seeded_one_its_own(tmp_path):
    """The derived seed is the one `engine.served_seed.derived` makes of the coin the request's window names and its user,
    never `DEFAULT_SEED` or one of the engine's own."""
    with Serving(tmp_path) as s:
        serve_concurrently(s, [CERTIFIER_BODY, dict(CERTIFIER_BODY, prompt=[5, 6], seed=1234), dict(HOT, prompt=[7, 8])])
    by_rule = {r["ingress"]["seed_rule"]: r for r in records(tmp_path, "requests.jsonl")}
    assert by_rule["default"]["ingress"]["seed"] == DEFAULT_SEED and by_rule["default"]["committed_seeds"] == [DEFAULT_SEED]
    assert "seed" not in by_rule["default"]["ingress"]["brought"] and "seed" not in by_rule["derived"]["ingress"]["brought"]
    assert by_rule["request"]["ingress"]["seed"] == 1234 and by_rule["request"]["committed_seeds"] == [1234]
    (w,) = [w for w in records(tmp_path, "windows.jsonl") if w["window"] in by_rule["derived"]["windows"]]
    assert w["seed_coin"]["source"] == "in-process" and len(bytes.fromhex(w["seed_coin"]["coin"])) == 64
    want = derived(bytes.fromhex(w["seed_coin"]["coin"]), "u-hot")
    assert by_rule["derived"]["ingress"]["seed"] == by_rule["derived"]["ingress"]["params"]["seed"] == want != DEFAULT_SEED
    assert by_rule["derived"]["committed_seeds"] == [want]
    assert s.windows is not None
    assert all(r["check"]["passed"] for r in by_rule.values()) and s.windows.summary()["passed"]


def test_each_window_opens_and_closes_as_an_execution_phase_and_its_root_follows_its_close(tmp_path):
    """Each Commit window is an execution phase on the exchange's ``steps``: `PhaseOpened` before any of its values is
    committed, `PhaseClosed` with the committer's Program digest before the next opens, then `PhaseCommitted` with its
    finalize's run root (empty for a window that committed no step)."""
    from verity_vllm import messages

    from verity import hooks as H

    messages.close()
    heard: list = []
    off = messages.current().subscribe("test", "steps", heard.append)
    try:
        with Serving(tmp_path, window_steps=2) as s:
            assert s.windows is not None
            s.windows.com.program_digest = b"\x07" * 64
            assert s.post("/v1/completions", dict(HOT, max_tokens=5, min_tokens=5))[0] == 200
    finally:
        off()
        messages.close()
    phases = [e for e in heard if isinstance(e, H.PhaseOpened | H.PhaseClosed | H.PhaseCommitted)]
    lines = {w["window"]: w for w in records(tmp_path, "windows.jsonl")}
    closed = [e.phase for e in phases if isinstance(e, H.PhaseCommitted)]
    assert closed == sorted(lines) and len(closed) >= 3
    for k in closed:
        mine = [e for e in phases if e.phase == k]
        assert [type(e) for e in mine] == [H.PhaseOpened, H.PhaseClosed, H.PhaseCommitted]
        assert mine[1].program == b"\x07" * 64
        assert mine[2].root == (b"" if lines[k].get("empty") else bytes.fromhex(lines[k]["run_root"]))
    opened = [i for i, e in enumerate(phases) if isinstance(e, H.PhaseOpened)]
    assert all(isinstance(phases[i - 1], H.PhaseClosed | H.PhaseCommitted) for i in opened[1:])


def test_each_busy_period_flips_a_fresh_seed_coin_that_every_window_cut_from_it_keeps(tmp_path, monkeypatch):
    """One user's two requests, each into an idle engine, are seeded under two coins, so differently; the windows
    ``--window-steps`` cuts from a request's run keep the coin of the one before them, so every window holding one of its
    rows names the coin it was seeded under."""
    flips = iter(range(1, 100))
    monkeypatch.setattr(served_seed, "in_process", lambda: (next(flips).to_bytes(64, "big"), "test"))
    with Serving(tmp_path, window_steps=2) as s:
        for _ in range(2):
            assert s.post("/v1/completions", dict(HOT, max_tokens=5, min_tokens=5))[0] == 200
    coin = {w["window"]: w["seed_coin"] for w in records(tmp_path, "windows.jsonl") if not w.get("empty")}
    a, b = records(tmp_path, "requests.jsonl")
    for r, index in ((a, 0), (b, 1)):
        want = derived((index + 1).to_bytes(64, "big"), "u-hot")
        assert len(r["windows"]) == 3 and {coin[k]["index"] for k in r["windows"]} == {index}, (r["windows"], coin)
        assert (r["ingress"]["seed_rule"], r["ingress"]["seed"], r["committed_seeds"]) == ("derived", want, [want])
        assert r["check"]["passed"], r["check"]
    assert a["ingress"]["seed"] != b["ingress"]["seed"]


def test_a_committed_seed_other_than_the_one_admitted_fails(tmp_path):
    """The engine sampling under a seed of its own (vLLM's, from ``np.random``) rather than the default or the derived one fails the
    request's check, naming the seed it committed."""
    for i, body in enumerate((CERTIFIER_BODY, HOT)):
        (tmp_path / str(i)).mkdir()
        with Serving(tmp_path / str(i), seed_override=7) as s:
            s.post("/v1/completions", body)
        (rec,) = records(tmp_path / str(i), "requests.jsonl")
        assert rec["ingress"]["seed"] != 7 and not rec["check"]["passed"]
        assert any(p.startswith("seeds: committed [7]") for p in rec["check"]["problems"]), rec["check"]
        assert not s.windows.summary()["passed"]


def test_the_ingress_record_holds_the_sampling_the_request_brought(tmp_path):
    body = dict(CERTIFIER_BODY, temperature=0.7, top_k=50, ignore_eos=False, stop=["."], user="u1")
    with Serving(tmp_path) as s:
        assert s.post("/v1/completions", body)[0] == 200
    (rec,) = records(tmp_path, "requests.jsonl")
    ing = rec["ingress"]
    assert ing["brought"] == {k: body[k] for k in ("temperature", "top_k", "max_tokens", "min_tokens", "ignore_eos", "stop")}
    assert (ing["params"]["temperature"], ing["params"]["top_k"], ing["params"]["top_p"], ing["seed_rule"]) == (0.7, 50, 1.0, "derived")
    assert rec["check"]["passed"], rec["check"]


@pytest.mark.parametrize("top_p", [0.9, 0.5])
def test_top_p_below_one_is_refused_naming_the_gap(tmp_path, top_p):
    with Serving(tmp_path) as s:
        status, raw = s.post("/v1/completions", dict(CERTIFIER_BODY, top_p=top_p))
        ok, _ = s.post("/v1/completions", dict(CERTIFIER_BODY, top_p=1))
    err = json.loads(raw)["error"]
    assert status == 400 and err["param"] == "top_p" and "split count" in err["message"] and f"top_p={top_p}" in err["message"]
    assert "split count" in err["message"] and ok == 200
    assert len(records(tmp_path, "requests.jsonl")) == 1          # the refused request never reached the engine


# ---------------------------------------------------------------------------------------------------------------- served rows

CLASS = ("--window-class", "8,256,256")
ENGINE = {"max_num_seqs": 8, "max_num_batched_tokens": 2048, "max_model_len": 512, "num_gpu_blocks": 64, "block_size": 16}


def served_statics(**size_class: int) -> dict:
    return sc.served_statics(ENGINE, {**dict.fromkeys(sc.SERVED_CLASS, 1), "R": 8, "P": 3, "IW": 6, **size_class})


def private(out: Path, w: int) -> dict:
    return json.loads((out / "served_rows" / f"w{w}.json").read_text())


def recommit(statics: dict, by_step: dict, ids: dict, steps: int, run_root: str, priv: dict):
    return sc.commit_served(statics, by_step, ids, steps, bytes.fromhex(run_root), salts=[bytes.fromhex(s) for s in priv["salts"]])


def served_run(out: Path, statics: dict, marks: Any = None,
               no_slice: str | None = None) -> tuple[list[dict], list[dict], list[dict]]:
    bodies = [dict(CERTIFIER_BODY, prompt=[128000, 10 + i, 20 + i], max_tokens=3 + i, min_tokens=3 + i) for i in range(4)]
    with Serving(out, window_steps=4, served=statics, marks=marks, no_slice=no_slice) as s:
        serve_concurrently(s, bodies)
        assert s.post("/v1/completions", dict(CERTIFIER_BODY, prompt=[1, 2, 3, 4]))[0] == 200
    return records(out, "windows.jsonl"), records(out, "requests.jsonl"), records(out, "step_trace.jsonl")


def test_each_window_commits_the_rows_it_ran_at_its_close_under_its_run_root(tmp_path):
    """At each close, before the close is announced (and so before anything can sample over the window), its windows.jsonl
    line holds the public record of the rows it ran, bound to its run root: exactly step_trace.jsonl's rows under the
    requests' arrival ids, as `served_rows.register` commits them, each slice window's registered row the slice's ``srv``
    row, its b‖c a leaf of the published root. The record holds no row or salt."""
    statics = served_statics()
    closed: list[dict] = []

    def marks(w: int, event: str) -> None:
        if event == "close":
            line = records(tmp_path, "windows.jsonl")[-1]
            assert line["window"] == w
            closed.append(line)

    wins, reqs, trace = served_run(tmp_path, statics, marks)
    full = [w for w in wins if not w.get("empty")]
    assert len(full) > 1 and all(w["passed"] for w in wins) and [w["window"] for w in closed] == [w["window"] for w in wins]
    assert all("served_rows" in w for w in closed if not w.get("empty"))
    assert sorted(r["arrival"] for r in reqs) == list(range(len(reqs)))
    arrival = {rid: r["arrival"] for r in reqs for rid in r["runner_ids"]}
    S = SimpleNamespace(**statics)
    for w in full:
        rec, priv = w["served_rows"], private(tmp_path, w["window"])
        assert rec["binding"] == SRW.binding(bytes.fromhex(w["run_root"])).hex() and rec["statics"] == statics
        assert rec["slice"] == sc.SERVED_SLICE == "CompileSlice_v7"
        assert rec["count"] == -(-w["steps"] // S.P)
        by_step = {t["step"]: [tuple(r) for r in t["rows"]] for t in trace if t["window"] == w["window"]}
        ids = {rid: arrival[rid] for rows in by_step.values() for rid, *_ in rows}
        assert priv["ids"] == ids
        served, session = recommit(statics, by_step, ids, w["steps"], w["run_root"], priv)
        assert {k: v for k, v in rec.items() if k not in ("statics", "slice")} == served.record()
        for k, win in enumerate(session):
            assert served.registration.rows[k] == SRW._row(CS.srv_row(S, win))[0]
            assert SRW.leaf_ok(rec, bytes.fromhex(w["run_root"]), k, served.bc(k), served.registration.open(k).path)
        text = json.dumps(w)
        assert not any(s in text for s in priv["salts"])


def test_a_window_the_tick_admitted_names_no_slice_and_says_why(tmp_path):
    """No compile slice replays the certified tick's admission. So under order ``tick`` (`serve_openai.no_slice`) each
    window's served rows record has a null ``slice`` and says why in ``no_slice``, and serve.json says it once
    (`serve_openai.no_slice_record`). Its rows are committed as under any other admission, where the record is, byte
    for byte, the commitment's with the statics and `SERVED_SLICE`, and serve.json has no field more."""
    def opts(order: str | None = None) -> so.Options:
        more = ["--protocols-config", json.dumps({so.M.providing("admission").name: {"order": order}})] if order else []
        return cli.parse("serve-openai", ["--model", "m", "--revision", "r", *more], environ={})

    why = so.no_slice(opts("tick"))
    assert why == sc.NO_TICK_SLICE and sc.SERVED_SLICE in why
    assert [so.no_slice(o) for o in (opts(), opts("arrival"), opts("release-order"))] == [None] * 3
    statics = served_statics()
    for name, no_slice, named in (("named", None, {"slice": "CompileSlice_v7"}), ("tick", why, {"slice": None, "no_slice": why})):
        (out := tmp_path / name).mkdir()
        wins, reqs, trace = served_run(out, statics, no_slice=no_slice)
        arrival = {rid: r["arrival"] for r in reqs for rid in r["runner_ids"]}
        full = [w for w in wins if not w.get("empty")]
        assert len(full) > 1 and all(w["passed"] for w in wins)
        for w in full:
            by_step = {t["step"]: [tuple(r) for r in t["rows"]] for t in trace if t["window"] == w["window"]}
            ids = {rid: arrival[rid] for rows in by_step.values() for rid, *_ in rows}
            served, _ = recommit(statics, by_step, ids, w["steps"], w["run_root"], private(out, w["window"]))
            assert json.dumps(w["served_rows"]) == json.dumps({**served.record(), "statics": statics, **named})
    com = SimpleNamespace(_step_index=0, reset=lambda: None, install=lambda: None)
    ticked = sc.CommitWindows(com, tmp_path, run_id="t", window_steps=4, served=statics, no_slice=why)
    assert so.no_slice_record(ticked) == {"served_rows_no_slice": why}
    assert so.no_slice_record(sc.CommitWindows(com, tmp_path, run_id="t", window_steps=4, served=statics)) == {}
    assert so.no_slice_record(None) == {}


def test_rows_it_cant_commit_fail_their_window_by_name(tmp_path):
    """An arrival id wider than the class's IW can't be packed: the window that holds it fails, named, and the run fails."""
    wins, _, _ = served_run(tmp_path, served_statics(IW=1))
    bad = [w for w in wins if "error" in w.get("served_rows", {})]
    assert bad and all(not w["passed"] and "doesn't fit its 1 bits" in w["served_rows"]["error"] for w in bad)


def test_the_served_statics_refuse_an_output_length_past_a_length_slot():
    """`SERVED_SLICE` charges each output length in a 32-bit slot (`charge_chain.check_length_slots`): an engine whose
    max_model_len needs more is refused at start, as its windows' proofs would refuse it."""
    with pytest.raises(ValueError, match="wider than a length slot"):
        sc.served_statics({**ENGINE, "max_model_len": 2**33}, {**dict.fromkeys(sc.SERVED_CLASS, 1), "R": 8, "P": 3, "IW": 6})
    assert sc.served_statics({**ENGINE, "max_model_len": 2**32 - 1}, {**dict.fromkeys(sc.SERVED_CLASS, 1), "R": 8, "P": 3,
                                                                       "IW": 6})["L"] == 2**32 - 1


def test_a_serve_launched_with_the_context_limit_left_to_vllm_gets_its_served_statics():
    """What a committing serve hands the binding at start, the step trace's config of its scheduler, for a launch at
    ``--max-model-len -1``: ``max_model_len_auto`` beside the limit vLLM fitted. It binds, and to the statics of a
    launch that stated the fitted limit."""
    class Scheduler(SimpleNamespace):
        pass

    def config(launch: int) -> dict:
        return scheduler_config(Scheduler(
            scheduler_config=SimpleNamespace(max_num_batched_tokens=2048, max_num_seqs=8, enable_chunked_prefill=True,
                                             long_prefill_token_threshold=0, max_num_partial_prefills=1, policy="fcfs",
                                             async_scheduling=False),
            cache_config=SimpleNamespace(block_size=16, enable_prefix_caching=True, num_gpu_blocks=64, cache_dtype="auto"),
            max_model_len=1008, vllm_config=SimpleNamespace(speculative_config=None, model_config=SimpleNamespace(
                max_model_len=1008, original_max_model_len=launch))))

    size_class = {**dict.fromkeys(sc.SERVED_CLASS, 1), "R": 8, "P": 3, "IW": 6}
    auto, stated = config(-1), config(1008)
    assert auto == {**stated, "max_model_len_auto": True}
    assert sc.served_statics(auto, size_class) == sc.served_statics(stated, size_class)
    assert sc.served_statics(auto, size_class)["L"] == 1008


def test_the_served_class_defaults_to_the_engines_and_refuses_too_few_rows():
    def opts(*more: str) -> so.Options:
        return cli.parse("serve-openai", ["--model", "m", "--revision", "r", "--max-num-seqs", "8", "--window-steps", "16", *more],
                         environ={})

    assert so.served_class(opts()) == {**dict.fromkeys(sc.SERVED_CLASS, 1), "R": 8, "P": 16, "IW": 16}
    assert so.served_class(opts("--served-rows-class", '{"P": 7, "IW": 10}'))["P"] == 7
    with pytest.raises(cli.UsageError, match="a JSON object of"):
        so.served_class(opts("--served-rows-class", '{"X": 1}'))
    with pytest.raises(cli.UsageError, match="under --max-num-seqs 8"):
        so.preflight(opts("--served-rows-class", '{"R": 4}'), which=lambda _: "/v/bin/ninja")
