"""The arm behind the network attester (`serve_tax.certified`): its data, its schedule, each side's commands, what
ends the server's side, and the client's side from the network attester's start to its record, with stand-ins for the
processes it starts."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import serve_tax as S

ARM = "tick-certifier"


def test_the_schedule_has_a_lane_and_a_queue_place_for_each_request_in_flight():
    cells = S.certifier_cells(None, {"chat": (48, 96)})
    assert cells == {**S.CELLS, "lanes": 96, "queue": 96}
    assert S.ceiling(cells) == 384.0 and S.cell_payload(cells) == 4096 - 9
    assert S.certifier_cells("delay=20, lanes=128,max_tokens_cap=256", {"chat": (96,)}) == {
        **S.CELLS, "delay": 20, "lanes": 128, "queue": 96, "max_tokens_cap": 256}
    for text, why in (("queue=64", "a queue of 64 under the rung 96"), ("tokens=256", "NAME=N, NAME one of cell_bytes"),
                      ("slots=two", "NAME=N"), ("max_tokens_cap=4096", "max_tokens_cap is a u32 from 1 to"),
                      ("cell_bytes=8", "a cell holds its")):
        with pytest.raises(SystemExit, match=why):
            S.certifier_cells(text, {"chat": (96,)})
    assert S.certified_loads(ARM, "chat=96") == {"chat": (96,)}
    for text, why in (("long", "not long"), ("chat=96,long", "not long"), ("prefix", "not prefix"), (None, "--loads")):
        with pytest.raises(SystemExit, match=why):
            S.certified_loads(ARM, text)


def test_each_sides_commands_are_the_fronts_the_attesters_and_the_shims(tmp_path: Path):
    cells = S.certifier_cells(None, {"chat": (96,)})
    assert S.front_argv(8000, 18746, S.cell_payload(cells), tmp_path / "front.jsonl")[1:] == [
        str(S.FRONT), "--upstream", "127.0.0.1:8000", "--listen", "127.0.0.1:18746", "--id-payload", "4087", "--log", str(tmp_path / "front.jsonl")]
    argv = S.attester_argv(cells, tmp_path / "certifier", 18746, tmp_path / "key", "ab" * 32, 16)
    assert S.FRONT.is_file()
    assert argv[1:3] == [str(S.ATTESTER), "serve"] and S.ATTESTER.is_file() and "--watermark" in argv
    named = {argv[i]: argv[i + 1] for i in range(3, len(argv) - 1) if argv[i].startswith("--") and argv[i] != "--watermark"}
    assert named == {"--out": str(tmp_path / "certifier"), "--listen": "127.0.0.1:0", "--upstream": "127.0.0.1:18746",
                     "--key": str(tmp_path / "key"), "--session": "ab" * 32, "--windows": "16", "--egress": "id",
                     "--cell-bytes": "4096", "--slots": "1", "--bucket-ms": "250", "--delay": "60", "--window": "600",
                     "--ingress-cells": "4", "--ingress-buckets": "16", "--egress-cells": "4096",
                     "--max-tokens-cap": "2048", "--lanes": "96", "--queue": "96"}
    assert S.shim_argv(tmp_path / "deployment.json", Path("/ck"), tmp_path / "shim.jsonl")[1:] == [
        str(S.SHIM), "--deployment", str(tmp_path / "deployment.json"), "--tokenizer", "/ck", "--log",
        str(tmp_path / "shim.jsonl"), "--listen", "127.0.0.1:0"]
    assert S.SHIM.is_file()


def test_the_servers_side_holds_its_engine_until_the_attesters_run_ends_or_its_stop_time(tmp_path: Path):
    feed = tmp_path / "tick.7.jsonl"
    assert S.runs_ended(tmp_path) == 0
    lines = [{"key": "chat@96-r1-0", "run": "aa", "n": 0, "bucket": 21}, {"run": "aa", "t": 21, "n": 1},
             {"run": "aa", "n": 0, "passed": True}, {"run": "aa", "error": "the connection closed before the watermark's end"}]
    feed.write_text("".join(json.dumps(x, separators=(",", ":")) + "\n" for x in lines))
    assert S.runs_ended(tmp_path) == 0                  # a watermark that broke is no run's end: the side holds on
    with feed.open("a") as f:
        f.write('{"run":"bb","t":0,"n":0}\n{"run":"bb","end":true}\n')
    assert S.runs_ended(tmp_path) == 1
    assert S.hold_ends(None, None, 0, None) is None and S.hold_ends(None, None, 0, S.STOP_S + 1) is None
    assert S.hold_ends(None, None, 1, 3600.0) == ("the network certifier's run ended", True)
    assert S.hold_ends(None, None, 0, S.STOP_S) == ("--stop-at", True)
    assert S.hold_ends(1, None, 1, None) == ("the server exited with 1 (server/server.log)", False)
    assert S.hold_ends(None, 0, 1, None) == ("the id front exited with 0 (server/front.log)", False)


def line(index: int, outcome: str, ids: int | None, max_tokens: int = 8) -> dict:
    """A connection's record as the shim writes it (`cell_shim.HttpShim`), less what nothing here reads."""
    return {"index": index, "id": f"chat@2-r1-{index}", "max_tokens": max_tokens, "ordinal": index, "outcome": outcome,
            "kinds": "", "arrivals_ms": [], "response": {"completion_tokens": ids}}


def test_the_attesters_record_says_whether_its_run_is_accepted_and_every_answer_whole():
    lines = [line(0, "end", 8), line(1, "end", 5), line(2, "refused", None), line(3, "fail", 2), line(4, "cut", 8),
             {"index": 5, "id": "x", "status": 400, "unsent": "an id request has no stop"}]
    check = {"accepted": False, "problems": [f"connection {k}" for k in range(9)],
             "summary": {"certified_windows": 6, "withheld_windows": [1], "cells_in_their_bucket": [40, 41],
                         "tick_lateness_ms": {"max": 3.5}}}
    assert S.attester_record(check, lines) == {
        "accepted": False, "problems": [f"connection {k}" for k in range(5)], "connections": 5, "unsent": 1, "ended": 2,
        "refused": 1, "failed": 2, "short": 1, "certified_windows": 6, "withheld_windows": [1],
        "cells_in_their_bucket": [40, 41], "tick_lateness_ms": {"max": 3.5}}
    none = S.attester_record(None, lines[:1])
    assert (none["accepted"], none["problems"], none["ended"], none["short"]) == (False, [], 1, 0)


def test_a_job_of_the_nodes_side_serves_stock_whole_first_and_has_no_cost(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """One job on the node serves stock and then the arm's side under one lease: the side is passed to every arm, an
    arm one command serves takes no notice of it, and the job computes no cost, the arm's passes being in the other
    side's directory."""
    sh = (S.HERE / "run.sh").read_text()
    assert '${SIDE:+--side "$SIDE"} ${FRONT:+--front "$FRONT"} ${CELLS:+--cells "$CELLS"} \\\n' in sh
    assert '&& [ "${ARMS##* }" != prod ] && [ "${SIDE:-}" != server ]; then' in sh
    served = []
    monkeypatch.setattr(S, "serve", lambda a, private: served.append((a.arm, a.side)) or 0)
    S.main(["run", "--arm", "compiled", "--model-id", "glm53", "--client", "vllm-bench", "--loads", "chat=96", "--side",
            "server", "--out", str(tmp_path / "out")])
    assert served == [("compiled", "server")]


class Proc:
    """A process a side starts, standing in: it has said where it listens, and ends when it is waited for."""

    def __init__(self, listening: dict, events: list, name: str) -> None:
        self.stdout = NS(readline=lambda: json.dumps(listening) + "\n")
        self.events, self.name, self.returncode = events, name, None

    def poll(self) -> int | None:
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        self.events.append(("ended", self.name, timeout))
        self.returncode = 0
        return 0

    def terminate(self) -> None:
        self.events.append(("terminated", self.name))
        self.returncode = -15


COUNTERS = dict.fromkeys(S.SCHEDULE, 0.0)


def result(sends: int, tok: float, duration: float = 300.0) -> dict:
    """A pass's result as vLLM's client saves it, less what nothing here reads."""
    return {"completed": sends, "failed": 0, "duration": duration, "total_input_tokens": 30 * sends,
            "total_output_tokens": int(tok * duration), "request_throughput": sends / duration, "request_goodput": 0.0,
            "output_throughput": tok, "total_token_throughput": tok + 30 * sends / duration, "median_ttft_ms": 15250.0,
            "p99_ttft_ms": 15500.0, "median_tpot_ms": 250.0, "p99_tpot_ms": 250.0, "median_itl_ms": 250.0,
            "p99_itl_ms": 250.0}


def test_the_cost_of_an_arm_behind_the_attester_says_what_it_is_of():
    """The report's text never calls such an arm's cost GPU time a token: it names the schedule's ceiling on its
    tokens a second, and what the network attester's check found of the run."""
    cells = S.certifier_cells(None, {"chat": (96,)})
    k = {"cells": cells, "windows": 16, "ceiling_tok_per_s": S.ceiling(cells)}
    assert S.attester_text(ARM, None) == []
    first, second = S.attester_text(ARM, k)
    assert ("lets one id leave a connection each 250 ms, the first 15 s after its admission: its 96 lanes carry at "
            "most 384 output tokens a second whatever its engine does") in first
    assert "is not GPU time a token" in first and "has no check: the arm stopped before it" in second
    found = S.attester_record({"accepted": True, "problems": [], "summary": {}}, [line(k, "end", 8) for k in range(1152)])
    assert S.attester_text(ARM, k | found)[1] == (
        "    the network certifier's run is accepted by its offline check: 1,152 of 1,152 connections ended, 0 "
        "refused, 0 failed, 0 answers short of their length")
    assert "NOT accepted" in S.attester_text(ARM, k | found | {"accepted": False})[1]
