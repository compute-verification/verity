from __future__ import annotations

import json
from pathlib import Path

import pytest

from verity_bench import served_render, served_table
from verity_bench.vllm.presets import resolve_spec

LIVE_ARM, LIVE_CONTROL = "dither-a@x", "exact-fused"
R6, BIG, SMALL = ("llama31-8b-fp8-1gpu-bandwidth-served-reps6@rtx-pro-6000", "llama31-8b-fp8-1gpu-bandwidth-served-reps6@h200",
                  "llama32-1b-fp8-1gpu-bandwidth-served")
#: POUW_ARM is the arm id the PoUW spec's runs were recorded under before the arm took the declared scheme's name, which
#: the stand-in run of record keeps beside its `arms` label
POUW, POUW_H100, POUW_ARM = ("benchmarks/served-overhead-pouw", "llama32-1b-1gpu-pouw-protocol-served@h100",
                             "pouw:pearl-c-h100-v1-h3")
RTX, H200, H100 = "NVIDIA RTX PRO 6000 Blackwell Server Edition", "NVIDIA H200", "NVIDIA H100 80GB HBM3"


class Producer:
    """A machine that ran points: it publishes each result, its attempt and its labels to the remote directory."""

    def __init__(self, tmp_path: Path):
        from research.store.local import LocalStore

        self.tmp_path, self.remote = tmp_path, tmp_path / "remote"
        (self.remote / "attempts").mkdir(parents=True)
        self.config = tmp_path / "store.toml"
        self.config.write_text(f'[remote]\ntype = "fs"\npath = "{self.remote}"\n')
        self.store = LocalStore(tmp_path / "producer", config_path=self.config)

    def _tree(self, run: str, files: dict[str, str]) -> str:
        root = self.tmp_path / "files" / run
        for path, text in files.items():
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            (root / path).write_text(text)
        art = self.store.put_artifact("run-files/v1", {}, tree=root)
        self.store.push(art)
        return art

    def _attempt(self, run: str, tool: str, params: dict, outputs: dict, *, validation, rc, machine=None) -> None:
        from research.store import canon

        start = f"{run[1:5]}-{run[5:7]}-{run[7:9]}T{run[10:12]}:{run[12:14]}:{run[14:16]}Z"
        attempt = {
            "schema": "research/attempt/v0.1", "id": run, "tool": {"name": tool, "version": "0"},
            "derivation": "drv:" + "0" * 64, "reuse_key": None, "argv": [], "params": params,
            "key_params": ["identity"] if "identity" in params else [], "inputs": {}, "conditions": {},
            "key_conditions": [], "source": {"commit": "c" * 40, "dirty": False}, "closure": None,
            "execution": {"start_utc": start, **({"machine": machine} if machine else {})},
            "cost": None, "status": {"state": "done" if rc == 0 else "failed", "rc": rc, "validation": validation},
            "outputs": outputs, "telemetry": None,
        }
        (self.remote / "attempts" / f"{run}.json").write_bytes(canon.dumps(attempt))

    def ran(self, run: str, spec: str, point: str, doc: dict | None, *, validation="passed", rc=0,
            recorded: str | None = None, env: dict | None = None) -> str | None:
        """A point's run; `recorded`: the path its attempt names the spec by (default: today's); `env`: its `--env`."""

        art = None
        if doc is not None:
            files = self._tree(run, {"out/benchmark.json": json.dumps(doc)})
            art = self.store.put_artifact("verity-vllm-benchmark/v1", {"run_id": run}, {"run_files": files})
            self.store.push(art)
        self._attempt(run, "vllm_bench_point",
                      {"spec": recorded or served_table.spec_path(spec), "point": point, "identity": "1" * 64,
                       **({"env": env} if env else {})},
                      {"result": art} if art else {}, validation=validation, rc=rc)
        return art

    def table(self, runs, label: str) -> str:
        """A table art whose meta names its runs, as a record's table arts do."""

        path = self.tmp_path / "files" / f"table-{label}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(label)
        art = self.store.put_artifact("verity-bench-table/v1", {"runs": runs}, file=path)
        self.store.push(art)
        return art

    def live(self, run: str, summary: dict, stop: dict, *, rc=0) -> str:
        """A live PoUW run: its run record holds sbench's summary and stop records under out/."""

        record = self._tree(run, {"out/summary.json": json.dumps(summary), "out/stop.json": json.dumps(stop)})
        self._attempt(run, "bash", {}, {"result": None, "run_record": record}, validation=None, rc=rc,
                      machine="vy-dc-h200")
        return record

    def label(self, target: str, key: str, value: str, ts: str) -> None:
        self.store.add_label(target, key, value, by="benchmarks", ts=ts)
        self.store.push_labels([target])


def _fresh(tmp_path: Path, producer: Producer):
    from research.store.local import LocalStore

    return LocalStore(tmp_path / "fresh", config_path=producer.config)


def _live_summary(steps, controls, *, live=True, tokens_equal=True):
    """sbench's summary.json and stop.json for one PoUW arm beside its control, as the live runs write them."""

    summary = {
        "arms": ["exact", LIVE_CONTROL, LIVE_ARM], "b": 32, "gate_failed": [], "ref_of": {LIVE_ARM: "exact"},
        "gate": {LIVE_ARM: {"check": {"ok": True, "complete": True, "t": 64, "form_basis": "measured only"}}},
        "gate_tokens_equal_ref_arm": {LIVE_ARM: [True, True, True]},
        "decode_tokens_vs_ref": {LIVE_ARM: [{"requests_equal": 32 if tokens_equal else 31, "first_diff": []}] * 3},
        "per_arm": {LIVE_ARM: {"tpot_all": steps}, LIVE_CONTROL: {"tpot_all": controls}, "exact": {"tpot_all": [1.0]}},
        "stop": {LIVE_ARM: {"error": None, "close_error": None,
                            "end_verdict": {"ok": True, "live_ok": True} if live else None}},
    }
    coins = {"end": {"live": {"coins": {"source": "off-node", "ok": True}}}} if live else {}
    return summary, {LIVE_ARM: {"stopped": True, **coins}}


def test_a_live_pouw_row_is_its_runs_median_decode_step_over_its_controls_and_stands_only_on_live_gated_runs(tmp_path):
    """Kernels' live rows are read from each run's record, never typed: the runs are the entries of the `runs` meta of
    an art labelled `run_of_record=pouw-live`, the ratio is the arm's median decode step over its control's in the same
    run, the run's labels are its caveat, and a run whose coins weren't live off-node or whose tokens differ from the
    int8-exact engine's is passed over with why."""

    producer = Producer(tmp_path)
    record = producer.live("r20261024-210000-0001", *_live_summary([16.44, 16.49, 16.48], [3.74, 3.744, 3.78]))
    producer.live("r20261024-210000-0002", *_live_summary([14.53, 14.29, 14.52], [3.04, 3.06, 3.05], live=False))
    producer.live("r20261024-210000-0003", *_live_summary([14.0, 14.0, 14.0], [3.0, 3.0, 3.0], tokens_equal=False))
    producer.label("r20261024-210000-0001", "label", "H200 gated live: gamma 4.40", "2026-10-24T21:41:42Z")
    runs = ("r20261024-210000-0001", "r20261024-210000-0002", "r20261024-210000-0003", "r20991231-000000-0000")
    live = producer.table([{"device": "H200", "run": run, "arm": LIVE_ARM, "control": LIVE_CONTROL} for run in runs],
                          "live")
    producer.label(live, "run_of_record", served_table.LIVE, "2026-10-24T21:41:43Z")

    table = served_table.build(store=_fresh(tmp_path, producer), root=tmp_path, protocols=(),
                               factors=served_table.Protocol("factor", (), served_table.SERVED, "stock-fp8"),
                               breakdowns=())

    [row] = table["live"]
    assert (row["run"], row["record"], row["machine"], row["batch"], row["t"], row["reps"], row["coins"]) == (
        "r20261024-210000-0001", record, "vy-dc-h200", 32, 64, 3, "off-node")
    assert (row["step_ms"], row["control_ms"]) == (16.48, 3.744)
    assert row["ratio"] == pytest.approx(16.48 / 3.744)
    assert [c["value"] for c in row["caveats"]] == ["H200 gated live: gamma 4.40"]
    why = {s["run"]: s["why"] for s in table["skipped"]}
    assert why["r20261024-210000-0002"] == ("no passing live window at the run's end (coins not live); coins absent, "
                                            "not passing off-node coins")
    assert why["r20261024-210000-0003"] == "timed tokens differ from exact's"
    assert why["r20991231-000000-0000"] == "not in the store or on its remote"

    markdown = served_render.render(table)
    assert (f"| H200 | vy-dc-h200 | 32 | 64 | 16.480 | `{LIVE_CONTROL}` | 3.744 | 4.402× | 3 | off-node | not recorded | "
            f"r20261024-210000-0001 | `{record[:16]}` | H200 gated live: gamma 4.40 |") in markdown
    assert "per step, not per token" in markdown
    with pytest.raises(ValueError, match="label that art instead"):
        served_table.live_runs(None, ["r20261024-210000-0001"])


def test_every_record_has_its_own_name_in_the_vocabularys_form():
    from research.store import vocab

    names = [entry.record for entry in (*served_table.PROTOCOLS, served_table.FACTORS, *served_table.BREAKDOWNS)]
    assert len(set(names + [served_table.LIVE])) == len(names) + 1
    assert all(vocab.check(served_table.RUN_OF_RECORD, name) is None for name in [*names, served_table.LIVE])


def test_every_protocol_row_names_arms_its_specs_run_and_an_eager_stock_only_where_the_spec_is_eager():
    for protocol in (*served_table.PROTOCOLS, served_table.FACTORS):
        for spec in protocol.specs:
            resolved = resolve_spec(spec)
            assert served_table.SERVED in resolved.arms, spec
            assert protocol.arm in resolved.arms, spec
            assert (protocol.own_arm or protocol.arm) in resolved.arms, spec
            assert (protocol.eager_stock is not None) == resolved.eager, spec
            if protocol.eager_stock:
                assert protocol.eager_stock in resolved.arms, spec
            assert resolved.preset.gpu_id == "rtx-pro-6000" and resolved.preset.gpu_count == 1, spec


