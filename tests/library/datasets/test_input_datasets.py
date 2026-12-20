"""The read API over definitions: identities, order, sample, shuffle, splits, the refusals, and the one generator."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import input_datasets as D



def _define(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, **files: str) -> None:
    (defs := tmp_path / "definitions").mkdir()
    for name, text in files.items():
        (defs / f"{name}.toml").write_text(text)
    monkeypatch.setattr(D, "DEFINITIONS", defs)
    monkeypatch.setattr(D, "CACHE", tmp_path)


GENERATED = """kind = "completion-requests"
[generated]
generator = "fixed-window-completions"
version = 1
seed = {seed}
[generated.parameters]
model = "m"
count = {count}
window_steps = 2
prompt_tokens = [4, 9]
heads = [[1, 10, 11], [1, 20, 21, 22]]
tail = [7, 8]
filler = [30, 31, 32, 33, 34, 35, 36, 37, 38, 39]
[splits]
head = [0, 2]
rest = [2, {count}]
"""


def test_an_identity_is_stable_and_changes_with_any_parameter(monkeypatch, tmp_path):
    _define(monkeypatch, tmp_path, a=GENERATED.format(seed=1, count=5), b=GENERATED.format(seed=2, count=5),
            c=GENERATED.format(seed=1, count=6), d=GENERATED.format(seed=1, count=5).replace('"m"', '"n"'))
    ids = {n: D.open(n).identity for n in "abcd"}
    assert D.open("a").identity == ids["a"]
    assert len(set(ids.values())) == 4
    assert ids["a"].startswith("generated:fixed-window-completions/v1:seed=1:parameters-sha256=")


def test_iteration_sample_and_shuffle_are_deterministic(monkeypatch, tmp_path):
    _define(monkeypatch, tmp_path, a=GENERATED.format(seed=1, count=8))
    ds = D.open("a")
    records = list(ds)
    assert records == list(D.open("a")) and len(ds) == 8
    s, t = ds.sample(3, seed=5), ds.shuffled(seed=5)
    assert list(s) == list(D.open("a").sample(3, seed=5)) and list(t) == list(D.open("a").shuffled(seed=5))
    assert [records.index(r) for r in s] == sorted(records.index(r) for r in s)
    assert sorted(map(json.dumps, t)) == sorted(map(json.dumps, records)) and list(t) != records
    assert s.identity == f"{ds.identity}|sample:n=3,seed=5" and t.identity == f"{ds.identity}|shuffle:seed=5"
    assert ds.sample(3, seed=6).identity != s.identity and list(ds.sample(3, seed=6)) != list(s)


def test_a_split_is_the_range_its_definition_names(monkeypatch, tmp_path):
    _define(monkeypatch, tmp_path, a=GENERATED.format(seed=1, count=5))
    ds = D.open("a")
    assert sorted(ds.splits) == ["head", "rest"]
    assert list(D.open("a", split="head")) == list(ds)[0:2] and list(ds.splits["rest"]) == list(ds)[2:5]
    assert D.open("a", split="rest").identity == f"{ds.identity}|split:rest=2:5"


def test_an_unknown_name_an_unknown_split_and_a_changed_byte_are_refused_by_name(monkeypatch, tmp_path):
    (tmp_path / "r.jsonl").write_bytes(b'{"x": 1}\n')
    held, digest = (hashlib.sha256(b).hexdigest() for b in (b'{"x": 1}\n', b'{"x": 2}\n'))
    _define(monkeypatch, tmp_path, a=GENERATED.format(seed=1, count=5),
            r=f'kind = "k"\n[recorded]\nsource = "art:00"\npath = "r.jsonl"\nsha256 = "{digest}"\nformat = "jsonl"\n')
    with pytest.raises(D.Refused) as e:
        D.open("nope")
    assert (e.value.name, str(e.value)) == ("unknown-dataset", f"no input dataset 'nope': each is a definition NAME.toml under {D.DEFINITIONS}")
    with pytest.raises(D.Refused) as e:
        D.open("a", split="tail")
    assert (e.value.name, str(e.value)) == ("unknown-split", "input dataset 'a' has no split 'tail' (its splits: head, rest)")
    with pytest.raises(D.Refused) as e:
        list(D.open("r"))
    assert (e.value.name, str(e.value)) == ("digest", f"input dataset 'r': r.jsonl has sha256 {held}, not its definition's "
                                                      f"{digest}; fetch it again with `research data fetch-fixtures r.jsonl`")


def test_a_gzipped_jsonl_and_a_bare_json_array_read_as_their_records(monkeypatch, tmp_path):
    import gzip

    (tmp_path / "d.jsonl.gz").write_bytes(gzip.compress(b'{"text": "a"}\n{"text": "b"}\n'))
    (tmp_path / "l.json").write_bytes(b'["a", "", "b"]')
    held = {f: hashlib.sha256((tmp_path / f).read_bytes()).hexdigest() for f in ("d.jsonl.gz", "l.json")}
    _define(monkeypatch, tmp_path,
            d=f'kind = "text"\n[recorded]\nsource = "art:00"\npath = "d.jsonl.gz"\nsha256 = "{held["d.jsonl.gz"]}"\n'
              'format = "jsonl.gz"\n',
            l=f'kind = "text"\n[recorded]\nsource = "art:00"\npath = "l.json"\nsha256 = "{held["l.json"]}"\nformat = "json"\n')
    assert list(D.open("d")) == [{"text": "a"}, {"text": "b"}] and D.open("d").identity.endswith(":jsonl.gz")
    assert list(D.open("l")) == ["a", "", "b"] and D.open("l").identity == f"recorded:sha256={held['l.json']}:json"


def test_the_recorded_workload_reads_as_its_requests():
    """Through the fixture's fetch: the runner fetches the file, an entry of artifacts.json under the suite's inputs."""
    ds = D.open("qwen05_32x16_1req")
    [record] = list(ds)
    assert ds.kind == "completion-requests"
    assert ds.identity == "recorded:sha256=ea93af44cb5d59bb7da850d088e0cc01ba8c11332282c4d4f06a08ce341a261a:json:requests"
    assert (record["request_id"], record["prompt_len"], len(record["prompt_token_ids"])) == ("728a5686-cfb6-58db-a1a8-170c12d608a6", 32, 32)


def test_the_one_window_load_is_one_request_of_bos_alone_and_one_step():
    ds = D.open("llama32_1b_fixed_1_1_1")
    [record] = list(ds)
    assert ds.kind == "completion-requests"
    assert (record["model"], record["prompt"], record["max_tokens"], record["temperature"]) == ("unsloth/Llama-3.2-1B", [128000], 1, 0.0)


def test_a_timed_view_pairs_each_record_with_its_time_and_is_timed_once(monkeypatch, tmp_path):
    _define(monkeypatch, tmp_path, a=GENERATED.format(seed=1, count=5))
    ds = D.open("a")
    timed = ds.timed("rate", seed=3, rate=2.0)
    pairs = list(timed)
    assert pairs == list(D.open("a").timed("rate", seed=3, rate=2.0)) and len(timed) == 5 and timed.kind == ds.kind
    assert [r for _, r in pairs] == list(ds) and [t for t, _ in pairs] == sorted(t for t, _ in pairs) and pairs[0][0] > 0
    assert [t for t, _ in ds.timed("at-once")] == [0.0] * 5
    assert timed.identity == f"{ds.identity}|timed:rate,rate=2.0,seed=3"
    assert len({ds.timed("at-once").identity, ds.timed("at-once", seed=9).identity}) == 1
    assert len({timed.identity, ds.timed("rate", seed=4, rate=2.0).identity, ds.timed("rate", seed=3, rate=3.0).identity,
                ds.timed("at-once").identity}) == 4
    for view in (ds.splits["head"], ds.sample(2, seed=1), ds.shuffled(seed=1)):
        assert len(view.timed("rate", seed=3, rate=2.0)) == len(view)
    for again in (timed, timed.sample(2, seed=1)):
        with pytest.raises(D.Refused) as e:
            again.timed("at-once")
        assert (e.value.name, str(e.value)) == ("timed-twice", f"{again.identity} is timed already: time the dataset it was timed from")


TOKENS = """kind = "completion-requests"
[generated]
generator = "token-requests"
version = 1
seed = {seed}
[generated.parameters]
count = 6
token_ids = [5, 9]
prompt_tokens = [{prompt}]
output_tokens = [2, 4]
sampling = {{ temperature = 0.5, top_p = 0.9 }}
"""


def test_token_requests_draw_lengths_and_ids_in_their_ranges_from_the_seed(monkeypatch, tmp_path):
    _define(monkeypatch, tmp_path, a=TOKENS.format(seed=1, prompt="3, 7"), b=TOKENS.format(seed=2, prompt="3, 7"),
            bad=TOKENS.format(seed=1, prompt="7, 3"))
    records = list(D.open("a"))
    assert records == list(D.open("a")) and records != list(D.open("b")) and len(records) == 6
    for r in records:
        assert set(r) == {"prompt", "max_tokens", "seed", "temperature", "top_p"} and (r["temperature"], r["top_p"]) == (0.5, 0.9)
        assert 3 <= len(r["prompt"]) <= 7 and set(r["prompt"]) <= set(range(5, 9)) and 2 <= r["max_tokens"] <= 4
    assert len({len(r["prompt"]) for r in records}) > 1
    with pytest.raises(ValueError, match="prompt_tokens \\[7, 3\\]"):
        list(D.open("bad"))


def test_the_smallest_glm53_load_is_one_greedy_request_of_eight_ids_and_two_outputs():
    ds = D.open("glm53_requests_1_8_2")
    [record] = list(ds)
    assert ds.kind == "completion-requests" and ds.identity.startswith("generated:token-requests/v1:seed=0:")
    assert (len(record["prompt"]), record["max_tokens"], record["temperature"], record["ignore_eos"]) == (8, 2, 0.0, True)
    assert all(0 <= t < 154820 for t in record["prompt"])


def test_a_generated_table_given_in_place_reads_as_the_definition_holding_it():
    import tomllib

    d = tomllib.loads((D.DEFINITIONS / "glm53_requests_1_8_2.toml").read_text())
    ds = D.generated(d["kind"], d["generated"])
    assert (ds.kind, ds.identity, list(ds)) == (lambda n: (n.kind, n.identity, list(n)))(D.open("glm53_requests_1_8_2"))


def test_glm53_synthetic_cohorts_have_independent_prefixes_and_preserve_the_mix():
    from collections import Counter

    seen = set()
    for split in ("calibration", "evaluation"):
        ds = D.open("glm53_mixed_synthetic", split)
        rows = list(ds)
        assert rows == list(ds) and len(rows) == 64
        choices = [(len(r["prompt"]), r["max_tokens"]) for r in rows]
        assert sum(128 <= n <= 512 and 32 <= k <= 128 for n, k in choices) == 32
        assert sum(2048 <= n <= 4096 and 128 <= k <= 384 for n, k in choices) == 24
        assert sum(8192 <= n <= 16384 and 512 <= k <= 1024 for n, k in choices) == 8
        assert all(r["ignore_eos"] and r["temperature"] == 0 and 0 <= min(r["prompt"])
                   and max(r["prompt"]) < 154820 for r in rows)
        heads = Counter(tuple(r["prompt"][:1536]) for r in rows)
        assert sorted(heads.values()) == [1] * 40 + [6] * 4
        assert not seen.intersection(heads)
        seen.update(heads)
        assert len({tuple(r["prompt"]) for r in rows}) == 64


@pytest.mark.parametrize("prefix,groups", [(0, 1), (1, 0), (1, 3), (2, 1), (-1, 1)])
def test_mixed_requests_refuse_inconsistent_prefix_settings(prefix, groups):
    from input_datasets.generators import mixed_token_requests

    spec = dict(count=2, prompt_tokens=[2, 4], output_tokens=[1, 2], prefix_tokens=prefix, prefix_groups=groups)
    with pytest.raises(ValueError, match="shared prefix"):
        mixed_token_requests(0, dict(cohorts=1, classes=[spec], token_ids=[0, 8], sampling={}))
