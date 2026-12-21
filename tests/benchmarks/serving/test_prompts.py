"""A readable control changes content only. Keep shape, schedule and sampling fixed."""
import os
import re
from pathlib import Path

import pytest

from benchmarks.serving import benchmark, prompts
from benchmarks.serving.protocol import ServingTrial
from benchmarks.serving.traffic import Traffic, workloads


def test_shipping_has_one_unambiguous_answer_per_question():
    for seed in range(32):
        tokens = [seed] * 256
        text, answer = prompts.shipping(tokens)
        assert prompts.shipping(tokens) == (text, answer)
        dock = text.rsplit("dock ", 1)[1].split()[0]
        rows = re.findall(r"The shipment for (\w+) is on the \w+ truck at dock (\w)\.", text)
        assert len(set(city for city, _ in rows)) == len(rows) == 16
        assert [city for city, letter in rows if letter == dock] == [answer]
        assert f"Which city is served by the truck at dock {dock}?" in text


def test_shipping_requires_pinned_tokenizer_and_fixed_shape(tmp_path):
    assert prompts.encoder("original", None) is None
    with pytest.raises(ValueError, match="requires"):
        prompts.encoder("shipping", None)
    fake = tmp_path / "tokenizer.json"
    fake.write_text("{}")
    with pytest.raises(ValueError, match="differs"):
        prompts.encoder("shipping", fake)
    for spec in ("1x8x2", "1x256-512x2", "glm53_requests_1_8_2"):
        with pytest.raises(ValueError, match="Rx256xO"):
            workloads(spec, prompt_profile="shipping")


def test_prompt_transform_applies_before_fingerprinting_both_passes():
    w, = workloads("4x256x1", prompt_profile="shipping")
    args = dict(model="m", vocabulary=154880, rate=2.5, timing_seed=7, prefix_policy="shared")
    original = Traffic(**args)
    modified = Traffic(**args, transform=lambda ids: list(reversed(ids)))
    for warm in (False, True):
        a, offsets, before = original.prepare(w._replace(prompt_profile="original"), 0, warmup=warm)
        b, times, after = modified.prepare(w, 0, warmup=warm)
        assert times == offsets and before != after
        assert all(y == dict(x, prompt=x["prompt"][::-1]) for x, y in zip(a, b, strict=True))


def test_profile_reaches_each_trial_arm(tmp_path):
    trial = ServingTrial(configuration="glm", checkpoint=tmp_path, workloads="8x256x1", prompt_profile="shipping")
    for arm in ("plain", "record", "settings"):
        args = benchmark.parse(trial.command(arm, tmp_path, store=tmp_path))
        assert args.prompt_profile == "shipping"


@pytest.mark.parametrize("changed", [[1] * 255, [154880] * 256])
def test_prompt_transform_preserves_model_input_contract(changed):
    w, = workloads("1x256x1", prompt_profile="shipping")
    traffic = Traffic(model="m", vocabulary=154880, transform=lambda _: changed)
    with pytest.raises(ValueError, match="length or exceeded"):
        traffic.prepare(w, 0, warmup=False)


@pytest.mark.skipif(not os.getenv("GLM53_TOKENIZER_JSON"), reason="requires the pinned GLM-5.3 tokenizer")
def test_shipping_round_trip():
    from tokenizers import Tokenizer

    path = Path(os.environ["GLM53_TOKENIZER_JSON"])
    encode = prompts.encoder("shipping", path)
    assert encode is not None
    tokenizer = Tokenizer.from_file(str(path))
    w, = workloads("256x256x1", prompt_profile="shipping")
    seen = set()
    for seed in (0, 1):
        for body in w.requests("m", 154880, seed)[1]:
            text, answer = prompts.shipping(body["prompt"])
            ids = encode(body["prompt"])
            assert len(ids) == 256 and tokenizer.decode(ids) == text
            assert len(tokenizer.encode(text + " " + answer, add_special_tokens=False).ids) == 257
            seen.add(tuple(ids))
    assert len(seen) == 512


def test_profile_crossover_uses_one_engine_and_separate_repeats():
    spec = ",".join(["1x256x1"] * 4)
    profiles = "original,shipping,shipping,original"
    listed = workloads(spec, prompt_profile=profiles)
    traffic = Traffic(model="m", vocabulary=154880, prefix_policy="isolated", transform=lambda ids: list(reversed(ids)))
    rows = traffic.preview(listed, None, warmup=True)
    assert [r["prompt_profile"] for r in rows] == profiles.split(",")
    assert [r["repeat"] for r in rows] == [0, 0, 1, 1]
    assert {r["engine"] for r in rows} == {0}
    assert len({r[k] for r in rows for k in ("requests_sha256", "warmup_sha256")}) == 8
    for key in ("requests_before_isolation_sha256", "warmup_before_isolation_sha256"):
        assert rows[0][key] == rows[3][key] != rows[1][key] == rows[2][key]
    names = [r["name"] for r in rows]
    assert len(set(names)) == 2
    plain = {"provenance": {"workload_plan": [names]}}
    scores = {name: {"recording_pairs": 2} for name in names}
    benchmark.require_paired(spec, plain, scores, prompt_profile=profiles)
    with pytest.raises(benchmark.Unmatched, match="workload plan"):
        benchmark.require_paired(spec, plain, scores, prompt_profile="shipping,original,shipping,original")


def test_invalid_profile_plans_fail_before_serving():
    for profiles in ("original,unknown", "original,shipping,original", "shipping,"):
        with pytest.raises(ValueError, match="one profile per workload"):
            workloads("1x256x1,1x256x1", prompt_profile=profiles)
    with pytest.raises(ValueError, match="Rx256xO"):
        workloads("1x256x1,1x8x1", prompt_profile="original,shipping")
    raw, readable = workloads("1x8x1,1x256x1", prompt_profile="original,shipping")
    traffic = Traffic(model="m", vocabulary=154880)
    traffic.prepare(raw, 0, warmup=False)
    with pytest.raises(ValueError, match="missing encoder"):
        traffic.prepare(readable, 0, warmup=False)
