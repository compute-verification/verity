"""The one property record: sealing, the digest a run cites, the registry of properties, and the records a run carries."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from tests.properties import fa_tap_exactness, quarantine_lint
from verity_vllm.records.property_record import (
    BY_SCHEMA,
    REGISTRY,
    PropertyRecord,
    digest_of,
    records_of,
    seal,
)

NI = REGISTRY["noninterference"].schema
HERE = Path(__file__).resolve().parent


def test_seal_binds_ok_and_every_field_to_the_digest():
    doc = seal({"schema": NI, "world": 1, "tokens": {"equal": True}}, True)
    rec = PropertyRecord(doc)
    assert rec.name == "noninterference" and rec.ok and rec.digest == digest_of(doc) and rec.problems() == []
    for k, v in (("ok", False), ("world", 2)):
        assert PropertyRecord({**doc, k: v}).problems() == ["digest does not match the record"]
    assert seal(doc, False)["digest"] != doc["digest"]
    with pytest.raises(ValueError):
        seal({"schema": "not-a-property/v1"}, True)
    assert PropertyRecord({"schema": "not-a-property/v1", "ok": True, "digest": "x"}).name is None


#: harnesses whose `SCHEMA` no property registers, with what registering one takes: each writes a record `seal` never
#: sees, so sealing it changes the record's fields.  Shrink-only: an entry goes when its harness seals.
UNSEALED = {
    "fp8_kv_cache_capture_gpu.py": "writes result.json with a GO / NO-GO `verdict` string and no `ok` or digest",
    "glm53_trtllm_moe_capture_gpu.py": "writes its document with `errors` and no `ok` or digest",
    "glm53_v1_token_path_capture_gpu.py": "writes `ok` (sort_keys) with no digest",
    "sampled_accept_capture_gpu.py": "writes `ok` with no digest, and a replay record under the same schema",
}


def _harness_schemas() -> dict[str, tuple[str, bool]]:
    """Each harness module's `SCHEMA` (a literal, or `REGISTRY[name].schema`) by file, and whether it imports the record's
    sealing (`seal` or `digest_of`)."""
    out = {}
    for p in sorted(HERE.glob("*.py")):
        if p.name.startswith("test_"):
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"))
        seals = any(isinstance(n, ast.ImportFrom) and n.module == "verity_vllm.records.property_record"
                    and {a.name for a in n.names} & {"seal", "digest_of"} for n in ast.walk(tree))
        for n in tree.body:
            if isinstance(n, ast.Assign) and [getattr(t, "id", None) for t in n.targets] == ["SCHEMA"]:
                v = n.value
                if isinstance(v, ast.Constant):
                    out[p.name] = (v.value, seals)
                elif isinstance(v, ast.Attribute) and isinstance(v.value, ast.Subscript) and isinstance(v.value.slice, ast.Constant):
                    name = v.value.slice.value
                    out[p.name] = (REGISTRY[name].schema if name in REGISTRY else f"REGISTRY[{name!r}]", seals)
    return out


def test_every_harness_schema_is_registered():
    assert len(BY_SCHEMA) == len(REGISTRY) and all(p.claim for p in REGISTRY.values())
    found = _harness_schemas()
    assert "fa2_target_capture_gpu.py" in found and found["fa_tap_exactness.py"][0] == fa_tap_exactness.SCHEMA
    unregistered = {f: s for f, (s, _) in found.items() if s not in BY_SCHEMA}
    new = {f: s for f, s in unregistered.items() if f not in UNSEALED}
    assert not new, ("harness schemas no property registers, so `seal` raises on them: add each to "
                     f"`records.property_record.REGISTRY` (name, schema, claim) as its siblings are: {new}")
    stale = sorted(set(UNSEALED) - set(unregistered))
    assert not stale, f"UNSEALED names harnesses whose schema is registered or which are gone: delete them (it only shrinks): {stale}"
    sealing = sorted(f for f in UNSEALED if found[f][1])
    assert not sealing, f"these UNSEALED harnesses import seal or digest_of: register their schema and drop the entry: {sealing}"


def test_harnesses_return_sealed_records(tmp_path):
    (tmp_path / "quarantine").mkdir()
    doc = quarantine_lint.lint(tmp_path / "quarantine")
    rec = PropertyRecord(doc)
    assert rec.name in REGISTRY and rec.problems() == [], (doc["schema"], rec.problems())


def test_records_of_a_run_and_their_citations(tmp_path):
    good = PropertyRecord(seal({"schema": NI, "world": 2}, True))
    assert good.write(tmp_path) == tmp_path / "properties" / "noninterference.json"
    bad = seal({"schema": REGISTRY["quarantine_lint"].schema, "n_files": 0}, False)
    (tmp_path / "properties" / "quarantine_lint.json").write_text(json.dumps({**bad, "n_files": 3}))
    got = records_of(tmp_path)
    assert [r.source for r in got] == ["properties/noninterference.json", "properties/quarantine_lint.json"]
    cites = [r.citation() for r in got]
    assert cites[0] == {"name": "noninterference", "schema": NI, "digest": good.digest, "ok": True,
                        "source": "properties/noninterference.json", "problems": []}
    assert cites[1]["problems"] == ["digest does not match the record"] and cites[1]["ok"] is False
    assert records_of(tmp_path / "nothing") == []
