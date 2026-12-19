"""A configuration comes only from supported.toml and its card's data sheet: every entry loads whole, and every
unknown, missing or mistyped field is refused by name."""

from __future__ import annotations

import copy
import dataclasses
import importlib.util
import json
import tomllib
from pathlib import Path
from typing import Any

import pytest

from verity_vllm import configuration as C
from verity_vllm.errors import Refused

ROOT = Path(__file__).resolve().parents[3]
SUPPORTED = tomllib.loads(C.SUPPORTED.read_text())
NAME = next(iter(SUPPORTED))


def dump(table: dict[str, Any], prefix: str = "") -> str:
    """``table`` as TOML: its plain keys, then each subtable under its dotted name."""
    def value(v: Any) -> str:
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, list):
            return "[" + ", ".join(value(x) for x in v) + "]"
        if isinstance(v, dict):
            return "{ " + ", ".join(f"{json.dumps(k)} = {value(x)}" for k, x in v.items()) + " }"
        return json.dumps(v)
    plain = [f"{json.dumps(k)} = {value(v)}" for k, v in table.items() if not isinstance(v, dict)]
    head = [f"[{prefix}]"] if prefix and plain else []
    tables = [dump(v, f"{prefix}.{json.dumps(k)}" if prefix else json.dumps(k)) for k, v in table.items() if isinstance(v, dict)]
    return "\n".join(head + plain + [""] + tables)


def read(tmp_path: Path, entries: dict[str, Any], name: str = NAME, cards: Path = C.CARDS) -> C.Configuration:
    path = tmp_path / "supported.toml"
    path.write_text(dump(entries))
    return C.read(name, path, cards)


def refused(reason: str, call: Any, *args: Any) -> Refused:
    with pytest.raises(Refused) as e:
        call(*args)
    assert e.value.reason == reason, e.value
    return e.value


def test_dump_reads_back() -> None:
    assert tomllib.loads(dump(SUPPORTED)) == SUPPORTED


@pytest.mark.parametrize("name", sorted(SUPPORTED))
def test_every_entry_loads(name: str) -> None:
    c = C.load(name)
    sheet = tomllib.loads((C.CARDS / f"{c.card.sku}.toml").read_text())
    assert (c.name, c.card.arch, c.card.sms) == (name, sheet["arch"], sheet["sm"]["count"]["value"])
    assert c.card.drivers == tuple(d["value"] for d in sheet["driver"])
    assert c.world >= 1 and list(c.capture_sizes) == sorted(set(c.capture_sizes))


@pytest.mark.parametrize("name", sorted(SUPPORTED))
def test_every_entry_states_a_kv_block_size_the_sparse_indexers_backend_takes(name: str) -> None:
    from verity_vllm.kernels import attention

    assert C.load(name).engine["block_size"] in attention.INDEXER_KV_BLOCKS


@pytest.mark.parametrize("name", sorted(SUPPORTED))
def test_every_entry_keeps_the_indexers_decode_logits_inside_what_vllm_profiles(name: str) -> None:
    from verity_vllm.kernels import attention

    assert attention.decode_logits(C.load(name)) <= attention.MAX_LOGITS


def test_the_model_s_own_length_makes_the_indexer_ask_for_24_gib() -> None:
    from verity_vllm.kernels import attention

    c = C.load("glm53-7l-fp8-b300-tp1-mtp5")
    served = dataclasses.replace(c, engine={**c.engine, "max_model_len": 1 << 20})
    assert (attention.decode_logits(c), 4 * attention.decode_logits(served)) == (6144 * 16384, 24 << 30)


@pytest.mark.parametrize("name", sorted(SUPPORTED))
def test_every_entry_states_a_kv_pool_holding_a_request_of_its_length(name: str) -> None:
    # Stated, not measured: the replay's eager engine profiles no CUDA graphs and would size another pool than the
    # served one, which `VllmApi.restore` refuses.
    e = C.load(name).engine
    assert e["num_gpu_blocks_override"] > -(-e["max_model_len"] // e["block_size"])


def test_the_glm53_entry() -> None:
    c = C.load(NAME)
    assert (c.mode, c.world, c.kv_cache_dtype, c.drafting) == (C.Mode.DEFAULT, 8, "fp8", C.Drafting(method="mtp", tokens=5))
    # vLLM's default sizes on a data-center Blackwell card, which the V2 runner captures unrounded: the token grid to
    # 1024 and, for decode batches of 1 + 5 tokens a request, that grid's request counts times 6
    grid = [1, 2, 4, *range(8, 256, 8), *range(256, 1025, 16)]
    assert c.capture_sizes == tuple(sorted({*grid, *(6 * n for n in grid if 6 * n <= 1024)}))
    assert c.engine["compilation_config"] == {"mode": "NONE", "cudagraph_mode": "PIECEWISE"}


def test_a_configuration_is_frozen() -> None:
    c = C.load(NAME)
    with pytest.raises(dataclasses.FrozenInstanceError):
        c.world = 1  # type: ignore[misc]
    with pytest.raises(TypeError):
        c.engine["max_num_seqs"] = 1  # type: ignore[index]


def test_an_unknown_name_is_refused() -> None:
    e = refused("configuration-unsupported", C.load, "no-such-configuration")
    assert NAME in e.detail


def fields(table: dict[str, Any], prefix: str) -> list[str]:
    out = []
    for k, v in table.items():
        out.append(f"{prefix}.{k}")
        if isinstance(v, dict) and k not in ("engine", "environment", "libraries", "extensions"):
            out += fields(v, f"{prefix}.{k}")
    return out


def at(entries: dict[str, Any], dotted: str) -> tuple[dict[str, Any], str]:
    *path, key = dotted.split(".")
    table = entries
    for k in path:
        table = table[k]
    return table, key


@pytest.mark.parametrize("field", fields(SUPPORTED[NAME], NAME))
def test_every_missing_field_is_refused_by_name(tmp_path: Path, field: str) -> None:
    entries = copy.deepcopy(SUPPORTED)
    table, key = at(entries, field)
    del table[key]
    e = refused("configuration-malformed", read, tmp_path, entries)
    assert key in e.detail


@pytest.mark.parametrize("table", ["", ".checkpoint", ".build", ".drafting"])
def test_an_unknown_field_is_refused_by_name(tmp_path: Path, table: str) -> None:
    entries = copy.deepcopy(SUPPORTED)
    at(entries, f"{NAME}{table}.x")[0]["stated_nowhere"] = 1
    e = refused("configuration-malformed", read, tmp_path, entries)
    assert "stated_nowhere" in e.detail


@pytest.mark.parametrize(("field", "value"), [
    ("world", 0), ("world", "8"), ("world", True), ("mode", "eager"), ("kv_cache_dtype", "auto"), ("card", "no-such-card"),
    ("capture_sizes", [12, 6]), ("capture_sizes", [6, 6]), ("capture_sizes", [0]),
    ("drafting", None), ("drafting", {"method": "", "tokens": 3}),
    ("drafting", {"method": "mtp", "tokens": 0}), ("checkpoint.revision", "aca966e4"),
    ("checkpoint.config_sha512", "D7" * 64), ("build.vllm", "d9105ea80"), ("build.libraries", {"torch": 2}),
    ("build.extensions", {"canonical-dsa-topk": "2A" * 64}),
    ("engine", {"max_num_seqs": 1.5}), ("environment", {"VLLM_USE_V2_MODEL_RUNNER": 1}),
])
def test_a_mistyped_field_is_refused_by_name(tmp_path: Path, field: str, value: Any) -> None:
    entries = copy.deepcopy(SUPPORTED)
    table, key = at(entries, f"{NAME}.{field}")
    if value is None:
        table[key] = "None"
    else:
        table[key] = value
    e = refused("configuration-malformed", read, tmp_path, entries)
    assert key in e.detail or str(value) in e.detail


GENERATED = next(n for n, e in SUPPORTED.items() if "base" in e["checkpoint"])


@pytest.mark.parametrize(("field", "value", "named"), [
    ("checkpoint.seed", -1, "seed"), ("checkpoint.seed", "0", "seed"),
    ("checkpoint.sizes", {"num_hidden_layers": 0}, "sizes.num_hidden_layers"), ("checkpoint.base", "", "base"),
    ("checkpoint.repo", "r", "unknown repo"),
])
def test_a_mistyped_generated_checkpoint_is_refused_by_name(tmp_path: Path, field: str, value: Any, named: str) -> None:
    entries = copy.deepcopy(SUPPORTED)
    table, key = at(entries, f"{GENERATED}.{field}")
    table[key] = value
    assert named in refused("configuration-malformed", read, tmp_path, entries, GENERATED).detail


def test_an_entry_like_another_is_that_one_with_its_own_fields(tmp_path: Path) -> None:
    c = C.load(GENERATED)
    assert c == dataclasses.replace(C.load(NAME), name=GENERATED, world=c.world, checkpoint=c.checkpoint)
    other = next(n for n, e in SUPPORTED.items() if "like" in e and n != GENERATED)
    for like in ("no-such", other):
        entries = copy.deepcopy(SUPPORTED)
        entries[GENERATED]["like"] = like
        assert "is no entry of its own" in refused("configuration-malformed", read, tmp_path, entries, GENERATED).detail


def test_no_drafting_is_stated_as_none(tmp_path: Path) -> None:
    entries = copy.deepcopy(SUPPORTED)
    entries[NAME]["drafting"] = "none"
    assert read(tmp_path, entries).drafting is None


def test_a_card_is_read_from_its_data_sheet(tmp_path: Path) -> None:
    sku = SUPPORTED[NAME]["card"]
    sheet = tomllib.loads((C.CARDS / f"{sku}.toml").read_text())
    sheet["sm"]["count"]["value"] = 7
    (tmp_path / f"{sku}.toml").write_text(dump(sheet))
    assert C.card(sku, tmp_path).sms == 7
    assert C.card(sku, tmp_path).capability == (10, 3)
    sheet["arch"] = "sm103a"
    (tmp_path / f"{sku}.toml").write_text(dump(sheet))
    assert "sm103a" in refused("configuration-malformed", C.card, sku, tmp_path).detail
    del sheet["arch"]
    (tmp_path / f"{sku}.toml").write_text(dump(sheet))
    assert "arch" in refused("configuration-malformed", C.card, sku, tmp_path).detail


@pytest.mark.parametrize(("edit", "named"), [
    (lambda sheet: sheet.update(driver="B300"), "driver"),
    (lambda sheet: sheet.update(driver=[{"source": "a data sheet"}]), "driver"),
    (lambda sheet: sheet.update(sm=148), "sm"),
    (lambda sheet: sheet["sm"].update(count=148), "sm.count"),
])
def test_a_malformed_data_sheet_is_refused_by_name(tmp_path: Path, edit: Any, named: str) -> None:
    sku = SUPPORTED[NAME]["card"]
    sheet = tomllib.loads((C.CARDS / f"{sku}.toml").read_text())
    edit(sheet)
    (tmp_path / f"{sku}.toml").write_text(dump(sheet))
    assert f"card {sku}.{named}" in refused("configuration-malformed", C.card, sku, tmp_path).detail


def test_a_data_sheet_that_is_not_toml_is_refused(tmp_path: Path) -> None:
    (tmp_path / "toy.toml").write_text("kind = gpu\n")
    assert "toy.toml" in refused("configuration-malformed", C.card, "toy", tmp_path).detail


def test_a_data_sheet_of_another_card_is_refused(tmp_path: Path) -> None:
    sku = SUPPORTED[NAME]["card"]
    other = next(p for p in sorted(C.CARDS.glob("*.toml")) if p.stem != sku and "kind = \"gpu\"" in p.read_text())
    (tmp_path / f"{sku}.toml").write_text(other.read_text())
    refused("configuration-malformed", C.card, sku, tmp_path)


def build_ext() -> Any:
    path = ROOT / "adapters" / "vllm" / "serving_kernels" / "dsa_topk" / "build_ext.py"
    spec = importlib.util.spec_from_file_location("build_ext", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_configuration_names_the_selector_build_of_the_trees_sources(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    b = build_ext()
    digest = b.digest()
    named = {n: C.load(n).build.extensions["canonical-dsa-topk"] for n in SUPPORTED}
    assert set(named.values()) == {digest}, f"set each configuration's build.extensions canonical-dsa-topk to {digest}"
    patch = tmp_path / "selectors.patch"
    patch.write_bytes(b.PATCH.read_bytes() + b"\n")
    monkeypatch.setattr(b, "PATCH", patch)
    patched = b.digest()
    monkeypatch.setattr(b, "CUDA_FLAGS", (*b.CUDA_FLAGS, "-lineinfo"))
    assert len({digest, patched, b.digest()}) == 3


def test_a_build_names_the_digest_it_was_asked_for_though_torch_extends_the_flags_it_is_handed(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import torch.utils.cpp_extension as cpp

    b = build_ext()
    digest = b.digest()

    def load(name: str, extra_ldflags: list[str], build_directory: str, **_: Any) -> None:
        extra_ldflags += ["-lc10", "-ltorch"]
        (Path(build_directory) / f"{name}.so").write_bytes(b"built")

    monkeypatch.setattr(cpp, "load", load)
    monkeypatch.setattr(b, "sources", lambda src, dst: None)
    entry = b.build(tmp_path, b.card(SUPPORTED[NAME]["card"]), None)
    assert entry["digest"] == digest == b.digest()


def test_the_stock_build_is_vllms_cooperative_topk_unpatched_with_a_digest_of_its_own(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The plain arm's build compiles vLLM's cooperative top-k from the pinned files with no patch applied (the
    canonical selectors' patch changes the histogram header the cooperative one includes, so the two cannot share a
    tree), declares the op as the pin does, and is entered under its own name and digest; an --out of the other
    build's is refused."""
    import re
    import subprocess

    import torch.utils.cpp_extension as cpp

    b = build_ext()
    patched = set(re.findall(r"^diff --git a/(\S+) ", b.PATCH.read_text(), re.M))
    assert "csrc/libtorch_stable/topk_histogram_4096.cuh" in patched & set(b.STOCK_SOURCES)
    copied: list[dict[str, str]] = []
    monkeypatch.setattr(b, "copy", lambda src, dst, pinned: copied.append(pinned))
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail(f"the stock tree is patched: {a}"))
    (tmp_path / "tree" / "csrc" / "libtorch_stable").mkdir(parents=True)
    b.stock_sources(None, tmp_path / "tree")
    assert copied == [b.STOCK_SOURCES]
    assert (tmp_path / "tree" / b.STOCK_COMPILED[1]).read_bytes() == b.STOCK_BINDINGS.read_bytes()
    monkeypatch.undo()
    assert {rel: b.SOURCES[rel] for rel in b.STOCK_SOURCES if rel in b.SOURCES} == \
        {rel: h for rel, h in b.STOCK_SOURCES.items() if rel in b.SOURCES}
    assert "-DVLLM_ENABLE_COOPERATIVE_TOPK=1" in b.STOCK_DEFINES and b.STOCK_COMPILED[0].endswith("cooperative_topk.cu")
    loads: list[dict[str, Any]] = []

    def load(name: str, build_directory: str, **kw: Any) -> None:
        loads.append({"name": name, **kw})
        (Path(build_directory) / f"{name}.so").write_bytes(b"built")

    trees: list[str] = []
    monkeypatch.setattr(cpp, "load", load)
    monkeypatch.setattr(b, "sources", lambda src, dst: trees.append("patched"))
    monkeypatch.setattr(b, "stock_sources", lambda src, dst: trees.append("stock"))
    c = b.card(SUPPORTED[NAME]["card"])
    entry = b.build(tmp_path / "stock", c, None, stock=True)
    assert trees == ["stock"] and loads[0]["name"] == b.STOCK_NAME
    assert [Path(s).name for s in loads[0]["sources"]] == ["cooperative_topk.cu", "stock_bindings.cpp"]
    assert "-DVLLM_ENABLE_COOPERATIVE_TOPK=1" in loads[0]["extra_cflags"]
    assert entry["digest"] == b.stock_digest() != b.digest() and "patch_sha256" not in entry
    assert json.loads((tmp_path / "stock" / "manifest.json").read_text())["name"] == b.STOCK_NAME
    with pytest.raises(SystemExit, match="its own --out"):
        b.build(tmp_path / "stock", c, None)
    assert b.build(tmp_path / "canonical", c, None)["digest"] == b.digest() and trees == ["stock", "patched"]
