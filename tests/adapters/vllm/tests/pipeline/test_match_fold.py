"""The Program writer (`verity_vllm.pipeline.match_fold`): `_jsonable` leaves a document that `json` writes.  The instances'
stored form is the one the environment names, a result whose digest is not its Program's own is refused before a file is
written, and the Program written is the fold's own encoding under its digest, or else the one made here.  The instances' file
states each instance whole, its operands' references as runs or as progressions, and the access journal each entry's view and
references the same way, compressed at the level given."""
from __future__ import annotations

import dataclasses
import enum
import gzip
import json
import types

import pytest
from verity.circuits import codec
from verity.circuits.refs import Affine, Strided

from verity_vllm.observe import events as EV
from verity_vllm.pipeline import match_fold as MF
from verity_vllm.records import schema_ids


class _Colour(enum.IntEnum):
    RED = 2


class _Array:
    def tolist(self):
        return [1, 2]


class _Opaque:
    def __repr__(self):
        return "<opaque>"


def test_jsonable_keeps_json_s_own_values_and_turns_keys_tuples_arrays_and_anything_else_into_them():
    given = {1: (1, [2.5, None, True]), "s": "text", ("a", 1): _Colour.RED, "array": _Array(), "other": _Opaque(), "nested": {2: {3: (_Opaque(),)}}}
    made = MF._jsonable(given)
    assert made == {"1": [1, [2.5, None, True]], "s": "text", "('a', 1)": 2, "array": [1, 2], "other": "<opaque>", "nested": {"2": {"3": ["<opaque>"]}}}
    assert made["('a', 1)"] is _Colour.RED and json.loads(json.dumps(made)) == made


def test_the_instances_stored_form_is_runs_unless_the_environment_names_progressions_and_another_word_is_refused(monkeypatch):
    monkeypatch.delenv(MF.INSTANCES_FORM_ENV, raising=False)
    assert MF.instances_form() == "runs"
    for given, form in (("runs", "runs"), ("progressions", "progressions"), (" Progressions", "progressions"), ("", "runs")):
        monkeypatch.setenv(MF.INSTANCES_FORM_ENV, given)
        assert MF.instances_form() == form
    monkeypatch.setenv(MF.INSTANCES_FORM_ENV, "Neither")                        # the word is read in lower case
    with pytest.raises(SystemExit, match=rf"^{MF.INSTANCES_FORM_ENV}='neither': expected runs \| progressions$"):
        MF.instances_form()


def test_a_result_with_no_encoding_of_its_own_whose_digest_is_not_its_program_s_is_refused_and_nothing_is_written(tmp_path, monkeypatch):
    program, encoded = object(), []

    def encode_program(given):
        encoded.append(given)
        return {"encoded": True}

    monkeypatch.setattr(codec, "encode_program", encode_program)
    monkeypatch.setattr(codec, "program_digest", lambda descriptor: "ab" * 64 if descriptor == {"encoded": True} else "no")
    result = types.SimpleNamespace(program=program, digest="cd" * 64)
    with pytest.raises(SystemExit, match="^program.json digest abababababababab != fold digest cdcdcdcdcdcdcdcd$"):
        MF.persist_program(result, tmp_path, profile_name="stand_in", log_path=tmp_path / "log.jsonl.gz")
    assert encoded == [program] and list(tmp_path.iterdir()) == []


def _nodes(n):
    return types.SimpleNamespace(nodes=[object()] * n)


@pytest.mark.parametrize("own, stated, digest", [
    (True, "cd" * 64, "cd" * 64),                                               # the fold's encoding and digest: nothing is made again
    (True, None, "ab" * 64),                                                    # its encoding and no digest: the encoding's
    (False, "ab" * 64, "ab" * 64),                                              # no encoding of its own: made here, the digest the Program's
    (False, None, "ab" * 64),                                                   # neither
])
def test_the_program_written_is_the_fold_s_own_encoding_under_its_digest_or_else_the_one_made_here(tmp_path, monkeypatch, own, stated, digest):
    program, made = types.SimpleNamespace(root=types.SimpleNamespace(body=_nodes(5))), []

    def encode_program(given):
        made.append(("encoded", given))
        return {"encoded": "here"}

    def program_digest(given):
        made.append(("digested", given))
        return "ab" * 64

    monkeypatch.setattr(codec, "encode_program", encode_program)
    monkeypatch.setattr(codec, "program_digest", program_digest)
    monkeypatch.delenv(MF.INSTANCES_FORM_ENV, raising=False)
    descriptor = {"encoded": "by the fold"} if own else {"encoded": "here"}
    result = types.SimpleNamespace(program=program, body=_nodes(2), digest=stated, instances=[], **({"descriptor": descriptor} if own else {}))
    written = MF.persist_program(result, tmp_path, profile_name="stand_in", log_path=tmp_path / "log.jsonl.gz")
    assert made == [*([] if own else [("encoded", program)]), *([] if own and stated else [("digested", descriptor)])]
    text = (tmp_path / "program.json").read_text()
    assert text == json.dumps({"schema": MF.PROGRAM_SCHEMA, "profile": "stand_in", "log": str(tmp_path / "log.jsonl.gz"), "digest": digest,
                               "n_input_nodes": 3, "n_instances": 2, "program": descriptor, "params": [], "tp": None, "peers_layout": [],
                               "witness_layout": [], "supplied": {}}, separators=(",", ":"), sort_keys=True) + "\n"
    assert written["program"] == {"path": str(tmp_path / "program.json"), "bytes": len(text), "digest": digest, "n_input_nodes": 3}
    assert list(written) == ["program", "instances"] and sorted(p.name for p in tmp_path.iterdir()) == ["instances.jsonl", "program.json"]


def test_the_program_s_document_states_the_result_s_parameters_by_name_its_ranks_its_layouts_and_what_was_supplied(tmp_path, monkeypatch):
    monkeypatch.delenv(MF.INSTANCES_FORM_ENV, raising=False)
    stated = {"params": [("prompt_0", _Opaque()), ("weights", 7)], "tp": {"rank": 1, "world": 2}, "peers_layout": [("peers_0", (0, 1))],
              "witness_layout": ({"name": "schedule_0"},), "supplied": {"table": (1, 2)}}
    result = types.SimpleNamespace(program=types.SimpleNamespace(root=types.SimpleNamespace(body=_nodes(1))), body=_nodes(1), digest="cd" * 64,
                                   instances=[], descriptor={}, **stated)
    MF.persist_program(result, tmp_path, profile_name="stand_in", log_path="log")
    doc = json.loads((tmp_path / "program.json").read_text())
    assert {k: doc[k] for k in stated} == {"params": [["prompt_0", "<opaque>"], ["weights", "7"]], "tp": {"rank": 1, "world": 2},
                                           "peers_layout": [["peers_0", [0, 1]]], "witness_layout": [{"name": "schedule_0"}],
                                           "supplied": {"table": [1, 2]}}
    assert (doc["program"], doc["digest"], doc["n_input_nodes"], doc["n_instances"]) == ({}, "cd" * 64, 0, 1)


@dataclasses.dataclass
class _Window:
    """A view that is no `ViewDesc`."""
    lo: int
    hi: tuple


SEEN = EV.ViewDesc(alloc=3, offset=8, shape=(2, 5), strides=(5, 1), dtype="int64", device="cpu")
SEEN_STORED = {"alloc": 3, "offset": 8, "shape": [2, 5], "strides": [5, 1], "dtype": "int64", "device": "cpu"}
ROWS = Strided("n", 2, 0, 2, 4, 1, 6)                                           # node 2's leaves 0-1, 4-5 and 8-9: three runs, or one progression
ROWS_STORED = {"runs": [["n", 2, 0, 2], ["n", 2, 4, 6], ["n", 2, 8, 10]], "progressions": [["N", 2, 0, 2, 0, 4, 4, 3]]}
META = ("node", "step", "event", "resolution", "pattern", "spec", "row", "rows", "name", "hint", "request", "position")


def _node(*operands):
    return types.SimpleNamespace(args=[types.SimpleNamespace(refs=refs) for refs in operands])


@pytest.mark.parametrize("form", ["runs", "progressions"])
def test_the_instances_file_states_each_instance_whole_and_its_operands_references_in_the_stored_form(tmp_path, monkeypatch, form):
    monkeypatch.setenv(MF.INSTANCES_FORM_ENV, form)
    whole = {"node": 1, "step": 4, "event": 17, "resolution": "exact", "pattern": "Linear", "spec": "Mul", "row": 0, "rows": (0, 2), "name": "h.0",
             "hint": _Opaque(), "request": "r0", "position": 3}
    instances = [{**whole, "operand_roots": ["w", "b"], "collective": {"kind": "gather", "peers": (1,)}, "operand_views": [SEEN, _Window(1, (2, 3))],
                  "output_views": [{"alloc": 9}], "not a field of the record": 1},
                 {"node": 0, "step": 5, "operand_roots": [], "collective": {}},  # node 0 is a node; an empty list of roots or collective is left out
                 {"step": 6}]                                                    # an instance of no node
    result = types.SimpleNamespace(program=None, digest="cd" * 64, instances=instances, body=types.SimpleNamespace(nodes=[
        _node(Affine("p", 0, 3, 2)), _node(ROWS, Affine("n", 1, 5, 1))]))
    written = MF.persist_program(result, tmp_path, profile_name="stand_in", log_path="log")
    text = (tmp_path / "instances.jsonl").read_text()
    assert written == {"instances": {"path": str(tmp_path / "instances.jsonl"), "bytes": len(text), "n": 3, "operand_refs_form": form}}
    assert [p.name for p in tmp_path.iterdir()] == ["instances.jsonl"]         # a result with no Program and no access writes neither file
    absent = dict.fromkeys(META)
    stored = [
        {**whole, "rows": [0, 2], "hint": "<opaque>", "operand_roots": ["w", "b"], "collective": {"kind": "gather", "peers": [1]},
         "operand_views": [SEEN_STORED, {"lo": 1, "hi": [2, 3]}], "output_views": [{"alloc": 9}], "operand_refs": [ROWS_STORED[form], [["n", 1, 5, 6]]]},
        {**absent, "node": 0, "step": 5, "operand_views": [], "output_views": [], "operand_refs": [[["p", 0, 3, 5]]]},
        {**absent, "step": 6, "operand_views": [], "output_views": []}]
    schema = {"runs": schema_ids.REALIZED_INSTANCES_SCHEMA, "progressions": schema_ids.REALIZED_INSTANCES_PROGRESSIONS_SCHEMA}[form]
    head = {"schema": schema, "profile": "stand_in", "digest": "cd" * 64, "n_instances": 3,
            "note": "root-circuit node of instance k = n_input_nodes + k (program.json)", "requests": [], "operand_refs_form": form}
    assert text == json.dumps(head) + "\n" + "".join(json.dumps(line, separators=(",", ":")) + "\n" for line in stored)
    assert list(stored[0]) == [*META, "operand_roots", "collective", "operand_views", "output_views", "operand_refs"]
    assert schema_ids.REALIZED_INSTANCES_SCHEMA != schema_ids.REALIZED_INSTANCES_PROGRESSIONS_SCHEMA
    no_body = types.SimpleNamespace(program=None, digest=None, instances=[{"node": 1, "step": 4}], body=None)
    MF.persist_program(no_body, tmp_path, profile_name="stand_in", log_path="log")
    assert [json.loads(line) for line in (tmp_path / "instances.jsonl").read_text().splitlines()[1:]] == [
        {**absent, "node": 1, "step": 4, "operand_views": [], "output_views": []}]     # a result that holds no body states no references


@pytest.mark.parametrize("form", ["runs", "progressions"])
def test_the_access_journal_states_each_entry_s_view_and_references_in_the_stored_form_at_the_level_given(tmp_path, monkeypatch, form):
    monkeypatch.setenv(MF.INSTANCES_FORM_ENV, form)
    really_open, opened = gzip.open, []

    def gzip_open(path, mode, compresslevel):
        opened.append((path, mode, compresslevel))
        return really_open(path, mode, compresslevel=compresslevel)

    monkeypatch.setattr(gzip, "open", gzip_open)
    accesses = [{"kind": "alloc", "event": 1, "view": SEEN, "refs": None},
                {"kind": "read", "event": 2, "view": None, "refs": [("n", 2, 0, 2), ("p", 0, 3, 5)]},      # references that are runs already
                {"kind": "write", "event": 3, "refs": ROWS, 7: (1, _Opaque())}]                         # the fold's own; a key that is no string
    result = types.SimpleNamespace(program=None, digest="cd" * 64, instances=[], body=None, accesses=accesses)
    journal = tmp_path / "accesses.jsonl.gz"
    for given, level in (({}, 9), ({"journal_level": 1}, 1)):
        written = MF.persist_program(result, tmp_path, profile_name="stand_in", log_path="log", **given)
        assert list(written) == ["instances", "accesses"] and written["accesses"] == {"path": str(journal), "bytes": journal.stat().st_size, "n": 3}
        assert opened.pop() == (journal, "wt", level) and opened == []
        with really_open(journal, "rt") as f:
            text = f.read()
        stored = [{"kind": "alloc", "event": 1, "view": SEEN_STORED, "refs": None},
                  {"kind": "read", "event": 2, "view": None, "refs": [["n", 2, 0, 2], ["p", 0, 3, 5]]},  # runs they stay, in either form
                  {"kind": "write", "event": 3, "refs": ROWS_STORED[form], "7": [1, "<opaque>"]}]
        assert text == "".join(json.dumps(line, separators=(",", ":")) + "\n" for line in stored)
    journal.unlink()
    no_access: tuple[dict[str, object], ...] = ({}, {"accesses": None}, {"accesses": []})
    for none in no_access:
        quiet = types.SimpleNamespace(program=None, digest="cd" * 64, instances=[], body=None, **none)
        assert list(MF.persist_program(quiet, tmp_path, profile_name="stand_in", log_path="log")) == ["instances"] and not journal.exists()
    assert opened == []
