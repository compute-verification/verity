"""composite.py: onsite's and remote's case from their subprotocols' private cases and answers, in the formats the
composition's Lean reads (params and evidence canonical, the subprotocols in the order of their ids, the commitment `bind`
of their digests), the product's check run on it, and the output split so the public part holds no case's evidence or
params."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str((Path(__file__).resolve().parents[3] / "benchmarks" / "one_stage")))
import composite as C

SAMPLED = "verity/sampled-proofs/v1"
POUW = "verity/pouw/period/v1"
POLICY = "verity/inference-only/v0"
PEARL_PLUS = "verity/pouw/pearl-plus/v1"


def put(d: Path, id: str, params: dict, commitment: bytes, evidence: bytes, digest: bytes | None,
        blobs: list[str] | None = None, verdict: str = "undecided", reason: str | None = None) -> Path:
    d.mkdir(parents=True, mode=0o700)
    case = {"commitment": commitment.hex(), "evidence": evidence.hex(), "params": params}
    (d / "case.json").write_text(json.dumps(case | ({"blobs": blobs} if blobs else {})))
    (d / "answer.json").write_text(json.dumps({"commitment": digest.hex() if digest else None, "protocol": id,
                                               "reason": reason, "verdict": verdict}))
    return d


def outs(tmp_path: Path, name: str = "", tree: Path | None = None) -> list[str]:
    """The output directories, and ``--tree``: ``tree``, or a path that is no git checkout."""
    return ["--private-out", str(tmp_path / f"private{name}"), "--public-out", str(tmp_path / f"public{name}"),
            "--tree", str(tree or tmp_path / "no-tree")]


def git_tree(d: Path, guarantees: list[str], dirty: bool = False) -> Path:
    """A git checkout whose one commit holds a lock listing ``guarantees``; with ``dirty``, that lock then edited."""
    lock = d / C.LOCK
    lock.parent.mkdir(parents=True)
    lock.write_text(json.dumps({"deployed": [], "guarantees": {
        g: {"premises": {"assumptions": [], "domain": [], "open": ["P.Open"]}} for g in guarantees}}))
    git = ["git", "-C", str(d), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "lock"]):
        subprocess.run([*git, *args], check=True, capture_output=True)
    if dirty:
        lock.write_text("{}")
    return d


def no_tree(exe: str, product: str = "remote") -> list[str]:
    """What an accept's check prints after its verdict when ``--tree`` is no git checkout."""
    cites = C.CITES.get(product)
    return [f"RAN None clean=False sha512={hashlib.sha512(Path(exe).read_bytes()).hexdigest()} cites={cites}",
            f"NOT_ESTABLISHED {'the tree is no git checkout' if cites else 'the product cites no listed guarantee'}"]


def onsite_cases(tmp_path: Path, without: str | None = None) -> list[str]:
    """A case for each of onsite's subprotocols but ``without``, as ``--cases`` arguments."""
    args = []
    for n, id in enumerate(C.COMPONENTS["onsite"]):
        if id != without:
            args += ["--cases", str(put(tmp_path / f"p{n}", id, {}, bytes([n]), b"{}", bytes([n]) * 64))]
    return args


def policy(tmp_path: Path) -> Path:
    """The inference-only policy's case, accepted."""
    return put(tmp_path / "policy", POLICY, {"g": 1}, b"\x03", b"{}", b"\xcc" * 64, verdict="accept")


def lean(tmp_path: Path, line: dict, rc: int) -> str:
    """A stand-in for the product's Lean executable: prints ``line`` and its arguments, and exits ``rc``."""
    exe = tmp_path / "lean-check"
    exe.write_text(f"#!{sys.executable}\nimport json, sys\n"
                   f"print(json.dumps({line!r} | {{'args': sys.argv[1:]}}))\nsys.exit({rc})\n")
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    return str(exe)


def test_remote_case_orders_by_id_and_binds_the_digests(tmp_path):
    v1 = put(tmp_path / "v1", SAMPLED, {"delta": "1/100"}, b"\x01" * 3, b'{"e":1}', b"\xaa" * 64, ["/c.txt", "/p.bin"])
    pw = put(tmp_path / "pouw", POUW, {"k": 2}, b"\x02", b"{}", b"\xbb" * 64)
    assert C.main(["remote", "--cases", str(v1), "--cases", str(pw), "--cases", str(policy(tmp_path)),
                   *outs(tmp_path)]) == 0
    out = tmp_path / "private"
    assert (out / "params.json").read_bytes() == \
        b'{"components":[{"id":"verity/inference-only/v0","params":{"g":1}},' \
        b'{"id":"verity/pouw/period/v1","params":{"k":2}},' \
        b'{"id":"verity/sampled-proofs/v1","params":{"delta":"1/100"}}]}'
    body = ('{"components":[{"commitment":"' + "cc" * 64 + '","id":"verity/inference-only/v0"},{"commitment":"' +
            "bb" * 64 + '","id":"verity/pouw/period/v1"},{"commitment":"' + "aa" * 64 +
            '","id":"verity/sampled-proofs/v1"}]}')
    assert (out / "commitment.bin").read_bytes() == hashlib.sha512(b"verity/remote/v0\0" + body.encode()).digest()
    e = json.loads((out / "evidence.json").read_bytes())
    assert [x["id"] for x in e["components"]] == [POLICY, POUW, SAMPLED]
    assert e["components"][2] == {"commitment": "010101", "evidence": b'{"e":1}'.hex(), "id": SAMPLED,
                                  "params": {"delta": "1/100"}}
    assert (out / "blobs.txt").read_text() == "/c.txt\n/p.bin\n"


def test_a_development_composite_says_so_first_and_in_its_public_record(tmp_path, capsys):
    """``--development WHY`` (a composite on the served node, which claims no record) leads the verdict lines with
    ``DEVELOPMENT WHY`` and puts WHY in composite.json; without it neither says development."""
    v1 = put(tmp_path / "v1", SAMPLED, {}, b"\x01", b"{}", b"\xaa" * 64)
    why = "composed on the served node, which the prover controls"
    assert C.main(["remote", "--cases", str(v1), *outs(tmp_path), "--development", why]) == 0
    assert (tmp_path / "public" / "verdicts.txt").read_text().splitlines()[0] == f"DEVELOPMENT {why}"
    assert json.loads((tmp_path / "public" / "composite.json").read_text())["development"] == why
    assert f"DEVELOPMENT {why}" in capsys.readouterr().out
    assert C.main(["remote", "--cases", str(v1), *outs(tmp_path, "2")]) == 0
    assert "DEVELOPMENT" not in (tmp_path / "public2" / "verdicts.txt").read_text()
    assert "development" not in json.loads((tmp_path / "public2" / "composite.json").read_text())


def test_a_per_member_accept_that_missed_a_member_says_the_cite_does_not_cover_it(tmp_path):
    product = next(iter(C.CITES))
    tree = git_tree(tmp_path / "tree", [C.CITES[product]])
    members, partition = {"m0": {"block": 0}, "m1": {"block": 1}}, {"blocks": [[[0, 1], [1, 2]]]}
    for sample in ([1], [0, 1]):
        d, cases = tmp_path / f"sample{len(sample)}", []
        for n, id in enumerate(C.COMPONENTS[product]):
            params = {"form": "one-stage", "partition": partition, "proofs": {"members": members}} if id == SAMPLED else {}
            p = put(d / f"p{n}", id, params, bytes([n]), b"{}", bytes([n]) * 64, verdict="accept")
            if id == SAMPLED:
                a = json.loads((p / "answer.json").read_text())
                (p / "answer.json").write_text(json.dumps(a | {"public": {"bound": 1, "drawn": sample}}))
            cases += ["--cases", str(p)]
        assert C.main([product, *cases, *outs(d, tree=tree), "--exe", lean(d, {"verdict": "accept"}, 0)]) == 0
        ran = json.loads((d / "public" / "composite.json").read_bytes())["ran"]
        lines = (d / "public" / "verdicts.txt").read_text().splitlines()
        assert ran["cites"] == C.CITES[product]
        said = f"NOT_COVERED {SAMPLED} 1 of 2 members sampled: {C.CITES[product]} does not cover it"
        if len(sample) == 1:
            assert ran["not_covered"] == {"id": SAMPLED, "members": {"sampled": 1, "registered": 2}} and said in lines
        else:
            assert "not_covered" not in ran and not any(ln.startswith("NOT_COVERED") for ln in lines)


def test_a_two_level_accept_says_the_cite_does_not_cover_it_and_two_levels_are_not_yet_proved(tmp_path):
    product = next(iter(C.CITES))
    tree = git_tree(tmp_path / "tree", [C.CITES[product]])
    for levels in (1, 2):
        d, cases = tmp_path / f"levels-{levels}", []
        for n, id in enumerate(C.COMPONENTS[product]):
            p = put(d / f"p{n}", id, {"levels": levels} if id == SAMPLED else {}, bytes([n]), b"{}", bytes([n]) * 64,
                    verdict="accept")
            cases += ["--cases", str(p)]
        assert C.main([product, *cases, *outs(d, tree=tree), "--exe", lean(d, {"verdict": "accept"}, 0)]) == 0
        ran = json.loads((d / "public" / "composite.json").read_bytes())["ran"]
        lines = (d / "public" / "verdicts.txt").read_text().splitlines()
        assert ran["cites"] == C.CITES[product]
        said = f"NOT_COVERED {SAMPLED} 2 levels: {C.CITES[product]} does not cover it, two levels are not yet proved"
        if levels == 2:
            assert ran["not_covered"] == {"id": SAMPLED, "levels": 2} and said in lines
        else:
            assert "not_covered" not in ran and not any(ln.startswith("NOT_COVERED") for ln in lines)


def test_a_cases_dir_of_case_dirs_reads_each(tmp_path):
    put(tmp_path / "cases" / "v1", SAMPLED, {}, b"\x01", b"{}", b"\xaa" * 64)
    put(tmp_path / "cases" / "pouw", POUW, {}, b"\x02", b"{}", b"\xbb" * 64)
    assert C.main(["remote", "--cases", str(tmp_path / "cases"), *outs(tmp_path)]) == 0
    assert [c["id"] for c in json.loads((tmp_path / "private" / "params.json").read_bytes())["components"]] == [POUW, SAMPLED]


def test_onsite_takes_the_policy_as_one_of_its_subprotocols(tmp_path):
    assert C.main(["onsite", *onsite_cases(tmp_path), *outs(tmp_path)]) == 0
    out = tmp_path / "private"
    assert len((out / "commitment.bin").read_bytes()) == 64
    params = json.loads((out / "params.json").read_bytes())
    assert list(params) == ["components"]
    assert [c["id"] for c in params["components"]] == list(C.COMPONENTS["onsite"])
    assert POLICY in C.COMPONENTS["onsite"] and POLICY in C.COMPONENTS["remote"]
    assert "NOT_ESTABLISHED" not in (tmp_path / "public" / "verdicts.txt").read_text()


def test_a_case_whose_commitment_did_not_decode_stands_in_its_own_commitment(tmp_path):
    pw = put(tmp_path / "pouw", POUW, {}, b"\x05\x06", b"{}", None)
    assert C.piece(pw)["digest"] == b"\x05\x06"


def test_the_public_output_holds_no_evidence_and_no_params_bodies(tmp_path):
    secret = os.urandom(300)
    params = {"seed": os.urandom(48).hex()}
    v1 = put(tmp_path / "v1", SAMPLED, params, b"\x01" * 64, secret, b"\xaa" * 64, verdict="accept")
    pw = put(tmp_path / "pouw", POUW, {}, b"\x02", b'{"opening":"' + secret.hex().encode() + b'"}', b"\xbb" * 64)
    assert C.main(["remote", "--cases", str(v1), "--cases", str(pw), *outs(tmp_path),
                   "--exe", lean(tmp_path, {"verdict": "accept"}, 0)]) == 0
    public = b"".join(f.read_bytes() for f in sorted((tmp_path / "public").iterdir()))
    for e in (secret, secret.hex().encode(), params["seed"].encode()):
        assert not any(e[i:i + 16] in public for i in range(len(e) - 15))
    record = json.loads((tmp_path / "public" / "composite.json").read_bytes())
    assert [(c["id"], c["params_sha512"]) for c in record["cases"]] == [
        (POUW, hashlib.sha512(b"{}").hexdigest()), (SAMPLED, hashlib.sha512(C.canonical(params)).hexdigest())]
    assert [c["commitment"] for c in record["cases"]] == ["bb" * 64, "aa" * 64]
    priv = tmp_path / "private"
    assert stat.S_IMODE(priv.stat().st_mode) == 0o700
    assert all(stat.S_IMODE(f.stat().st_mode) == 0o600 for f in priv.rglob("*") if f.is_file())
    assert secret.hex() in (priv / "evidence.json").read_text()


def test_remote_v1_takes_pearl_plus_in_the_period_s_place_and_publishes_its_digest_not_its_commitment(tmp_path):
    """Pearl+'s commitment holds its passes' manifests, which name the salts files each pass kept (their paths, sizes and
    digests), and its evidence holds those salts, so both are witness: the public record names the digest its answer gives,
    holds none of the salts files' names, digests or contents, a public output holding the commitment is refused, and
    without its case remote-v1 names it missing."""
    salts = os.urandom(2 * 192)
    entry = {"path": "salts_t", "bytes": len(salts), "sha256": hashlib.sha256(salts).hexdigest()}
    commitment = C.canonical({"manifests": [{"salts_t": entry}], "record": "aa" * 64})
    evidence = json.dumps({"files": [{"salts_t": salts.hex()}]}).encode()
    pp = put(tmp_path / "pearlplus", PEARL_PLUS, {"draws": 3}, commitment, evidence, b"\xdd" * 64, verdict="accept")
    v1 = put(tmp_path / "v1", SAMPLED, {}, b"\x01" * 64, b"{}", b"\xaa" * 64, verdict="accept")
    io = policy(tmp_path)
    exe = lean(tmp_path, {"protocol": "verity/remote/v1", "verdict": "accept"}, 0)
    assert C.main(["remote-v1", "--cases", str(pp), "--cases", str(v1), "--cases", str(io), *outs(tmp_path),
                   "--exe", exe]) == 0
    params = json.loads((tmp_path / "private" / "params.json").read_bytes())
    assert [c["id"] for c in params["components"]] == list(C.COMPONENTS["remote-v1"]) == [POLICY, PEARL_PLUS, SAMPLED]
    public = b"".join(f.read_bytes() for f in sorted((tmp_path / "public").iterdir()))
    for e in (salts, salts.hex().encode(), entry["sha256"].encode()):
        assert not any(e[i:i + 16] in public for i in range(len(e) - 15))
    assert b"salts_t" not in public
    record = json.loads((tmp_path / "public" / "composite.json").read_bytes())
    assert (record["product"], record["missing"]) == ("verity/remote/v1", [])
    assert [c["commitment"] for c in record["cases"]] == ["cc" * 64, "dd" * 64, "aa" * 64]
    assert (tmp_path / "public" / "verdicts.txt").read_text().splitlines()[:4] == [
        f"PIECE {POLICY} accept", f"PIECE {PEARL_PLUS} accept", f"PIECE {SAMPLED} accept", "VERDICT verity/remote/v1 accept"]
    with pytest.raises(C.Leak, match="pouw/pearl-plus/v1's commitment"):
        C.check_public(b'{"x":"' + commitment.hex().encode() + b'"}', [C.piece(pp)])
    assert C.main(["remote-v1", "--cases", str(v1), "--cases", str(io), *outs(tmp_path, "2")]) == 0
    assert f"NOT_ESTABLISHED missing {PEARL_PLUS}\n" in (tmp_path / "public2" / "verdicts.txt").read_text()


def test_a_v2_answer_whose_query_is_a_digest_its_evidence_carries_stays_private(tmp_path):
    """SPOT's answer names its partition's digest as its profile's query, and its evidence carries that digest too; the
    public output holds the outcome only, so it passes the guard, and the answers are in the private directory whole."""
    partition = os.urandom(64).hex()
    evidence = json.dumps({"partition": partition, "sessions": ["s0"]}).encode()
    v1 = put(tmp_path / "v1", SAMPLED, {"partition": {"digest": partition}}, b"\x01" * 64, evidence, b"\xaa" * 64)
    profile = {"levels": [{"query": partition, "programs": [os.urandom(64).hex()], "units": 3}]}
    answer = {"commitment": "aa" * 64, "profile": profile, "protocol": SAMPLED, "public": None, "reason": None,
              "verdict": "accept"}
    (v1 / "answer.json").write_text(json.dumps(answer))
    pw = put(tmp_path / "pouw", POUW, {}, b"\x02", b"{}", b"\xbb" * 64, verdict="accept")
    exe = lean(tmp_path, {"profile": profile, "protocol": "verity/remote/v0", "verdict": "accept"}, 0)
    assert C.main(["remote", "--cases", str(v1), "--cases", str(pw), "--cases", str(policy(tmp_path)), *outs(tmp_path),
                   "--exe", exe]) == 0
    public = b"".join(f.read_bytes() for f in sorted((tmp_path / "public").iterdir()))
    for body in (partition.encode(), b"\"profile\"", b"\"query\"", b"\"programs\""):
        assert body not in public
    assert (tmp_path / "public" / "verdicts.txt").read_text().splitlines() == [
        f"PIECE {POLICY} accept", f"PIECE {POUW} accept", f"PIECE {SAMPLED} accept", "VERDICT verity/remote/v0 accept",
        *no_tree(exe), f"EXCEPTION {C.EXCEPTIONS[POLICY]}"]
    assert partition in (tmp_path / "private" / "pieces" / "0.answer.json").read_text()
    assert partition in (tmp_path / "private" / "answer.json").read_text()


def test_a_refusal_is_public_by_its_name_only(tmp_path):
    secret = os.urandom(100)
    v1 = put(tmp_path / "v1", SAMPLED, {}, b"\x01", secret, b"\xaa" * 64, verdict="reject",
             reason=f"proofs: unit opened {secret.hex()}")
    pw = put(tmp_path / "pouw", POUW, {}, b"\x02", secret, b"\xbb" * 64, verdict="reject",
             reason=f"unit {secret.hex()[:32]} opened")
    assert C.main(["remote", "--cases", str(v1), "--cases", str(pw), "--cases", str(policy(tmp_path)),
                   *outs(tmp_path)]) == 0
    assert (tmp_path / "public" / "verdicts.txt").read_text().splitlines() == [
        f"PIECE {POLICY} accept", f"PIECE {POUW} reject refused", f"PIECE {SAMPLED} reject proofs",
        f"EXCEPTION {C.EXCEPTIONS[POLICY]}"]
    assert secret.hex()[:16].encode() not in b"".join(f.read_bytes() for f in (tmp_path / "public").iterdir())


def test_the_private_out_may_not_lie_in_the_public_out(tmp_path):
    v1 = put(tmp_path / "v1", SAMPLED, {}, b"\x01", b"{}", b"\xaa" * 64)
    args = ["remote", "--cases", str(v1), "--public-out", str(tmp_path / "pub")]
    assert C.main([*args, "--private-out", str(tmp_path / "pub" / "x")]) == C.USAGE
    assert C.main([*args, "--private-out", str(tmp_path / "pub")]) == C.USAGE
    with pytest.raises(SystemExit) as e:
        C.main(["remote", "--cases", str(v1)])
    assert e.value.code == C.USAGE


def test_a_missing_case_is_left_out_and_lean_s_verdict_stands(tmp_path, capsys):
    v1 = put(tmp_path / "v1", SAMPLED, {}, b"\x01", b"{}", b"\xaa" * 64, verdict="accept")
    exe = lean(tmp_path, {"protocol": "verity/remote/v0", "verdict": "reject",
                          "reason": "params: verity/pouw/period/v1 is missing"}, 1)
    assert C.main(["remote", "--cases", str(v1), "--cases", str(policy(tmp_path)), *outs(tmp_path), "--exe", exe]) == 1
    assert [c["id"] for c in json.loads((tmp_path / "private" / "params.json").read_bytes())["components"]] == \
        [POLICY, SAMPLED]
    lines = (tmp_path / "public" / "verdicts.txt").read_text().splitlines()
    assert lines == [f"PIECE {POLICY} accept", f"PIECE {SAMPLED} accept", "NOT_ESTABLISHED missing verity/pouw/period/v1",
                     "VERDICT verity/remote/v0 reject params", *no_tree(exe), f"EXCEPTION {C.EXCEPTIONS[POLICY]}"]
    assert capsys.readouterr().out.splitlines()[1:8] == lines
    record = json.loads((tmp_path / "public" / "composite.json").read_bytes())
    assert record["missing"] == [POUW]
    assert record["verdict"] == {"id": "verity/remote/v0", "verdict": "reject", "refusal": "params"}
    assert record["exceptions"] == [C.EXCEPTIONS[POLICY]]
    assert "is missing" in (tmp_path / "private" / "answer.json").read_text()


def test_the_exit_code_is_lean_s_whatever_the_pieces_say(tmp_path):
    v1 = put(tmp_path / "v1", SAMPLED, {}, b"\x01", b"{}", b"\xaa" * 64, verdict="reject", reason="bad")
    pw = put(tmp_path / "pouw", POUW, {}, b"\x02", b"{}", b"\xbb" * 64, verdict="reject", reason="bad")
    for rc in (0, 1, 2):
        assert C.main(["remote", "--cases", str(v1), "--cases", str(pw), *outs(tmp_path, str(rc)),
                       "--exe", lean(tmp_path, {"verdict": "x"}, rc)]) == rc


def test_a_case_without_its_answer_is_missing(tmp_path):
    v1 = put(tmp_path / "v1", SAMPLED, {}, b"\x01", b"{}", b"\xaa" * 64)
    pw = put(tmp_path / "pouw", POUW, {}, b"\x02", b"{}", b"\xbb" * 64)
    (pw / "answer.json").unlink()
    assert C.main(["remote", "--cases", str(v1), "--cases", str(pw), "--cases", str(policy(tmp_path)),
                   *outs(tmp_path)]) == 0
    assert "NOT_ESTABLISHED missing verity/pouw/period/v1\n" in (tmp_path / "public" / "verdicts.txt").read_text()


def test_onsite_without_the_policy_leaves_it_out_for_lean_to_refuse(tmp_path):
    assert C.main(["onsite", *onsite_cases(tmp_path, without=POLICY), *outs(tmp_path)]) == 0
    params = json.loads((tmp_path / "private" / "params.json").read_bytes())
    assert POLICY not in [c["id"] for c in params["components"]]
    assert "NOT_ESTABLISHED missing verity/inference-only/v0\n" in (tmp_path / "public" / "verdicts.txt").read_text()


def test_the_check_runs_the_products_executable_on_the_private_files_and_blobs(tmp_path):
    v1 = put(tmp_path / "v1", SAMPLED, {}, b"\x01", b"{}", b"\xaa" * 64, ["/blob"])
    pw = put(tmp_path / "pouw", POUW, {}, b"\x02", b"{}", b"\xbb" * 64)
    assert C.main(["remote", "--cases", str(v1), "--cases", str(pw), *outs(tmp_path),
                   "--exe", lean(tmp_path, {"verdict": "undecided"}, 2)]) == 2
    priv = tmp_path / "private"
    got = json.loads((priv / "answer.json").read_text())
    assert got["args"] == ["check", str(priv / "params.json"), str(priv / "commitment.bin"),
                           str(priv / "evidence.json"), "/blob"]


def remote_accepted(tmp_path: Path, tree: Path, verdict: str = "accept", rc: int = 0,
                    evidence: bytes = b"{}") -> tuple[int, dict, list[str]]:
    v1 = put(tmp_path / "v1", SAMPLED, {}, b"\x01", evidence, b"\xaa" * 64, verdict="accept")
    pp = put(tmp_path / "pearlplus", PEARL_PLUS, {}, b"\x02", b"{}", b"\xbb" * 64, verdict="accept")
    exe = lean(tmp_path, {"protocol": "verity/remote/v1", "verdict": verdict}, rc)
    got = C.main(["remote-v1", "--cases", str(v1), "--cases", str(pp), "--cases", str(policy(tmp_path)),
                  *outs(tmp_path, tree=tree), "--exe", exe])
    record = json.loads((tmp_path / "public" / "composite.json").read_bytes())
    return got, record, (tmp_path / "public" / "verdicts.txt").read_text().splitlines()


def test_an_accept_records_its_commit_its_executable_and_the_listed_guarantee_it_cites(tmp_path):
    tree = git_tree(tmp_path / "tree", [C.CITES["remote-v1"]])
    rc, record, lines = remote_accepted(tmp_path, tree)
    commit = subprocess.run(["git", "-C", str(tree), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    verifier = hashlib.sha512((tmp_path / "lean-check").read_bytes()).hexdigest()
    assert rc == 0
    assert record["ran"] == {"commit": commit, "clean": True, "verifier_sha512": verifier,
                             "cites": C.CITES["remote-v1"], "lock": {"listed": True, "deployed": False, "open": ["P.Open"]}}
    assert not any(ln.startswith(("NOT_ESTABLISHED", "UNCITED")) for ln in lines)


def test_the_tree_s_commit_is_public_though_spot_s_evidence_holds_it(tmp_path):
    """SPOT's evidence holds the commit its challenger is pinned at, which is the tree's where one checkout runs both.
    The record's ``ran`` names that commit wherever the evidence holds it, here on the guard's stride; the same bytes
    are still refused in a public output that has them from no such source."""
    tree = git_tree(tmp_path / "tree", [C.CITES["remote-v1"]])
    commit = subprocess.run(["git", "-C", str(tree), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    rc, record, lines = remote_accepted(tmp_path, tree, evidence=b'{"pinned":"'.rjust(C.WINDOW) + commit.encode() + b'"}')
    assert rc == 0 and record["ran"]["commit"] == commit
    assert any(ln.startswith(f"RAN {commit} ") for ln in lines)
    with pytest.raises(C.Leak, match="sampled-proofs/v1's evidence"):
        C.check_public(commit.encode(), [C.piece(tmp_path / "v1")])


def test_an_accept_whose_commit_s_lock_lists_no_cited_guarantee_exits_uncited(tmp_path):
    rc, record, lines = remote_accepted(tmp_path, git_tree(tmp_path / "tree", ["Other.Guarantee"]))
    assert rc == C.UNCITED
    assert record["ran"]["lock"]["listed"] is False
    assert lines[-2] == f"UNCITED {C.LOCK} at {record['ran']['commit']} lists no {C.CITES['remote-v1']}"


def test_a_reject_keeps_lean_s_code_whatever_the_lock_lists(tmp_path):
    rc, _, lines = remote_accepted(tmp_path, git_tree(tmp_path / "tree", []), "reject", 1)
    assert rc == 1 and not any(ln.startswith("UNCITED") for ln in lines)


def test_an_accept_on_a_tree_that_isn_t_its_commit_is_not_established(tmp_path):
    rc, record, lines = remote_accepted(tmp_path, git_tree(tmp_path / "tree", [C.CITES["remote-v1"]], dirty=True))
    assert rc == 0 and record["ran"]["clean"] is False
    assert f"NOT_ESTABLISHED the tree's tracked files differ from {record['ran']['commit']}" in lines


def test_onsite_cites_no_listed_guarantee(tmp_path):
    tree = git_tree(tmp_path / "tree", [C.CITES["remote-v1"]])
    assert C.main(["onsite", *onsite_cases(tmp_path), *outs(tmp_path, tree=tree),
                   "--exe", lean(tmp_path, {"verdict": "accept"}, 0)]) == 0
    record = json.loads((tmp_path / "public" / "composite.json").read_bytes())
    assert record["ran"]["cites"] is None and record["ran"]["lock"] is None
    assert "NOT_ESTABLISHED the product cites no listed guarantee" in \
        (tmp_path / "public" / "verdicts.txt").read_text().splitlines()


def test_the_products_ids_are_the_domains_constants():
    """composite.py imports the standard library alone, so it spells each product's protocol id; these are
    `verity.commitments.domains`'."""
    from verity.commitments import domains as DM
    assert C.PRODUCTS == {"onsite": DM.ONSITE_PROTOCOL, "remote": DM.REMOTE_PROTOCOL, "remote-v1": DM.REMOTE_V1_PROTOCOL}


#: Each product's Lean verifier, and which of that file's `components` lists is the product's.
LEAN = {"onsite": ("verity/protocols/onsite/verifier/lean/CoreOnsiteComposition.lean", 0),
        "remote": ("verity/protocols/remote/verifier/lean/CoreRemoteComposition.lean", 0),
        "remote-v1": ("verity/protocols/remote/verifier/lean/CoreRemoteComposition.lean", 1)}


def test_each_product_s_components_are_its_lean_verifier_s():
    """composite.py spells each product's subprotocols too; they are the ids, in order, that the product's Lean
    verifier's `#guard` pins its `components` to."""
    root = Path(__file__).resolve().parents[3]
    assert set(C.COMPONENTS) == set(LEAN)
    for product, (path, nth) in LEAN.items():
        guard = r"^#guard components\.map \(·\.id\) ==\s*\[(.*?)\]"
        pinned = re.findall(guard, (root / path).read_text(), re.M | re.S)
        assert len(pinned) > nth, f"{path} pins fewer `components` lists: read {product}'s ids where they now are"
        assert list(C.COMPONENTS[product]) == re.findall(r'"([^"]*)"', pinned[nth]), product
