"""The Lean packages in the tree (AGENTS.md "Lean"): each is audited (a `lean-audit.json` beside its lakefile, which `check`'s
`lean-audit` step reads), and all of them build with one toolchain and one Mathlib, so a bump is one change to all of them."""
from __future__ import annotations

import functools
import importlib.util
import itertools
import json
import os
import re
import tomllib
import warnings
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import pytest

ROOT = Path(__file__).resolve().parents[1]
SKIP = {".lake", ".git", ".venv", "node_modules", "__pycache__"}
#: the Lean tools' test fixtures, which no audit reads (`modules.FIXTURES`): trees laid out as this one's, roots and all
FIXTURES = ROOT / "tests/tools/verity/lean/fixtures"


def lake_packages(fixtures: bool = False) -> list[Path]:
    out = []
    for d, dirs, files in os.walk(ROOT):
        dirs[:] = sorted(x for x in dirs if x not in SKIP)
        if ("lakefile.toml" in files or "lakefile.lean" in files) and (fixtures or not Path(d).is_relative_to(FIXTURES)):
            out.append(Path(d))
    return out


def test_every_lake_package_is_audited():
    pkgs = lake_packages()
    assert len(pkgs) >= 3
    missing = [str(p.relative_to(ROOT)) for p in pkgs if not (p / "lean-audit.json").exists()]
    assert not missing, f"Lake packages without a lean-audit.json (tools/verity/lean/README.md): {missing}"


def test_every_package_module_is_a_module():
    """Every in-tree package's Lean is on Lean's module system (`tools/verity/lean/modules.py`), so an importer rebuilds
    only when what a module exports changes, never for a proof's body."""
    spec = importlib.util.spec_from_file_location("lean_modules", ROOT / "tools" / "verity" / "lean" / "modules.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    tracked = m.tracked()
    files = m.modules([], tracked)
    assert len(files) > 1000, len(files)
    left = [f for f in files if not m.is_module((ROOT / f).read_text())]
    assert not left, "not on Lean's module system; port each with `python3 tools/verity/lean/modules.py FILE`:\n  " + \
        "\n  ".join(left)
    lakefiles = m.lake_option_missing(tracked)
    assert not lakefiles, f"without `{m.LAKE_OPTION}` under [leanOptions], so a public statement's proofs become auxiliary " \
        "theorems and its lock records move; add it with `python3 tools/verity/lean/modules.py PACKAGE`:\n  " + \
        "\n  ".join(lakefiles)


def test_no_lakefile_names_the_setting_lake_reads_before_the_environment():
    """`check.py`'s builds (`lake_env`) and the suites' uncached runs (`suites.py`'s `UNCACHED_ENV`) turn Lake's artifact
    cache off by `LAKE_ARTIFACT_CACHE` alone. That is enough while no lakefile names `enableArtifactCache`, a package's own
    setting, which Lake reads before the environment. The Lean tools' fixtures are held to it too: their tests build them."""
    pkgs = lake_packages(fixtures=True)
    assert any(p.is_relative_to(FIXTURES) for p in pkgs), "the walk reached no fixture's lakefile"
    named = [str(f.relative_to(ROOT)) for p in pkgs for f in (p / "lakefile.toml", p / "lakefile.lean")
             if f.exists() and "enableArtifactCache" in f.read_text()]
    assert not named, (
        f"{', '.join(named)}: names `enableArtifactCache`, which Lake reads before `LAKE_ARTIFACT_CACHE`: where a package "
        "turns it on, its build reads and writes a cache whatever the variable says. Two places turn Lake's cache off by "
        "the variable alone: `lake_env` in tools/verity/lean/check.py and `UNCACHED_ENV` in tools/check/suites.py. "
        "Leave the setting out, or in the same change give both what `build` in tools/verity/lean/lean_changed.py gives a "
        "build outside the sandbox: a `LAKE_CACHE_DIR` naming an empty directory of the command's own, removed after it.")


def test_one_toolchain():
    """The jobs' base image installs the same one."""
    pins = {str(p.relative_to(ROOT)): (p / "lean-toolchain").read_text().strip() for p in lake_packages()}
    image = ROOT / "tools/research/src/research/pods/nebius/image/Dockerfile"
    pins[str(image.relative_to(ROOT))] = re.search(r"^ARG LEAN_TOOLCHAIN=(\S+)", image.read_text(), re.MULTILINE).group(1)
    assert len(set(pins.values())) == 1, pins


def test_one_mathlib():
    revs = {}
    for p in lake_packages():
        manifest = p / "lake-manifest.json"
        if manifest.exists():
            for dep in json.loads(manifest.read_text())["packages"]:
                if dep["name"] == "mathlib":
                    revs[str(p.relative_to(ROOT))] = dep["rev"]
    assert revs and len(set(revs.values())) == 1, revs


#: the size of each lock's `unwitnessed`, as the regeneration that recorded every guarantee's premises left it: the
#: guarantees stating what an acceptance means, or an exclusion's bound, that have no `honest` and `nontrivial` witnesses
#: (`check.py`'s `witness_failures`)
# security's list: Flock.SecurityProofs.SpotExfilTwo, SpotKSTwo and SpotOneWaitTwo and NetTiming.SecurityProofs.PooledLeakCarried carry
# their nontrivial witnesses; their honest ones are due with the two-stage layout and the deployed check pinning CheckedUnique;
# Flock.SecurityProofs.SessionLoopZKAnyDeployed carries its honest one, and its nontrivial one is due with the lemma
# restated at the deployed session its domain hypothesis fixes
UNWITNESSED = {"security": 173, "security/Properties": 160, "verity/protocols/proof/flock/verifier": 7}


def test_the_unwitnessed_list_only_shrinks():
    """A lock's `unwitnessed` grows only by an exemption soundness rules, with its reason. A new guarantee of what an
    acceptance means, and one whose statement changed, carries its witnesses instead; when a guarantee gets them, its
    entry goes, and its lock's number here comes down with it (`_held`)."""
    _held("UNWITNESSED", UNWITNESSED, {_rel(p): len(_lock(p).get("unwitnessed", {})) for p in lake_packages()},
          "`unwitnessed`", "give the guarantee you added its `honest` and `nontrivial` witnesses under `witnesses` "
          "(check.py's failure names both) instead; an exemption is soundness's ruling, which raises this cap in its PR")


#: the count of each lock's `unwitnessed` entries that exempt both witnesses with no reason (a bare hash, or {type_hash,
#: unfolded_hash}), carried from before {type_hash, why} was the form: each owner gives its guarantee a witness, a
#: reason or its removal from the listed guarantees
UNREASONED = {"security": 162, "security/Properties": 141, "verity/protocols/proof/flock/verifier": 7}


def test_no_exemption_is_written_without_a_reason():
    """No `unwitnessed` entry is added without its `why`: a whole exemption is {type_hash, why}, the reason its owner's
    on soundness's word, and the entries carried without one only go (`_held`; the lock run lowers the cap and never
    raises it, `lean_audit.NEVER_RAISED`). A merge that dropped a carried entry writes it back as it was."""
    spec = importlib.util.spec_from_file_location("lean_audit", ROOT / "tools" / "verity" / "lean" / "lean_audit.py")
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    count = audit.LOCK_CAPS["UNREASONED"]
    _held("UNREASONED", UNREASONED, {_rel(p): count(_lock(p)) for p in lake_packages()},
          "`unwitnessed` without a reason", "write the exemption as {\"type_hash\": …, \"why\": \"its owner's reason\"} "
          "on soundness's word, never a bare hash or {type_hash, unfolded_hash} alone, or give the guarantee its "
          "`honest` and `nontrivial` witnesses")


def test_the_trust_base_is_one_list():
    """Every lock that names a trust base (`trust.base`, tools/verity/lean/README.md) names the same one, each premise
    with the same trust assumption, so no package's deployed guarantees count a premise as trusted that another's count
    in their gap; a premise one guarantee alone may rest on is its own (`trust.extra`)."""
    bases = {_rel(p): _lock(p)["trust"]["base"] for p in lake_packages() if "trust" in _lock(p)}
    assert "security" in bases and len({json.dumps(b, sort_keys=True) for b in bases.values()}) == 1, bases


def test_the_randomness_assumption_cites_this_toolchain():
    """A3 (Flock soundness's `ASSUMPTIONS.md`, `Assumptions.UniformRandomBytes` in `Definitions/Assumptions/Flock.lean`)
    cites what the toolchain's runtime reads for `IO.getRandomBytes` (`lean_io_get_random_bytes`), so a toolchain bump
    fails here until someone re-reads it and updates the citation."""
    security = ROOT / "security"
    version = (security / "Proofs/lean-toolchain").read_text().strip().rpartition(":")[2]
    for doc in ("Proofs/Flock/Soundness/ASSUMPTIONS.md", "Definitions/Assumptions/Flock.lean"):
        assert f"Lean {version}'s runtime" in (security / doc).read_text(), doc


def _module_roots(pkg: Path):
    """(source directory, root module) for each library and executable of `pkg`, as Lake resolves them."""
    cfg = tomllib.loads((pkg / "lakefile.toml").read_text())
    src = pkg / cfg.get("srcDir", ".")
    for lib in cfg.get("lean_lib", []):
        for r in lib.get("roots", [lib["name"]]) + [g.rstrip("+*").rstrip(".") for g in lib.get("globs", [])]:
            yield (src / lib.get("srcDir", ".")).resolve(), r
    for exe in cfg.get("lean_exe", []):
        yield (src / exe.get("srcDir", ".")).resolve(), exe.get("root", exe["name"])


def test_lean_module_roots_are_disjoint():
    """No module name is claimed from two source directories, by two packages or by one. Lake resolves an import by name
    across every library in the workspace and doesn't report a duplicate: a library whose roots overlap another's builds
    the other's module from its own directory, without a warning. Within one package, roots in different source
    directories may share a namespace but not nest (`Pouw.Protocol` and `Pouw.Guarantees` may; `Pouw` and
    `Pouw.Guarantees` may not). Across packages they may not even share a first component: with `Pk.A` in one package
    and `Pk.B` in another, `lake build` passes but `lake env lean` looks for every `Pk.*` under the first package's
    build directory and fails to find `Pk.B`."""
    claims = []
    for pkg in lake_packages():
        assert (pkg / "lakefile.toml").exists(), f"{pkg.relative_to(ROOT)}: only a lakefile.toml can be read here"
        claims += [(pkg, src, root) for src, root in _module_roots(pkg)]

    def nested(a: str, b: str) -> bool:
        a, b = a.split("."), b.split(".")
        return a[: len(b)] == b or b[: len(a)] == a

    def clash(x, y) -> bool:
        if x[0] != y[0]:
            return x[2].split(".")[0] == y[2].split(".")[0]
        return x[1] != y[1] and nested(x[2], y[2])

    clashes = [f"{x[2]} ({x[0].relative_to(ROOT)}, {x[1].relative_to(ROOT)}) and "
               f"{y[2]} ({y[0].relative_to(ROOT)}, {y[1].relative_to(ROOT)})"
               for x, y in itertools.combinations(claims, 2) if clash(x, y)]
    assert len(claims) >= 10
    assert not clashes, clashes


def test_every_record_merges_with_the_driver():
    """`.gitattributes` sends every `lean-audit.json` to `tools/verity/lean/merge.py`, and the unread ratchet's caps to its
    `--limits` driver, and each record's `reads` digests are the ones the driver recomputes from their definitions."""
    spec = importlib.util.spec_from_file_location("lean_merge", ROOT / "tools" / "verity" / "lean" / "merge.py")
    merge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(merge)
    attributes = (ROOT / ".gitattributes").read_text().splitlines()
    assert f"lean-audit.json merge={merge.NAME}" in attributes
    assert f"tools/verity/lean/{merge.UNREAD_CAPS} merge={merge.LIMITS}" in attributes
    stale = [f"{p.relative_to(ROOT)}: {m}" for p in lake_packages()
             for m, g in json.loads((p / "lean-audit.json").read_text()).get("reads", {}).items()
             if g["digest"] != merge.A.module_digest(merge.A.definitions(g))]
    assert not stale, (f"reads digests that are not the SHA-256 of their definitions (`python tools/verity/lean/merge.py --normalize "
                       f"FILE` recomputes them): {stale}")


def test_every_fetching_package_has_a_pinned_bundle():
    """A Lake package that fetches dependencies has a bundle in `lean-deps.json` for its manifest's fetched entries and its
    toolchain (`deps_key`), which is what `check`'s preflight on node 1 restores; without one main's full check can't start.
    A change to a fetched entry needs its pin: a cold `lean_audit.py --export` run, then `--pin RUN`; a
    `path` entry changes no key."""
    spec = importlib.util.spec_from_file_location("lean_audit", ROOT / "tools" / "verity" / "lean" / "lean_audit.py")
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    pinned = json.loads((ROOT / audit.PIN).read_text())["deps"]
    missing = [f"{p.relative_to(ROOT)} ({k[:12]})" for p in lake_packages() if (k := audit.deps_key(p)) and k not in pinned]
    assert not missing, f"Lake packages whose dependencies {audit.PIN} pins no bundle for: {missing}"


#: a fresh pin of PKG's bundle: an audit of this tree bundles the dependencies its build left, then `--pin` pins that run's;
#: the run asks what PKG's audit asks
REPIN = ("research run --on auto --mem-gb \"$(python3 tools/verity/lean/check.py --ask --build PKG)\" --project verity "
         "--source . --cwd clone -- bash -c 'python3 "
         "tools/verity/lean/lean_audit.py --out \"$OUT/audit\" --export \"$OUT/lean-deps\" --package PKG', then "
         "`python3 tools/verity/lean/lean_audit.py --pin RUN` where the store's remote is configured")


def unbundled(imports: dict[str, list[str]], listed: dict[str, dict[str, list[str]]], local: set[str]) -> list[str]:
    """`FILE: MODULE (PACKAGE)` for each import of ``imports`` ({file: the modules it imports}) from a fetched package of
    ``listed`` (a pin's `modules`) that its bundle doesn't hold built. A root the tree's own modules have (``local``) is the
    tree's, whatever a fetched package's checkout has at its top."""
    owner = {r: n for n, m in listed.items() for r in m["roots"] if r not in local}
    built = {m for v in listed.values() for m in v["built"]}
    return sorted(f"{f}: {m} ({owner[m.split('.')[0]]})" for f, ms in imports.items() for m in ms
                  if m.split(".")[0] in owner and m not in built)


def test_every_import_from_a_fetched_package_is_in_its_pinned_bundle():
    """A bundle holds a fetched package outside Mathlib's cache built only as far as the tree imported it when it was
    exported (Lake builds only what a build imports), and a node without a warm copy has the bundle alone: the Lean check's
    module runner mounts it read-only, so an import beyond it is an error there, not a build. Each import of a package's
    sources, and of those of the packages it requires by path, from such a package is one its pin lists built (`modules`,
    from `lean_audit.py --export`). Direct imports suffice: Lake built each one's own imports with it."""
    audit = _load("lean_audit", ROOT / "tools" / "verity" / "lean" / "lean_audit.py")
    headers = _load("lean_headers", ROOT / "tools" / "verity" / "lean" / "headers.py")
    pinned = json.loads((ROOT / audit.PIN).read_text())["deps"]
    files = _lean_files()
    local = {headers.components(r)[0] for p in lake_packages() for _, r in _module_roots(p)}
    imports = {f: [headers.name(i.module) for i in h.imports] if (h := headers.header(_text(f))) else [] for f in files}
    bad = []
    for pkg in lake_packages():
        if (k := audit.deps_key(pkg)) is None or k not in pinned:
            continue
        if "modules" not in pinned[k]:
            bad.append(f"{_rel(pkg)}: its bundle {k[:12]} lists no modules")
            continue
        builds = {pkg, *(ROOT / d for d in audit.path_deps(_rel(pkg)))}
        bad += [f"{_rel(pkg)}: {u}" for u in unbundled({_rel(f): ms for f, ms in imports.items() if files[f] in builds},
                                                     pinned[k]["modules"], local)]
    assert not bad, (f"imports that {audit.PIN}'s bundles don't hold built, which a node without a warm copy can't build; "
                     f"re-pin each PACKAGE named: {REPIN}:\n  " + "\n  ".join(bad))


def test_an_import_its_bundle_does_not_hold_built_is_named():
    """`unbundled` on a toy pin: an import of a fetched package's module that isn't built is named with its package, also
    of a package nothing was built of; a built one, a module of Mathlib's cache (no listed root) and a root the tree's own
    modules have are not."""
    listed = {"Arklib": {"roots": ["ArkLib"], "built": ["ArkLib.A"]}, "VCVio": {"roots": ["VCVio", "Proofs"], "built": []}}
    imports = {"P/X.lean": ["ArkLib.A", "ArkLib.B", "Mathlib.Data.Nat", "Proofs.Y"], "P/Z.lean": ["VCVio.C"]}
    assert unbundled(imports, listed, {"Proofs"}) == ["P/X.lean: ArkLib.B (Arklib)", "P/Z.lean: VCVio.C (VCVio)"]


SECURITY = ROOT / "security"
PROOFS = SECURITY / "Proofs"


def _requires(pkg: Path) -> list[dict]:
    return tomllib.loads((pkg / "lakefile.toml").read_text()).get("require", []) if (pkg / "lakefile.toml").exists() else []


def test_security_package_requires_only_mathlib():
    """The security analysis's trusted text (`security`: the spec, Definitions) is what every guarantee is stated
    in, so it requires nothing of the repository and no ArkLib: a path dependency here would put a component or a proof
    under every guarantee."""
    assert SECURITY in lake_packages()
    assert [r["name"] for r in _requires(SECURITY)] == ["mathlib"]


def test_proofs_require_the_security_package():
    """The proofs (`security/Proofs`, srcDir `..`) prove what `security` states, so they require it by path."""
    assert PROOFS in lake_packages()
    paths = {(PROOFS / r["path"]).resolve() for r in _requires(PROOFS) if "path" in r}
    assert SECURITY in paths
    assert tomllib.loads((PROOFS / "lakefile.toml").read_text()).get("srcDir") == ".."


def test_code_never_requires_the_security_analysis():
    """Code (Flock's verifier, the PoUS grader, the network attester's program) stays with its component and never imports
    `security/`: the analysis reads the code, never the reverse."""
    code = [pkg for pkg in lake_packages() if not pkg.is_relative_to(SECURITY) and not pkg.is_relative_to(ROOT / "tools")]
    assert code, "no code packages outside security"
    bad = [f"{pkg.relative_to(ROOT)} requires {(pkg / r['path']).resolve().relative_to(ROOT)}"
           for pkg in code for r in _requires(pkg) if "path" in r and (pkg / r["path"]).resolve().is_relative_to(SECURITY)]
    assert not bad, bad


def test_every_upstream_watch_is_scanned():
    """The audit's upstream pass reads only a lock's `scan` packages, so a `watch` list with nothing to scan checks none of
    its entries and passes (a lock that loses its `scan` silently stops watching). Each lock that
    watches a dependency for its assumptions scans one, and the proofs' lock scans ArkLib."""
    bare = [str(p.relative_to(ROOT)) for p in sorted(ROOT.rglob("lean-audit.json")) if ".lake" not in p.parts
            and (up := json.loads(p.read_text()).get("upstream", {})).get("watch") and not up.get("scan")]
    assert not bare, bare
    assert "Arklib" in json.loads((PROOFS / "lean-audit.json").read_text())["upstream"]["scan"]


def test_every_open_conjecture_names_a_test_that_exists():
    """An open entry of a lock's `shape.conjectures` names its falsification test as a pytest node id, `PATH::NAME` from
    the repository's root, and that file defines the test, so each conjecture's test runs."""
    bad = []
    for p in sorted(ROOT.rglob("lean-audit.json")):
        if ".lake" in p.parts:
            continue
        for name, c in json.loads(p.read_text()).get("shape", {}).get("conjectures", {}).items():
            if c.get("status") != "open":
                continue
            path, _, test = str(c.get("test", "")).partition("::")
            node = test.split("[")[0]
            if not (ROOT / path).is_file() or not re.search(rf"^def {re.escape(node)}\(", (ROOT / path).read_text(), re.M):
                bad.append(f"{p.relative_to(ROOT)}: {name}'s test {c.get('test')!r} is not PATH::NAME of a test in the tree")
    assert not bad, bad


#: the size of each lock's `shape.inline`, in premises: the inline hypotheses lock-listed guarantees took that are neither
#: a named assumption, another listed guarantee's statement nor a plain range when the inline rule came (`check.py`'s
#: `inline_failures`), with those the PRs queued then brought and those `main` landed before the rule reached them, less
#: the 398 premises of the lemmas and completeness theorems the lock stopped listing and the guarantees deleted with the
#: falsified conjectures they rest on; a renamed or restated premise counts twice, under both texts, until `--update`
#: drops the one no tree prints
INLINE = {"security": 720, "security/Properties": 132, "verity/protocols/proof/flock/verifier": 6}


def test_the_inline_list_only_shrinks():
    """A lock's `shape.inline` never grows: a guarantee's new inline hypothesis is named as an assumption or stated as
    another listed guarantee's conclusion instead; when a grandfathered one is named, or a renamed one's old text is no
    longer printed, `--update` drops its entry, and its lock's number here comes down with it (`_held`)."""
    _held("INLINE", INLINE, {_rel(p): sum(map(len, _lock(p).get("shape", {}).get("inline", {}).values()))
                             for p in lake_packages()},
          "`shape.inline`", "it only shrinks; name the hypothesis as a Prop and list it in the lock (under `open`, with "
          "its issue and due date), or state it as a lock-listed guarantee's conclusion")


#: how far a cap here may stand above its count ({"CAP key": room}): changes queued when the caps came to equal
#: their counts moved the counts and not the caps, so each room is the gap between the queued count and `main`'s, and each
#: cap holds on both. Once those changes have landed, a cap and its room come down to the count together.
ROOM = {"INLINE security": 3, "INLINE security/Properties": 20, "OVERLONG security/Proofs": 275, "TREES_EXCEPT security": 1, "OVERLONG verity/protocols/accounting/compute/pouw/verifier/lean/check": 3, "OVERLONG verity/protocols/proof/flock/verifier": 4, "IMPORT_ALL_USES security/Proofs": 1}


def test_the_caps_the_lock_run_repairs_are_the_files_drive_commits():
    """Drive's lock run (`lean_audit.py --bookkeeping warn`) repairs the unread caps and this file's caps on what the locks
    list, and drive commits them beside the locks (`research.merge.REPAIRED`, which the merge gate holds to the run's copies):
    the two name the same files, and each cap here is the one-line dict `lean_audit.held_caps` rewrites."""
    import ast

    def assigned(path: str) -> dict[str, ast.expr]:
        return {t.id: n.value for n in ast.parse((ROOT / path).read_text()).body if isinstance(n, ast.Assign)
                for t in n.targets if isinstance(t, ast.Name)}
    audit, merge = assigned("tools/verity/lean/lean_audit.py"), assigned("tools/research/src/research/merge.py")
    repaired = {ast.literal_eval(e) for e in merge["REPAIRED"].args[0].elts}
    assert repaired == {ast.literal_eval(audit["UNREAD_CAPS"]), ast.literal_eval(audit["CAPS_TEST"])}
    assert ast.literal_eval(audit["CAPS_TEST"]) == _rel(Path(__file__))
    text = Path(__file__).read_text()
    for name in ("ROOM", *(k.value for k in audit["LOCK_CAPS"].keys)):
        assert re.search(rf"^{name} = \{{.*\}}$", text, re.M), f"{name} is no longer one line here: `held_caps` can't hold it"


def _rel(p: Path) -> str:
    return str(p.relative_to(ROOT))


def _lock(pkg: Path) -> dict:
    return json.loads((pkg / "lean-audit.json").read_text())


def _held(name: str, caps: dict[str, int], got: dict[str, int], what: str, fix: str) -> None:
    """``got``, a count by key, held to the cap ``caps`` (this file's ``name``), which equals it: a count above its cap
    fails with ``fix``, and a cap above its count by more than its `ROOM` warns, naming the value to lower it to, so a
    change that lowers a count never fails the check of a commit it lands on; the next change, or drive's lock run, lowers
    the cap (`lean_audit.held_caps`), so the next offender, or an entry added by hand, is seen. The `lean-limits` merge driver
    (`tools/verity/lean/merge.py --limits`) merges two changes to a cap three-way: one side's change alone stands, and two
    changes add, except two lowerings, which take the larger."""
    over = {k: f"{n} > {caps.get(k, 0)}" for k, n in got.items() if n > caps.get(k, 0)}
    assert not over, (f"{what} grew in {over}: {fix} (where a merged change lowered the cap while the other took room "
                      f"under it, the merge kept the lowering while the count took both: raise it to the count)")
    loose = {k: got.get(k, 0) + ROOM.get(f"{name} {k}", 0) for k in caps
             if caps[k] > got.get(k, 0) + ROOM.get(f"{name} {k}", 0)}
    for k, n in loose.items():
        warnings.warn(f"{what} in {k} is {got.get(k, 0)}, under its cap of {caps[k]}: lower {name}[{k!r}] to {n}", stacklevel=2)


#: the size of each lock's `trees.except`: the modules whose statements may read a definition of the proofs tree, almost
#: all Flock's until its spec is extracted; a moved module keeps its exception, as an entry of its own where its new
#: prefix also holds modules never excepted (`Proofs.Spot.Sampling`'s seven, moved from `Proofs.Flock.Soundness.Audit`)
TREES_EXCEPT = {"security": 34}


def test_the_trees_except_list_only_shrinks():
    """A lock's `trees.except` never grows: a statement reads only the spec, and `check.py` fails an entry that excepts
    nothing, which goes with its cap here."""
    _held("TREES_EXCEPT", TREES_EXCEPT, {_rel(p): len(_lock(p).get("trees", {}).get("except", {})) for p in lake_packages()},
          "`trees.except`", "move the definition the statement reads from `Proofs/` into `Definitions/` instead")


#: the size of each lock's `four_names_except`: the guarantees under a root `four_names` lists that weren't in the four-name
#: form, frozen or a witness when the rule came to every root
FOUR_NAMES_EXCEPT = {"security": 3}


def test_the_four_names_exceptions_only_shrink():
    """A lock's `four_names_except` never grows: a new guarantee is stated in the four-name form, and `check.py` fails an
    entry that is in it, which goes with its cap here."""
    _held("FOUR_NAMES_EXCEPT", FOUR_NAMES_EXCEPT, {_rel(p): len(_lock(p).get("four_names_except", {})) for p in lake_packages()},
          "`four_names_except`", "state the guarantee as `X.SecurityProofs.G : X.Guarantees.G` (`check.py --lift` writes it)")


_NESTING = re.compile(r"/-|-/")


def _blanked(src: str) -> tuple[str, dict[int, bool]]:
    """``src`` with its comments and string literals blanked to spaces (line breaks kept, so offsets and lines stay), and
    {where each comment ends: whether it is a doc comment (`/--`)}."""
    out, ends, i = [], {}, 0
    opener = re.compile(r'--|/-|"|\'"\'')
    while (m := opener.search(src, i)) is not None:
        out.append(src[i:m.start()])
        j = m.end()
        if m[0] == "--":
            j = src.find("\n", j)
            j = len(src) if j < 0 else j
        elif m[0] == "/-":
            depth = 1
            while depth and (k := _NESTING.search(src, j)) is not None:
                depth, j = depth + (1 if k[0] == "/-" else -1), k.end()
            j = j if not depth else len(src)
            ends[j] = src.startswith("/--", m.start())
        elif m[0] == '"':
            while j < len(src) and src[j] != '"':
                j += 2 if src[j] == "\\" else 1
            j = min(j + 1, len(src))
        span = src[m.start():j]
        out.append(re.sub(r"[^\n]", " ", span) if "\n" in span else " " * len(span))
        i = j
    out.append(src[i:])
    return "".join(out), ends


#: a scope's opening or closing, or a declaration, at the start of a line of blanked source (`_blanked`)
_SCOPED = re.compile(r"^[ \t]*(?:(?P<namespace>namespace)[ \t]+(?P<ns>\S+)"
                     r"|(?:@\[[^\]\n]*\][ \t]*)?(?P<secmods>(?:(?:public|private|noncomputable)[ \t]+)*)(?P<section>section|mutual)\b"
                     r"[ \t]*(?P<sec>[^\s]*)|(?P<end>end)\b[ \t]*(?P<closes>[^\s]*)"
                     r"|(?:@\[[^\]\n]*\][ \t]*)*(?P<mods>(?:(?:private|protected|noncomputable|partial|unsafe|nonrec|public"
                     r"|meta)[ \t]+)*)(?P<kind>theorem|lemma|def|abbrev|structure|class[ \t]+inductive|inductive|class"
                     r"|instance|opaque)[ \t]+(?P<name>[^\s(:{\[]+))", re.MULTILINE)
#: a line break before a line `_SCOPED` may match: its first character after blanks starts one of its words or `@[`. A
#: search led by the literal line break runs several times faster than `_SCOPED`'s `^` tried at every character
_LINE = re.compile(r"\n[ \t]*[@acdeilmnopstu]")


class Declaration(NamedTuple):
    #: the full name, under the namespaces open where it is declared
    name: str
    #: the name as the declaration writes it
    written: str
    kind: str
    line: int
    #: whether a doc comment (`/-- … -/`) heads it, attributes between them aside
    documented: bool
    private: bool
    #: whether it carries `public` or sits in a scope opened `public` (`public section`), which in a `module` file is
    #: what exports it
    public: bool


def declarations(src: str) -> list[Declaration]:
    """Each declaration of Lean source ``src`` that names itself, outside comments."""
    code, ends = _blanked(src)
    scopes: list[tuple[str, int, bool]] = []
    out, at, line = [], 0, 1
    for m in (m for s in _LINE.finditer("\n" + code) if (m := _SCOPED.match(code, s.start()))):
        public = bool(scopes) and scopes[-1][2]
        if m["namespace"]:
            scopes.append((m["ns"], len(m["ns"].split(".")), public))
        elif m["section"]:
            scopes.append(("", len(m["sec"].split(".")) if m["sec"] else 1, public or "public" in m["secmods"].split()))
        elif m["end"]:
            n = len(m["closes"].split(".")) if m["closes"] else 1
            while scopes and n > 0:
                n -= scopes.pop()[1]
        else:
            ns = ".".join(s for s, _, _ in scopes if s)
            written = m["name"].rstrip(".")
            name = written.removeprefix("_root_.") if written.startswith("_root_.") or not ns else f"{ns}.{written}"
            j = m.start() + len(m[0]) - len(m[0].lstrip())
            while True:
                while j and src[j - 1].isspace():
                    j -= 1
                k = src.rfind("\n", 0, j) + 1
                if not (src[j - 1:j] == "]" and src[k:j].lstrip().startswith("@[")):
                    break
                j = k
            line, at = line + code.count("\n", at, m.start()), m.start()
            mods = m["mods"].split()
            out.append(Declaration(name, written, m["kind"].split()[-1], line, ends.get(j, False), "private" in mods,
                                   public or "public" in mods))
    return out


def _module_file(pkg: Path, module: str) -> Path | None:
    """The file of ``module`` among `pkg`'s libraries and executables, or None when it isn't one of them."""
    for src, root in _module_roots(pkg):
        if (module == root or module.startswith(root + ".")) and (f := src / (module.replace(".", "/") + ".lean")).is_file():
            return f
    return None


@functools.cache
def _lean_files() -> dict[Path, Path]:
    """Each `.lean` file of the tree, with the package it builds in: the deepest whose directory holds it."""
    pkgs = sorted(lake_packages(), key=lambda p: len(p.parts), reverse=True)
    out = {}
    for d, dirs, files in os.walk(ROOT):
        dirs[:] = sorted(x for x in dirs if x not in SKIP)
        for f in sorted(files):
            if f.endswith(".lean") and (pkg := next((k for k in pkgs if Path(d).is_relative_to(k)), None)) is not None:
                out[Path(d) / f] = pkg
    return out


@functools.cache
def _text(f: Path) -> str:
    return f.read_text()


#: `declarations` and the import header once per text: the packages' roots reach many of the same modules
_declared = functools.cache(declarations)
_headers = functools.cache(lambda: _load("lean_headers", ROOT / "tools" / "verity" / "lean" / "headers.py"))


@functools.cache
def _header(src: str):
    return _headers().header(src)


def shared_names(roots: list[str], source) -> list[str]:
    """`NAME: A and B` for each name two modules export that are reached from ``roots`` along public imports, ``source``
    giving a module's text (None outside the tree). Theorems, which Lean merges when their types agree, and anonymous
    instances, named only once elaborated, are left out."""
    owner: dict[str, str] = {}
    seen, todo, out = set(), list(roots), set()
    while todo:
        m = todo.pop()
        if m in seen or (src := source(m)) is None or (h := _header(src)) is None:
            continue
        seen.add(m)
        todo += [i.module for i in h.imports if i.public or not h.module]
        for d in _declared(src):
            if d.kind not in ("theorem", "lemma") and not d.private and (d.public or not h.module) \
                    and (o := owner.setdefault(d.name, m)) != m:
                out.add(f"{d.name}: {min(o, m)} and {max(o, m)}")
    return sorted(out)


def test_no_two_modules_a_package_root_loads_declare_one_name():
    """An import of a package's roots, as its audit's facts step makes, loads every module they reach along public
    imports at once, so a name two of them declare fails it (`shared_names`), though each module builds alone."""
    homes = [h for p in lake_packages() for h in _module_roots(p)]

    @functools.cache
    def source(m: str) -> str | None:
        f = next((p for s, r in homes if (m == r or m.startswith(r + "."))
                  and (p := s / (m.replace(".", "/") + ".lean")).is_file()), None)
        return None if f is None else _text(f)
    bad = [f"{_rel(p)}: {c}" for p in lake_packages() for c in shared_names(_lock(p).get("roots", []), source)]
    assert not bad, ("two modules that an import of the package's roots loads together declare one name, which Lean "
                     "refuses there (`environment already contains`): rename one, or give one module a namespace of its "
                     "own; `verity lean try FILE --siblings` confirms it on a built tree:\n  " + "\n  ".join(bad))


def undocumented(read: dict[str, set[str]], sources: dict[str, tuple[str, str]]) -> list[str]:
    """`FILE:LINE NAME` for each definition no doc comment heads that a statement reads: a name of ``read`` ({module:
    names}) declared in that module's source (``sources``, {module: (its file, its text)}), or the declaration it belongs
    to (a structure's field or constructor, a definition's generated part). An instance means what its class says, and a
    theorem is no definition."""
    out = set()
    for m, names in read.items():
        if m not in sources:
            continue
        rel, text = sources[m]
        decls = {d.name: d for d in declarations(text) if d.kind not in ("theorem", "lemma", "instance")}
        for n in names:
            parts = n.split(".")
            d = next((decls[k] for i in range(len(parts), 0, -1) if (k := ".".join(parts[:i])) in decls), None)
            if d is not None and not d.documented:
                out.add(f"{rel}:{d.line} {d.name}")
    return sorted(out)


#: the definitions of the spec (`security`) that a lock-listed guarantee's statement reads (a lock's `reads`) and no doc
#: comment heads
UNDOCUMENTED = {"security": 62}


def test_every_definition_a_guarantee_reads_says_what_it_means():
    """A statement means what the definitions it reads say, and the landing DM shows each one with its doc comment: a body
    that says less than intended is an error only its reader catches, so every spec definition a listed guarantee reads
    carries a `/-- … -/` saying what it means."""
    read: dict[str, set[str]] = {}
    for p in lake_packages():
        for m, r in _lock(p).get("reads", {}).items():
            read.setdefault(m, set()).update(r.get("definitions", {}))
    sources = {m: (_rel(f), _text(f)) for m in read if (f := _module_file(SECURITY, m)) is not None}
    bad = undocumented(read, sources)
    _held("UNDOCUMENTED", UNDOCUMENTED, {"security": len(bad)}, "the read definitions without a doc comment",
          "add a `/-- … -/` above each new one saying what it means; the landing DM shows it:\n  " + "\n  ".join(bad))


#: the theorems the spec (`security`) states: `theorem` and `lemma` declarations in its files
SPEC_THEOREMS = {"security": 170}


def test_the_spec_states_no_new_lemma():
    """The spec holds definitions, named assumptions and guarantee statements; a lemma about them goes in `Proofs/`, which
    may change without a statement reviewer, except a theorem a definition's proof field needs."""
    bad = sorted(f"{_rel(f)}:{d.line} {d.name}" for f, pkg in _lean_files().items() if pkg == SECURITY
                 for d in declarations(_text(f)) if d.kind in ("theorem", "lemma"))
    _held("SPEC_THEOREMS", SPEC_THEOREMS, {"security": len(bad)}, "the spec's theorems",
          "move the new one to `Proofs/<Area>/`; a theorem a definition's proof field needs stays, and raises the cap in "
          "this change:\n  " + "\n  ".join(bad))


#: the lines a module may run to: one module is one unit of rebuild, so a long one costs every check and train its build
LONG = 2000
#: the lines past `LONG` of each package's modules, summed
OVERLONG = {"security": 963, "security/Proofs": 53427, "verity/protocols/accounting/compute/pouw/verifier/lean/check": 282, "verity/protocols/proof/flock/verifier": 690}


def overlong(lines: dict[str, int]) -> dict[str, int]:
    """{file: its lines} for each file of ``lines`` ({file: its lines}) past `LONG`."""
    return {f: n for f, n in sorted(lines.items()) if n > LONG}


def test_no_long_module_grows():
    by: dict[str, dict[str, int]] = {}
    for f, pkg in _lean_files().items():
        by.setdefault(_rel(pkg), {})[_rel(f)] = len(_text(f).splitlines())
    long = {p: overlong(fs) for p, fs in by.items() if overlong(fs)}
    _held("OVERLONG", OVERLONG, {p: sum(n - LONG for n in fs.values()) for p, fs in long.items()},
          f"the lines past {LONG} of a package's modules",
          "put the new declarations in a module beside the long one and import it; a generator splits its output:\n  "
          + "\n  ".join(f"{f}: {n} lines" for fs in long.values() for f, n in fs.items()))


#: each `import all` of an in-tree module ({"FILE: MODULE": why}), those in the tree or queued when the rule came; an
#: entry whose FILE the tree doesn't have waits for the queued change that adds it
IMPORT_ALL: dict[str, str] = {
    "security/Proofs/Flock/Claims/Sampling/Select/Second.lean: Spot.Draw":
        "its proofs open `Spot.Draw`'s private `stratum?` and `natRanges` to read the stratified sampling design's strata",
    "verity/protocols/accounting/compute/pouw/verifier/lean/check/PouwVerifier/CreditOnce.lean: Spot.ChallengerSession":
        "`pinnedChallengePhaseWith` restates `pinnedChallengePhase`, which reads the private `strOf`, and is held to it by "
        "`rfl`; a copy of `strOf` is another constant, so the `rfl` fails",
}
#: the entries of `IMPORT_ALL` whose FILE the tree has, per package
IMPORT_ALL_USES = {"security/Proofs": 1, "verity/protocols/accounting/compute/pouw/verifier/lean/check": 1}


def imports_all(files: dict[str, str], in_tree) -> list[str]:
    """`FILE: MODULE` for each `import all MODULE` of ``files`` ({file: its source}) that ``in_tree`` (a module's name: bool)
    says is the tree's."""
    headers = _load("lean_headers", ROOT / "tools" / "verity" / "lean" / "headers.py")
    return sorted(f"{f}: {i.module}" for f, src in files.items() if (h := headers.header(src))
                  for i in h.imports if i.all and in_tree(i.module))


def import_all_failures(found: list[str], allowed: dict[str, str], files: set[str]) -> list[str]:
    """What fails of the `import all` uses ``found`` (`imports_all`) against ``allowed`` (`IMPORT_ALL`), in a tree of
    ``files``: a use it doesn't list, an entry whose file no longer has it, and an entry without its reason."""
    return ([f"`import all` of an in-tree module, {u}: import it publicly, and move the proof that needs its private part "
             f"into it or `@[expose]` the definition that proof reads" for u in found if u not in allowed]
            + [f"IMPORT_ALL lists {u}, which no file has any more: remove the entry" for u in sorted(set(allowed) - set(found))
               if u.split(": ")[0] in files]
            + [f"IMPORT_ALL[{u!r}] gives no reason" for u, why in sorted(allowed.items()) if not why.strip()])


def test_no_import_all_of_an_in_tree_module():
    """`import all M` reads `M`'s private part, so every edit of `M` rebuilds the importer as if `M` exposed everything,
    which undoes what the module system buys; `import all` of the toolchain's own modules (`Init`) is not the tree's."""
    homes = [h for p in lake_packages() for h in _module_roots(p)]
    files = _lean_files()

    def in_tree(m: str) -> bool:
        return any((m == r or m.startswith(r + ".")) and (s / (m.replace(".", "/") + ".lean")).is_file() for s, r in homes)
    pkg = {_rel(f): _rel(p) for f, p in files.items()}
    bad = import_all_failures(imports_all({_rel(f): _text(f) for f in files}, in_tree), IMPORT_ALL, set(pkg))
    assert not bad, "\n".join(bad)
    _held("IMPORT_ALL_USES", IMPORT_ALL_USES, dict(Counter(pkg[f] for u in IMPORT_ALL if (f := u.split(": ")[0]) in pkg)),
          "`IMPORT_ALL`", "it only shrinks; import the module publicly instead")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def unmatched_first(packages: dict[str, list[dict]], audited) -> list[str]:
    """The entries of `tools/verity/lean/replay-first.json` (``packages``) that name no module their package audits
    (``audited``: a package's audited modules, or None where the tree has no such audited package)."""
    lost = []
    for p, entries in packages.items():
        own = audited(p)
        lost += [f"{p}: no audited package here"] if own is None else \
            [f"{p}: {e['module']}" for e in entries if e["module"] not in own]
    return lost


def test_every_module_a_replay_checks_first_is_one_its_package_audits():
    """Each entry of `tools/verity/lean/replay-first.json` names one of its package's own Lean files under its lock's
    roots, the modules a replay step is planned for (`check.py`'s `replay_plan`). An entry that matches none would leave
    the module it meant in the one replay with every other, unseen, so a mistyped or moved name fails here."""
    check = _load("lean_check", ROOT / "tools" / "verity" / "lean" / "check.py")
    packages = json.loads((ROOT / "tools" / "verity" / "lean" / check.REPLAY_FIRST).read_text())["packages"]

    def audited(p: str) -> set[str] | None:
        if not (ROOT / p / check.POLICY).is_file():
            return None
        roots = json.loads((ROOT / p / check.POLICY).read_text())["roots"]
        return {m for m in check.lean_modules(ROOT / p) if check.under(roots, m)}
    assert {p: check.replay_first(ROOT / p) for p in packages} == packages
    lost = unmatched_first(packages, audited)
    assert not lost, ("replay-first.json lists modules no audit replays, so their steps never run: name each as its file "
                      f"under its package's roots has it, or remove the entry: {lost}")


def test_an_entry_of_the_replay_list_that_matches_no_audited_module_is_named():
    """`unmatched_first` on a toy list: a mistyped module and a package the tree does not audit are named, and an entry
    that names an audited module is not."""
    entries = [{"module": "P.Heavy", "threads": 2, "why": "w"}, {"module": "P.Haevy", "threads": 2, "why": "w"}]
    audited = {"a/pkg": {"P.Heavy", "P.A"}}.get
    assert unmatched_first({"a/pkg": entries[:1]}, audited) == []
    assert unmatched_first({"a/pkg": entries, "b/gone": entries}, audited) == ["a/pkg: P.Haevy", "b/gone: no audited package here"]


def test_every_cap_merges_key_by_key():
    """Each cap here is one line the `lean-limits` merge driver reads (`merge.py`'s `CAP_LINE`), so two changes to it merge
    three-way, key by key, instead of conflicting."""
    merge = _load("lean_merge", ROOT / "tools" / "verity" / "lean" / "merge.py")
    caps = [s for s in Path(__file__).read_text().splitlines() if re.match(r"[A-Z][A-Z_]* = \{", s)
            and isinstance(v := globals()[s.split(" = ")[0]], dict) and all(isinstance(n, int) for n in v.values())]
    assert len(caps) == len(merge.CAP_NAMES), (caps, merge.CAP_NAMES)
    assert all(merge.CAP_LINE.match(s) for s in caps), [s for s in caps if not merge.CAP_LINE.match(s)]


def test_a_cap_fails_above_its_count_and_warns_below_it_beyond_its_room():
    """`_held` on toy counts: a count above its cap fails, naming the check's fix, and a cap above its count by more than
    its room only warns, naming the value to lower it to."""
    with pytest.raises(AssertionError, match=r"`x` grew in \{'A': '3 > 2'\}: say less"):
        _held("CAP", {"A": 2}, {"A": 3}, "`x`", "say less")
    with pytest.warns(UserWarning, match=r"`x` in A is 1, under its cap of 2: lower CAP\['A'\] to 1"):
        _held("CAP", {"A": 2}, {"A": 1}, "`x`", "say less")
    with pytest.warns(UserWarning, match=r"`x` in B is 0, under its cap of 1"):
        _held("CAP", {"A": 2, "B": 1}, {"A": 2}, "`x`", "say less")
    ROOM["CAP A"] = 1
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _held("CAP", {"A": 2}, {"A": 1}, "`x`", "say less")
        with pytest.warns(UserWarning, match=r"lower CAP\['A'\] to 1"):
            _held("CAP", {"A": 2}, {"A": 0}, "`x`", "say less")
    finally:
        del ROOM["CAP A"]


def test_declarations_reads_names_scopes_and_doc_comments():
    """The source reading the checks share, on a toy file: names under nested and dotted namespaces (`_root_.` aside), a
    section or `mutual` closing without one, a doc comment heading its declaration across attributes but not across
    another declaration, and nothing inside a comment or a string."""
    src = ('namespace A.B\n/-- doc -/\n@[simp]\ndef f : Nat := 1\ndef g : Nat := 2 -- def h\nsection S\n'
           '/- def i -/\nprivate theorem t : True := trivial\nend S\nnamespace C\nstructure D where\n  x : Nat\nend C\n'
           'def s : String := "\\ndef j"\nend A.B\nmutual\n/-- doc -/ inductive E | a\nend\ntheorem _root_.k.l : True := trivial\n'
           '/-! module doc -/\nabbrev m := 0\n')
    got = [(d.name, d.kind, d.line, d.documented, d.private) for d in declarations(src)]
    assert got == [("A.B.f", "def", 4, True, False), ("A.B.g", "def", 5, False, False), ("A.B.t", "theorem", 8, False, True),
                   ("A.B.C.D", "structure", 11, False, False), ("A.B.s", "def", 14, False, False),
                   ("E", "inductive", 17, True, False), ("k.l", "theorem", 19, False, False), ("m", "abbrev", 21, False, False)]


def test_a_name_two_modules_a_root_loads_declare_is_named():
    """`shared_names` on toy modules: a `def` two modules in one namespace export is named with both; one that a module
    declares `private` or doesn't export, a theorem stated in both, and one only modules off the roots' public imports
    declare are not."""
    def body(*decls: str) -> str:
        return "module\n@[expose] public section\nnamespace X\n" + "".join(d + "\n" for d in decls) + "end X\n"
    sources = {
        "R": "module\npublic import A\npublic meta import B\nimport N\nimport all M\npublic import Mathlib.Logic\n",
        "A": "module\npublic import P\npublic import U\n" + body("def f : Nat := 1", "def g : Nat := 1",
                                                             "theorem t : True := trivial"),
        "B": body("def f : Nat := 2", "theorem t : True := trivial"),
        "P": body("private def g : Nat := 2"),
        "U": "module\nnamespace X\ndef f : Nat := 3\ndef g : Nat := 3\nend X\n",
        "N": body("def n : Nat := 1"),
        "M": body("def n : Nat := 2"),
        "W": "module\npublic def X.f : Nat := 4\n",
    }
    assert shared_names(["R"], sources.get) == ["X.f: A and B"]
    assert shared_names(["N", "M"], sources.get) == ["X.n: M and N"]
    assert shared_names(["U", "W"], sources.get) == []
    assert shared_names(["A", "W"], sources.get) == ["X.f: A and W"]


def test_a_read_definition_without_a_doc_comment_is_named():
    """`undocumented` on toy sources: a read definition with no doc comment is named at its line, a field or constructor
    by its structure, and a documented one, an instance, a theorem and a module nothing reads are not."""
    src = ("namespace P\n/-- a -/\ndef a : Nat := 1\ndef b : Nat := 2\nstructure S where\n  x : Nat\n"
           "instance i : Inhabited S := ⟨⟨0⟩⟩\ntheorem t : True := trivial\nend P\n")
    read = {"P.Defs": {"P.a", "P.b", "P.S.x", "P.S.mk", "P.i", "P.t", "P.gone"}, "Q": {"Q.q"}}
    assert undocumented(read, {"P.Defs": ("P/Defs.lean", src)}) == ["P/Defs.lean:4 P.b", "P/Defs.lean:5 P.S"]


def test_a_module_is_long_past_its_2000th_line():
    assert overlong({"a.lean": LONG, "b.lean": LONG + 1, "c.lean": 3}) == {"b.lean": LONG + 1}


def test_an_in_tree_import_all_is_refused_unless_listed_with_its_reason():
    """`imports_all` and `import_all_failures` on toy files: an `import all` the tree resolves fails unless `IMPORT_ALL`
    lists it, with a reason; the toolchain's (`Init`) is no use; an entry its file no longer has fails too, and one whose
    file the tree doesn't have waits."""
    files = {"A.lean": "module\npublic import B\nimport all C.D\nimport all Init.Data.Repr\n", "E.lean": "import all C.D\n"}
    found = imports_all(files, lambda m: m.split(".")[0] in ("B", "C"))
    assert found == ["A.lean: C.D", "E.lean: C.D"]
    assert import_all_failures(found, {"A.lean: C.D": "a by-decide example reads `C.D`'s private table"}, set(files)) == [
        "`import all` of an in-tree module, E.lean: C.D: import it publicly, and move the proof that needs its private part "
        "into it or `@[expose]` the definition that proof reads"]
    assert import_all_failures([], {"A.lean: C.D": "why", "F.lean: G": " ", "H.lean: C.D": "on next"}, {"A.lean", "F.lean"}) == [
        "IMPORT_ALL lists A.lean: C.D, which no file has any more: remove the entry",
        "IMPORT_ALL lists F.lean: G, which no file has any more: remove the entry", "IMPORT_ALL['F.lean: G'] gives no reason"]
