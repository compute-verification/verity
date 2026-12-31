#!/usr/bin/env python3
"""Check definitions and statements across files, including pairs within Core: Core, Common, the construction libraries, the
evidence and the proofs about both; and a library's own definition of a name Common defines. Run by check.sh; reads the
sources alone. `--review` reports similar proof families across the tree without failing.
`--deployed` adds every other Lean file of `security/`, and takes a minute. `--near` instead lists the
families of near copies among our declarations: one argument at two parameters, whatever its names. `--restated` lists
our theorems that a deployed one gives as it stands: one conclusion, whatever the binders and the names, and no premise
ours lacks."""
import collections, pathlib, re, sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
PROOFS = ROOT.parent / "security/Proofs"

# Each key names the entire collision. A new copy or a stale exemption fails.
ARCHIVE = "Exchange examples are built in isolation from the current protocols"
TWICE = {
    "RowOp Verity.Flock.Argument.Op": "the old Flock library imports the deployed verifier and "
        "is parked at the hand-over; this row goes with it",
    "Verity.Commitment Verity.Security.Commitment": ARCHIVE,
    "Verity.Learning.product Verity.Security.Hashing.trials":
        "Training counts examples and hashing enumerates trials in independent proof layers",
    "Verity.Example.Lookup.count Verity.Learning.size":
        "Lookup enumerates lists of bits, training enumerates functions on Fin",
    "Verity.Example.Moving.valid Verity.Example.WorkInputs.valid":
        "The two examples use different local circuits, evaluators and traces",
    "Verity.Transfer.FiveExample.populated Verity.Transfer.SaltedExample.populated":
        "Distinct tape and hash types instantiate the shared experiment theorem",
    "Verity.Learning.flip Verity.Transfer.FullHash.flip":
        "Training labels and the standalone transfer example are checked independently",
    "Verity.Transfer.LongDot.Cell Verity.Transfer.Outer.Addr":
        "A product coordinate and an address have distinct meanings",
    "Verity.Transfer.LongDot.Example.samples Verity.Transfer.LongDot.Shared.Example.samples":
        "These draws use different tile parameters in their respective namespaces",
    "Verity.Transfer.LongDot.Example.populated Verity.Transfer.LongDot.Shared.Example.populated":
        "Different sample spaces instantiate nonempty_draws",
    "Exchange.Examples.Composition.encode Rounds.Examples.Matrix.encode": ARCHIVE,
    "Exchange.Examples.Composition.read Exchange.Matrix.Shared.read":
        "These private fixtures belong to archived Exchange programs",
    "Rounds.Examples.Matrix.data Verity.Matrix.Example.data": ARCHIVE,
    "Rounds.Examples.Matrix.check Verity.Matrix.Example.verify": ARCHIVE,
    "Rounds.Examples.Matrix.bits Verity.Matrix.Example.bits":
        "The standalone matrix and four-party fixtures build independently",
    "Rounds.Examples.Batch.Argument Rounds.Examples.Declaration.Graph":
        "Input denotes a different private input type in each protocol",
    "Verity.Flock.Argument.Verifier.lm_throw Verity.Flock.Argument.Verifier.thrown":
        "Flock is retiring the old verifier modules with the typed implementation",
}
# The same for a copy of a deployed declaration, read under `--deployed`.
MATHLIB = "ours is built without Mathlib, which the deployed file imports"
HEAVY = "the deployed file imports far more than ours: "
OTHERS = "one name for two definitions: "
DEPLOYED = {
    "Verity.Flock.Argument.Prover.tabulated": MATHLIB,
    "Verity.Flock.Argument.Prover.coinOf": MATHLIB,
    "Verity.Flock.Argument.bind_ok": MATHLIB,
    "Verity.Local.ok_bind": "`Flow.lean` reads Core alone",
    "Verity.Local.bind_eq_ok": "`Flow.lean` reads Core alone",
    "Verity.Local.error_bind": MATHLIB,
    "Verity.Flock.Argument.Verifier.extraClaims_size": "The two instances use their own Stmt and Claim types",
    "Verity.Rows.lengthHM": "The row reader is built independently of the deployed proofs",
    "Run.fail": "Separate executables define a private IO error helper",
    "Verity.Serving.positionBits": "The serving decoder is independent of deployed FP8 definitions",
    "Verity.Constructions.Merkle.append_inj": HEAVY + "the deployed timed storage audit",
    "Verity.Constructions.PearlPlus.toOption_eq_some": HEAVY + "the deployed certifier",
    "Verity.Constructions.PearlPlus.Prove.join": HEAVY + "the deployed Flock prover",
    "Verity.Constructions.PoUB.rowInput": HEAVY + "the deployed storage protocol",
    "Verity.Flock.Argument.Verifier.openingInit": MATHLIB,
    "Verity.Flock.Argument.Verifier.pointOf": MATHLIB,
    "Verity.Flock.Argument.Verifier.check_ok": MATHLIB,
    "Verity.Rows.length512": "the programs that read a row are built without the proofs",
    "Verity.Constructions.PoUB.get!_modify": HEAVY + "Flock's proofs",
    "FlockArgument.tableOut": HEAVY + "a hundred modules of Flock's proofs",
    "FlockArgument.Direct.view": HEAVY + "`Replay/LigeritoModel.lean`, nine hundred modules, below every file of ours",
    "FlockArgument.Direct.Keeps.bind": OTHERS + "`Keeps`",
    "FlockArgument.setupHidden_regionBytes": "`Witness/Instance.lean` loads within about 270 files of Linux's default "
        "limit on a process's mappings, and the deployed file and its imports are over 400 more",
    "FlockArgument.Witness.Copy16.sampleH": "a reader of the instance's statement reads its sample there; the deployed one "
        "is part of another instance's record",
}
# The near copies that stay, by name, and why. A row that matches no family fails, and so does a family with no row.
PINNED = "the statements are read by name, each with its own premises, and one is proved from the other"
GRAPHS = "two graphs, a kind and a wire each of its own: one lemma already evaluates a step of both"
LISTS = "two lists of names, a type each"
SIDES = "the plain and the masked half of a deployed pair, whose lemmas are stated apart: "
OPEN = "one lemma can give both: open"
NEAR = {
    "FlockArgument.Witness.Rows.hm_rows FlockArgument.Witness.Rows.sha_rows":
        "the verifier's two nets, each at its own layout's facts: `holds_by` is the argument they share",
    "FlockArgument.Masked.matrices_ctx FlockArgument.matrices_of": OPEN,
    "FlockArgument.sound_of_setting_play FlockArgument.sound_of_setting_play_25": PINNED,
    "FlockArgument.Masked.sound_of_masked_setting_numbered FlockArgument.Masked.sound_of_masked_setting_play "
    "FlockArgument.Masked.sound_of_masked_setting_play_25": PINNED,
    "Verity.Constructions.PoUB.InGraph.credited_graph Verity.Constructions.PoUB.InGraph.sampling_graph":
        "two bounds at one run, each under the premises of that run",
    "Verity.Flock.Argument.Prover.claim_eval Verity.Flock.Argument.Prover.round_eval": GRAPHS,
    "FlockArgument.knowledge_sound_of_setting_numbered FlockArgument.knowledge_sound_of_setting_play "
    "FlockArgument.sound_of_setting_numbered": PINNED,
    "Verity.Constructions.PoUB.Library.relayed_credited_point Verity.Constructions.PoUB.Library.relayed_point": PINNED,
    "Verity.Flock.Argument.Prover.Kind.type Verity.Flock.Argument.Verifier.Kind.type": LISTS,
    "Verity.Flock.Argument.Prover.Kind Verity.Flock.Argument.Verifier.Kind": LISTS,
    "Verity.Constructions.Network.Entry Verity.Flock.Argument.Registered": "two structures of unrelated fields",
    "Toy.stackDecoderOn Toy.youngHonest": "two devices, each its own steps",
    "Toy.forgetter Toy.keeper": "two devices, each its own steps",
    "FlockArgument.Direct.plain_reduce_closed FlockArgument.Direct.reduce_closed": SIDES + "the phases' closed forms",
    "FlockArgument.Direct.mirror_firstCoin FlockArgument.Direct.mirror_lastCoin": "one message and two, a line for each",
    "Verity.Flock.Argument.Verifier.masked_rep Verity.Flock.Argument.Verifier.plain_rep": SIDES + "the repetitions",
    "Verity.Flock.Argument.Verifier.queryLevel0_eq Verity.Flock.Argument.Verifier.queryLevel_eq":
        SIDES + "the queries of a level",
    "Verity.Flock.Argument.Verifier.pointsFlow_eval Verity.Flock.Argument.Verifier.streamsFlow_eval": GRAPHS,
}
# A near copy has this many lines at least, and this share of its runs of five tokens in common.
LINES, ALIKE, RUN = 8, 0.8, 5
KEYWORDS = set("by have let show from exact rw simp simpa intro obtain rcases refine cases induction with at fun match if then "
               "else do return pure unfold only using constructor rfl omega ext apply where for in throw case split".split())
# Our theorems a deployed one gives, under `--restated`, that stay, and why. A row that matches none fails.
SHORT = "the proof is a line or two, and the deployed file is an import more"
RESTATED = {
    "pair_lt": MATHLIB,
    "pair_mod": MATHLIB,
    "pair_div": MATHLIB,
    "Verity.PearlPlus.prefix_size": MATHLIB,
    "Verity.Flock.Argument.Prover.shifted": MATHLIB,
    "Verity.Rows.lengthHM": "the programs that read a row are built without the proofs",
    "Verity.Constructions.Network.esc_len": OTHERS + "`esc`",
    "Verity.Constructions.PoUB.field_size": OTHERS + "`field`",
    "Verity.Constructions.PoUB.domain_size": SHORT,
    "Verity.Constructions.PearlPlus.lookup_append_some": SHORT,
    "Verity.Constructions.PearlPlus.toOption_eq_some": SHORT,
    "FlockArgument.Direct.map_bang": HEAVY + "masked Flock's completeness, eight hundred modules",
    "FlockArgument.mapM_some": HEAVY + "Flock's recursion",
    "FlockArgument.Spot.bind_ok": SHORT,
}
OPENING, CLOSING = "([{⟨⦃", ")]}⟩⦄"
SPACE = re.compile(r"^(?:_root_\.|[A-Z][\w']*\.)+(?=.)")
# A conclusion shorter than this many tokens is too small to call restated.
SHORTEST = 8
# A statement or body shorter than this many tokens is too small to call a copy.
SMALLEST = 16

MODIFIERS = r"(?:@\[[^\]]*\]\s*)*(?:(?:private|protected|noncomputable|partial|scoped|local)\s+)*"
DECLARATION = re.compile(rf"^{MODIFIERS}(theorem|lemma|def|abbrev|structure|inductive)\s+([^\s({{\[:]+)")
# What ends a declaration: any other command at the start of a line.
COMMAND = re.compile(rf"^(?:{MODIFIERS}(?:theorem|lemma|def|abbrev|structure|inductive|instance|class|example)\b"
                     r"|@\[|/-|#|(?:end|namespace|section|open|variable|set_option|universe|import|attribute|mutual"
                     r"|notation|infix[lr]?|macro|syntax|elab|run_cmd|deriving instance)\b)")
TOKEN = re.compile(r"[^\W\d][\w.'!?]*|\d+|[^\s\w]")
Declaration = collections.namedtuple("Declaration", "place file line kind name text")


def blank_comments(text):
    """The text with its comments blanked, line numbers kept."""
    out, depth, i = [], 0, 0
    while i < len(text):
        if text.startswith("/-", i):
            depth, i = depth + 1, i + 2
        elif depth and text.startswith("-/", i):
            depth, i = depth - 1, i + 2
        elif not depth and text.startswith("--", i):
            end = text.find("\n", i)
            i = len(text) if end < 0 else end
        else:
            out.append(text[i] if not depth or text[i] == "\n" else "")
            i += 1
    return "".join(out)


def declarations(path, place):
    lines = blank_comments(path.read_text()).split("\n")
    scopes, i = [], 0
    while i < len(lines):
        line = lines[i]
        if m := re.match(r"(?:noncomputable\s+)?(namespace|section)\b\s*(\S*)", line):
            scopes.append(m[2] if m[1] == "namespace" else "")
        elif re.match(r"end\b", line) and scopes:
            scopes.pop()
        m = DECLARATION.match(line)
        if not m:
            i += 1
            continue
        end = i + 1
        while end < len(lines) and not COMMAND.match(lines[end]):
            end += 1
        name = ".".join([s for s in scopes if s] + [m[2]])
        name = re.sub(rf"^Constructions\.{place}\.", "", name)
        yield Declaration(place, path, i + 1, m[1], name, "\n".join([line[m.end():]] + lines[i + 1:end]))
        i = end


# Recognize typed Lean binders of any length. The short-name rule also catches
# pattern variables. Keep global heads and field names, even on a renamed binder.
BINDERS = re.compile(r"(?:[({⦃∀]|\bfun\b)\s*([^\W\d][\w']*(?:\s+[^\W\d][\w']*)*)\s*(?=:(?!=)|=>|,)")


def normal(d, text):
    """A source-level candidate key. It makes no claim of Lean definitional equality."""
    binders = {name for group in BINDERS.findall(text) for name in group.split()}
    seen, out = {}, []
    for token in TOKEN.findall(text):
        root, dot, rest = token.partition(".")
        if root == d.name.split(".")[-1]:
            token = "SELF" + dot + rest
        elif root in binders or (not dot and re.match(r"[^\W\d]", root)
                                and len(root.rstrip("'0123456789₀₁₂₃₄₅₆₇₈₉")) <= 2):
            token = seen.setdefault(root, f"v{len(seen)}") + dot + rest
        out.append(token)
    return tuple(out)


def head(d):
    """Skip a let-bound value in the result type before looking for the proof."""
    depth = lets = 0
    for m in re.finditer(r"[(\[{⟨]|[)\]}⟩]|\blet\b|:=|\n\s*\|", d.text):
        if m[0] in "([{⟨":
            depth += 1
        elif m[0] in ")]}⟩":
            depth -= 1
        elif not depth:
            if m[0] == "let":
                lets += 1
            elif m[0] == ":=" and lets:
                lets -= 1
            else:
                return d.text[:m.start()]
    return d.text


def keys(d):
    whole = normal(d, d.text)
    if len(whole) >= SMALLEST:
        yield "body", whole
    if d.kind in ("theorem", "lemma"):
        statement = normal(d, head(d))
        if len(statement) >= SMALLEST:
            yield "statement", statement


def files(root, but=()):
    return [p for p in sorted(root.rglob("*.lean")) if not {".lake", *but} & set(p.relative_to(root).parts)]


def read(deployed):
    """Every declaration with its place, and the libraries' names."""
    libraries = sorted(p.stem for p in HERE.glob("*.lean"))
    places = [("Core", files(ROOT / area)) for area in ("verity", "security")]
    places += [("Core", files(ROOT / "evidence" / area)) for area in ("legacy", "Examples", "Proofs")]
    for path in files(HERE):
        area = path.stem if path.parent == HERE else path.relative_to(HERE).parts[0]
        places.append((area, [path]))
    places.append(("Core", sorted(ROOT.glob("*.lean"))))
    places += [("evidence", files(ROOT / "evidence", ("legacy", "Examples", "Proofs")))]
    places += [("proofs", files(PROOFS / "Constructions"))]
    if deployed:
        ours = {p for place, paths in places if place == "proofs" for p in paths}
        places += [("deployed", [p for p in files(PROOFS.parent) if p not in ours])]
    return [d for place, paths in places for p in paths for d in declarations(p, place)], libraries


def runs(d):
    """The runs of tokens of a declaration, each with its names numbered by first appearance in the run."""
    tokens = TOKEN.findall(d.text)
    for i in range(len(tokens) - RUN + 1):
        seen = {}
        yield tuple(seen.setdefault(t, len(seen)) if re.match(r"[^\W\d]", t) and t not in KEYWORDS else t
                    for t in tokens[i:i + RUN])


def near(review=False):
    """Print the families of near copies, the largest first, and fail on one NEAR has no row for."""
    size = lambda d: len(d.text.rstrip().split("\n"))
    core = files(ROOT / "evidence" / "Constructions")
    found = [d for d in read(False)[0] if size(d) >= LINES and
             (review or (d.place != "Core" and (d.place != "evidence" or d.file in core)))]
    counts = [collections.Counter(runs(d)) for d in found]
    holders, shared = collections.defaultdict(list), collections.Counter()
    for i, count in enumerate(counts):
        for run, n in count.items():
            holders[run].append((i, n))
    for holding in holders.values():
        # A run in hundreds of declarations tells none apart; it is counted again for the pairs the others find.
        if len(holding) <= 250:
            for k, (i, n) in enumerate(holding):
                for j, m in holding[:k]:
                    shared[j, i] += min(n, m)
    parent = list(range(len(found)))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i
    for (i, j), n in shared.items():
        total = sum(counts[i].values()) + sum(counts[j].values())
        if 8 * n >= total and 2 * sum((counts[i] & counts[j]).values()) >= ALIKE * total:
            parent[root(i)] = root(j)
    families = collections.defaultdict(list)
    for i, d in enumerate(found):
        families[root(i)].append(d)
    saved = lambda family: sum(map(size, family)) - max(map(size, family))
    rows, bad = set(NEAR), False
    for family in sorted((f for f in families.values() if len(f) > 1), key=saved, reverse=True):
        row = " ".join(sorted(d.name for d in family))
        if review:
            print(f"{saved(family)} lines alike: " + ", ".join(
                f"{d.file.relative_to(ROOT.parent)}:{d.line} {d.name}" for d in family))
            continue
        bad |= row not in rows
        print(f"{saved(family)} lines alike: {NEAR.get(row, 'NOT ACCEPTED: state it once, or add its row to NEAR')}")
        for d in family:
            print(f"  {size(d):4} {d.file.relative_to(ROOT.parent)}:{d.line} {d.name}")
        rows.discard(row)
    if review:
        return False
    for row in rows:
        print(f"the row {row!r} of NEAR matches no family: delete it")
    return bad or bool(rows)


def split(tokens, at):
    """The tokens before and after the first `at` outside brackets; None after where there is none."""
    depth = 0
    for i, token in enumerate(tokens):
        if token in at and not depth:
            return tokens[:i], tokens[i + 1:]
        depth += (token in OPENING) - (token in CLOSING)
    return tokens, None


def stated(d):
    """A theorem's conclusion and its premises: its bound names numbered as the conclusion reads them, any other name
    without its namespaces. An instance or a type's name is no premise."""
    names, premises = {}, []

    def bind(tokens):
        while tokens and tokens[0] in OPENING:
            group, tokens = split(tokens[1:], CLOSING) if tokens[0] != "[" else (["_"], split(tokens[1:], CLOSING)[1])
            bind(group)
        bound, kind = split(tokens or [], ":")
        if kind:
            names.update(dict.fromkeys(bound))
            premises.extend([kind] * len(bound) if kind[0] not in ("Type", "Sort", "Prop") else [])

    def numbered(tokens, more):
        for token in tokens:
            name, _, field = token.partition(".")
            if name in names:
                if more and not names[name]:
                    names[name] = f"v{sum(map(bool, names.values()))}"
                yield f"{names[name] or '_'}.{field}"
            else:
                yield {"ℕ": "Nat", "ℤ": "Int"}.get(token, SPACE.sub("", token))
    front, rest = split(TOKEN.findall(head(d)), ":")
    bind(front)
    while rest and rest[0] == "∀":
        front, rest = split(rest[1:], ",")
        bind(front)
    while (parts := split(rest or [], "→"))[1]:
        premises.append(parts[0])
        rest = parts[1]
    return tuple(numbered(rest or [], True)), collections.Counter(tuple(numbered(p, False)) for p in premises)


def restated():
    """Print our theorems that a deployed one gives as it stands, and fail on one neither table has a row for."""
    ours, theirs = [], collections.defaultdict(list)
    for d in read(True)[0]:
        if d.kind in ("theorem", "lemma") and d.place != "Core":
            conclusion, premises = stated(d)
            if len(conclusion) >= SHORTEST:
                theirs[conclusion].append((d, premises)) if d.place == "deployed" else ours.append((d, conclusion, premises))
    rows, bad = set(RESTATED), False
    for d, conclusion, premises in ours:
        given = [e for e, needed in theirs.get(conclusion, ()) if not needed - premises]
        if given:
            why = {**DEPLOYED, **RESTATED}.get(d.name)
            bad |= not why
            print(f"{d.file.relative_to(ROOT.parent)}:{d.line} {d.name} is {given[0].name} "
                  f"({given[0].file.relative_to(ROOT.parent)}): {why or 'NOT ACCEPTED: read it, or add a row to RESTATED'}")
            rows.discard(d.name)
    for row in rows:
        print(f"the row {row!r} of RESTATED matches no theorem: delete it")
    return bad or bool(rows)


def main():
    if "--restated" in sys.argv[1:]:
        return restated()
    if "--review" in sys.argv[1:]:
        return near(review=True)
    if "--near" in sys.argv[1:]:
        return near()
    deployed = "--deployed" in sys.argv[1:]
    found, libraries = read(deployed)
    where = lambda d: f"{d.file.relative_to(ROOT.parent)}:{d.line} {d.name}"
    groups = collections.defaultdict(list)
    for d in found:
        for key in set(keys(d)):
            groups[key].append(d)
    errors, reported, excused = [], set(), set()
    allowed = {**TWICE, **(DEPLOYED if deployed else {})}
    for (kind, _), copies in groups.items():
        ours = [d for d in copies if d.place != "deployed"]
        if any(d.place == "deployed" for d in copies):
            # --deployed has its own list of allowed cross-package dependencies.
            ours = [d for d in ours if d.place != "Core"]
        named = tuple(where(d) for d in copies)
        if not ours or len({d.file for d in copies}) < 2 or named in reported:
            continue
        reported.add(named)
        # A row excuses our declarations by name, so one more copy of ours is a new group.
        row = " ".join(sorted(d.name for d in ours))
        if allowed.get(row, "").strip() and (row in TWICE or any(d.place == "deployed" for d in copies)):
            excused.add(row)
        else:
            errors.append(f"one {kind} in {len(copies)} places: " + "; ".join(named) + ". Keep the deployed one, "
                          "else Core's, else Common's, else the one in the lower file, and read it from the others.")
    errors += [f"the exception {row!r} matches no group: delete its row" for row in allowed if row not in excused]
    common = {d.name: d for d in found if d.place == "Common"}
    for d in found:
        if d.place in libraries and d.place != "Common" and d.name in common:
            errors.append(f"{where(d)} is defined by {where(common[d.name])}. Use Common's, or name what differs.")
    print("\n".join(errors) if errors else
          f"No duplicate among {len({d.place for d in found})} places ({len({d.file for d in found})} files): Core, "
          f"Common, {len(libraries) - 1} libraries, the evidence and the proofs about them" +
          (", and the deployed Lean" if deployed else "") + f"; {len(allowed)} exceptions")
    return bool(errors)


if __name__ == "__main__":
    sys.exit(main())
