#!/usr/bin/env python3
"""Refuse a definition or theorem stated in two files, one of them ours: Core, Common, the construction libraries, the
evidence and the proofs about both; and a library's own definition of a name Common defines. Run by check.sh; reads the
sources alone. `--deployed` adds every other Lean file of `security/`, and takes a minute. `--near` instead lists the
families of near copies among our declarations: one argument at two parameters, whatever its names."""
import collections, pathlib, re, sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
PROOFS = ROOT.parent / "security/Proofs"

# The exceptions: our copies in one group, by name, and why they stay. A row that matches no group fails.
TWICE = {}
# The same for a copy of a deployed declaration, read under `--deployed`.
MATHLIB = "ours is built without Mathlib, which the deployed file imports"
HEAVY = "the deployed file imports far more than ours: "
OTHERS = "one name for two definitions: "
DEPLOYED = {
    "Verity.Flock.Argument.Prover.tabulated": MATHLIB,
    "Verity.Flock.Argument.Prover.coinOf": MATHLIB,
    "Verity.Flock.Argument.bind_ok": MATHLIB,
    "Verity.Local.ok_bind": "`Flow.lean` reads Core alone",
    "Verity.Local.error_bind": MATHLIB,
    "Verity.Flock.Argument.Verifier.lm_throw": MATHLIB,
    "Verity.Flock.Argument.Verifier.openingInit": MATHLIB,
    "Verity.Flock.Argument.Verifier.pointOf": MATHLIB,
    "Verity.Flock.Argument.Verifier.check_ok": MATHLIB,
    "Verity.Rows.length512": "the programs that read a row are built without the proofs",
    "Verity.Constructions.Network.getElem?_flatMap_range": "the deployed one is private",
    "Verity.Constructions.Poub.Accept.push_get!": HEAVY + "all of Mathlib",
    "Verity.Constructions.Poub.get!_modify": HEAVY + "Flock's proofs",
    "Verity.Constructions.Pouw.Refines.locate": HEAVY + "Flock's recursion",
    "Verity.Constructions.Pouw.Refines.toOption_eq_some": HEAVY + "Pearl+'s witnesses",
    "FlockArgument.tableOut": HEAVY + "a hundred modules of Flock's proofs",
    "Verity.Constructions.Poub.Library.Fixed.trans": OTHERS + "`Fixed`",
    "Verity.Constructions.Wipe.enc_inj": OTHERS + "`enc`",
    "FlockArgument.Direct.view": HEAVY + "`Replay/LigeritoModel.lean`, nine hundred modules, below every file of ours",
    "FlockArgument.Direct.Keeps.bind": OTHERS + "`Keeps`",
}
# The near copies that stay, by name, and why. A row that matches no family fails, and so does a family with no row.
PINNED = "the statements are read by name, each with its own premises, and one is proved from the other"
GRAPHS = "two graphs, a kind and a wire each of its own: one lemma already evaluates a step of both"
LISTS = "two lists of names, a type each"
SIDES = "the plain and the masked half of a deployed pair, whose lemmas are stated apart: "
NEAR = {
    "FlockArgument.Spot.rate_registered_25 FlockArgument.Spot.spot_flock_registered": PINNED,
    "FlockArgument.knowledge_sound_of_setting_25_numbered FlockArgument.knowledge_sound_of_setting_numbered "
    "FlockArgument.knowledge_sound_of_setting_play FlockArgument.sound_of_setting_25_numbered "
    "FlockArgument.sound_of_setting_numbered": PINNED,
    "FlockArgument.Masked.shvzk_of_masked_fitted FlockArgument.Masked.shvzk_of_masked_fitted_key_play "
    "FlockArgument.Masked.shvzk_of_masked_fitted_play": PINNED,
    "FlockArgument.Spot.spot_flock FlockArgument.Spot.spot_flock_pair": PINNED,
    "figure_11 figure_3_05": PINNED,
    "headline headline_unbroken": PINNED,
    "Verity.Constructions.Poub.Library.relayed_credited_point Verity.Constructions.Poub.Library.relayed_point": PINNED,
    "Verity.Flock.Argument.Prover.merkle_accepts Verity.Flock.Argument.Prover.merkle_accepts_hm96": PINNED,
    "FlockArgument.Spot.TableCount FlockArgument.Spot.TableRate": "a count and a share, of one setting",
    "Verity.Flock.Argument.Prover.Kind.type Verity.Flock.Argument.Verifier.Kind.type": LISTS,
    "Verity.Flock.Argument.Prover.Kind Verity.Flock.Argument.Verifier.Kind": LISTS,
    "Verity.Flock.Argument.Prover.levelLeaves Verity.Flock.Argument.Prover.startedLeaves": LISTS,
    "Verity.Flock.Argument.Prover.openingReads Verity.Flock.Argument.Prover.repReads": LISTS,
    "Verity.Constructions.Network.Entry Verity.Flock.Argument.Registered": "two structures of unrelated fields",
    "FlockArgument.Masked.ReachesInnerZ FlockArgument.Masked.repHZ": "two deployed programs on one honest tape",
    "Toy.stackDecoderOn Toy.youngHonest": "two devices, each its own steps",
    "Toy.forgetter Toy.keeper": "two devices, each its own steps",
    "FlockArgument.Direct.plain_reduce_closed FlockArgument.Direct.reduce_closed": SIDES + "the phases' closed forms",
    "FlockArgument.Masked.op₀Z_none FlockArgument.op₀L_noOpens": SIDES + "the openings and what verifies them",
    "FlockArgument.Prover.setting_sessionP FlockArgument.Prover.setting_sessionPZk": SIDES + "the sessions",
    "FlockArgument.Direct.masked_ringSwitch_accepts FlockArgument.Direct.plain_ringSwitch_accepts":
        "both are `ringSwitch_complete`, at the masked party and the plain one",
    "FlockArgument.Direct.mirror_firstCoin FlockArgument.Direct.mirror_lastCoin": "one message and two, a line for each",
    "Verity.Flock.Argument.Verifier.masked_rep Verity.Flock.Argument.Verifier.plain_rep": SIDES + "the repetitions",
    "Verity.Flock.Argument.Verifier.queryLevel0_eq Verity.Flock.Argument.Verifier.queryLevel_eq":
        SIDES + "the queries of a level",
    "Verity.Flock.Argument.Prover.claim_eval Verity.Flock.Argument.Prover.round_eval "
    "Verity.Flock.Argument.Verifier.lane_eval": GRAPHS,
    "Verity.Flock.Argument.Verifier.claim_eval Verity.Flock.Argument.Verifier.round_eval": GRAPHS,
    "Verity.Flock.Argument.Prover.claimFlow Verity.Flock.Argument.Verifier.claimFlow": GRAPHS,
    "Verity.Flock.Argument.Prover.OpenCheck.proved Verity.Flock.Argument.Prover.OpenMaskedCheck.proved": GRAPHS,
    "Verity.Flock.Argument.Verifier.pointsFlow_eval Verity.Flock.Argument.Verifier.streamsFlow_eval": GRAPHS,
    "Verity.Flock.Argument.Prover.reduce_names Verity.Flock.Argument.Verifier.sumcheck_names": GRAPHS,
    "challenged replied": "the two actions that read the transcript, each unfolded once; what follows is `consumed`",
    "Verity.Flock.Argument.replay_challenge Verity.Flock.Argument.replay_reply": "both are `taken`, at a tag each",
    "Verity.Flock.Argument.Fits.length Verity.Flock.Argument.entries_length": "one recursion for each of two functions",
}
# A near copy has this many lines at least, and this share of its runs of five tokens in common.
LINES, ALIKE, RUN = 8, 0.8, 5
KEYWORDS = set("by have let show from exact rw simp simpa intro obtain rcases refine cases induction with at fun match if then "
               "else do return pure unfold only using constructor rfl omega ext apply where for in throw case split".split())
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


def normal(d, text):
    """The tokens of a text, with short names numbered by first appearance and its own name masked."""
    seen, out = {}, []
    for token in TOKEN.findall(text):
        if token == d.name.split(".")[-1]:
            token = "SELF"
        elif re.match(r"[^\W\d]", token) and len(token.rstrip("'0123456789₀₁₂₃₄₅₆₇₈₉")) <= 2:
            token = seen.setdefault(token, f"v{len(seen)}")
        out.append(token)
    return tuple(out)


def keys(d):
    whole = normal(d, d.text)
    if len(whole) >= SMALLEST:
        yield "body", whole
    if d.kind in ("theorem", "lemma"):
        # The statement ends at the first := outside brackets, or at the first equation's bar.
        depth, end = 0, len(d.text)
        for m in re.finditer(r"[(\[{⟨]|[)\]}⟩]|:=|\n\s*\|", d.text):
            if m[0] in "([{⟨":
                depth += 1
            elif m[0] in ")]}⟩":
                depth -= 1
            elif not depth:
                end = m.start()
                break
        statement = normal(d, d.text[:end])
        if len(statement) >= SMALLEST:
            yield "statement", statement


def files(root, but=()):
    return [p for p in sorted(root.rglob("*.lean")) if not {".lake", *but} & set(p.relative_to(root).parts)]


def read(deployed):
    """Every declaration with its place, and the libraries' names."""
    libraries = sorted(p.stem for p in HERE.glob("*.lean"))
    places = [("Core", files(ROOT / area)) for area in ("verity", "security")]
    places += [("Core", files(ROOT / "evidence" / area)) for area in ("legacy", "Examples", "Proofs")]
    places += [(library, files(HERE / library)) for library in libraries]
    places += [("evidence", files(ROOT / "evidence", ("legacy", "Examples", "Proofs")))]
    places += [("proofs", files(PROOFS / area)) for area in ("Constructions", "Flock/Argument")]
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


def near():
    """Print the families of near copies, the largest first, and fail on one NEAR has no row for."""
    size = lambda d: len(d.text.rstrip().split("\n"))
    core = files(ROOT / "evidence" / "Constructions")
    found = [d for d in read(False)[0] if (d.place != "Core") and size(d) >= LINES
             and (d.place != "evidence" or d.file in core)]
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
        bad |= row not in rows
        print(f"{saved(family)} lines alike: {NEAR.get(row, 'NOT ACCEPTED: state it once, or add its row to NEAR')}")
        for d in family:
            print(f"  {size(d):4} {d.file.relative_to(ROOT.parent)}:{d.line} {d.name}")
        rows.discard(row)
    for row in rows:
        print(f"the row {row!r} of NEAR matches no family: delete it")
    return bad or bool(rows)


def main():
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
        ours = [d for d in copies if d.place not in ("Core", "deployed")]
        named = tuple(where(d) for d in copies)
        if not ours or len({d.file for d in copies}) < 2 or named in reported:
            continue
        reported.add(named)
        # A row excuses our declarations by name, so one more copy of ours is a new group.
        row = " ".join(sorted(d.name for d in ours))
        if row in allowed and (row in TWICE or any(d.place == "deployed" for d in copies)):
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
