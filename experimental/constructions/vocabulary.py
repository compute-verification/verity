#!/usr/bin/env python3
"""Refuse a second name for a concept in the construction libraries and in the proofs about them. Run by check.sh;
reads the sources alone. The table is the glossary: a concept has one name, and a row lists what may not stand for it."""
import collections, pathlib, re, sys

from duplicates import blank_comments

ROOT = pathlib.Path(__file__).resolve().parents[2]
LIBRARIES = "experimental/constructions"
PACKAGES = "security/Proofs/Constructions"
ARGUMENT = "security/Proofs/Flock/Argument"
MASKED = "security/Proofs/Flock/Masked"
VEIL = "security/Proofs/Veil"
PROOFS = (PACKAGES, ARGUMENT, MASKED, VEIL)
EVERYWHERE = (LIBRARIES, *PROOFS)

# prose is a pattern for comments, outside backticks; code, one for everything else; trees, where the row holds.
# exceptions: a path, and why the pattern means something else there. since: a path not yet ported, and since when.
# A port removes its line; nothing adds one.
Row = collections.namedtuple("Row", "concept name prose code trees exceptions since", defaults=(None, None, EVERYWHERE, {}, {}))
START = "2026-12-29"


def since(*paths):
    return dict.fromkeys(paths, START)


GLOSSARY = [
    Row("the chance of an event, in the proofs", "Claims.Pr as a real number, Game.prCoin as a measure",
        code=r"\b(?:Pouw|Pous)\.pr\b|\bprUniform\b"
             r"|open _root_\.(?:Pouw|Pous) \([^)]*\bpr\b|open [^\n(]*\bPouw\.RelativeSecurity\b",
        trees=PROOFS,
        exceptions={f"{PACKAGES}/Chance.lean": "the conversions"},
        since=since(f"{PACKAGES}/Poub")),
    Row("a conversion between two forms of a chance", "a lemma of Constructions/Chance.lean",
        code=r"unfold[^\n]*\b(?:Pr|pr|prUniform|prCoin)\b|simp(?: only)? \[[^\]\n]*\bClaims\.(?:Pr|prUniform)\b"
             r"|\b(?:claims_pr|toReal_pr|pouw_pr_eq|pr_eq_toReal|ofReal_pr_eq_prCoin)\b"
             r"|theorem (?:hits_range|hits_words|card_le_hits)\b",
        trees=PROOFS,
        exceptions={f"{PACKAGES}/Chance.lean": "the conversions"},
        since=since(f"{PACKAGES}/Poub")),
    Row("the count of the outcomes an event holds at, in a library", "Verity.hits", code=r"\bdef share\b",
        trees=(LIBRARIES,)),
    Row("a piece of Flock: zerocheck, lincheck, ring switch, opening", "phase", prose=r"\bstages?\b",
        trees=(ARGUMENT, MASKED, VEIL),
        exceptions={f"{ARGUMENT}/Spot": "SPOT's sampling levels", f"{ARGUMENT}/Numbers.lean": "SPOT's sampling levels",
                    f"{ARGUMENT}.lean": "SPOT's sampling levels"}),
    Row("a sampling level of SPOT", "stage", prose=r"\bphases?\b", trees=(f"{LIBRARIES}/Spot", f"{ARGUMENT}/Spot")),
    Row("the argument, and the one that hides its witness", "Flock, masked Flock",
        prose=r"\b(?:plain|zk|clear|unmasked) Flock\b"),
    Row("who an accept is against", "any prover", prose=r"\bstrateg(?:y|ies)\b",
        exceptions={ARGUMENT: "the table game's strategy that a prover gives",
                    MASKED: "the table game's strategy that a prover gives"},
        since=since(f"{PACKAGES}/Poub")),
    Row("who an accept is against, beside a game's strategies", "any prover",
        prose=r"\b(?:any|every|all|cheating|adversarial) strateg(?:y|ies)\b", trees=(ARGUMENT, MASKED),
        since=since(MASKED)),
    Row("a hypothesis",
        "its kind: no assumption, break returned, primitive idealized (named), trust in a named device, hardware bound, "
        "enforced by the protocol, still to be proved",
        prose=r"\bideal model\b"),
    Row("a library's main theorem", "headline", prose=r"\b(?:main|key|central) (?:theorem|result)s?\b"),
    Row("a concrete choice of parameters", "point, point_error", prose=r"\bparameter (?:set|setting|choice)s?\b",
        code=r"\b(?:theorem|def) (?:concrete|example|numeric)\w*_(?:error|bound)\b"),
    Row("the verifier's check, in a library", "accepts", code=r"\bdef (?:verify|verifies|isAccepted|valid)\b",
        trees=(LIBRARIES,)),
    Row("the prover that follows the protocol", "honest",
        prose=r"\b(?:legitimate|compliant|faithful|well-behaved) prover\b"),
    Row("a protocol's parameter record", "Params", code=r"\bstructure \w*(?:Config|Parameters|Settings|Options)\b"),
    Row("a trusted measuring device", "Attester",
        prose=r"\bnetwork certifiers?\b|\bwardens?\b|\btaps?\b|\bmemory (?:challenger|certifier)s?\b|\bmeasuring devices?\b",
        since=since(f"{PACKAGES}/Poub")),
    Row("a trusted measuring device, as a type", "Attester", code=r"\b(?:structure|def|abbrev) (?:\w+\.)*\w*[dD]evice\b",
        trees=(f"{LIBRARIES}/Network", f"{PACKAGES}/Network", f"{PACKAGES}/Wipe")),
    Row("a period's window as the network attester reports it, as a type", "ExecutionPhase", code=r"\bPhase\b",
        trees=(f"{LIBRARIES}/Network",)),
    Row("the opened rows and leaf of a tile, as a type", "TileOpening", code=r"\bstructure Opening\b", trees=(LIBRARIES,)),
    Row("a record or a type that is not numbers on the wire", "a name for its role, not Words",
        code=r"\bstructure Words\b|^ +Words : Type\b", trees=(LIBRARIES,)),
    Row("what the honest prover holds, as a type", "Witness", code=r"\bstructure (?:Work|Holder|Plan)\b", trees=(LIBRARIES,),
        since=since(f"{LIBRARIES}/PoUB")),
    Row("the honest prover's next message from what it has seen, as one function", "honestReply",
        code=r"\bdef answer\b", trees=(LIBRARIES,),
        exceptions={f"{LIBRARIES}/Network": "its graph takes the declaration and the answers as two functions"}),
    Row("what an accept says of the opened values", "Holds, in the namespace of what is opened",
        code=r"\bdef (?:Equation|Attested)\b", trees=(LIBRARIES,)),
    Row("that the check passing gives that relation", "accepts_holds",
        code=r"\btheorem (?:accepts_sound|attested|held_attested|tileCheck_equation|window_holds|accepted_holds)\b",
        trees=(LIBRARIES,), since=since(f"{LIBRARIES}/PoUB")),
    Row("the finder of a run's break", "findBreak, with what is broken where a library has several",
        code=r"\bdef (?:[A-Z]\w*\.)?(?:collision|broken|forgery|forgeries|twofold\?|across|reread|openings(?= \(commit)"
             r"|(?:bind|first|hash|store|pass|continuation)Pair|(?:audit|opened|opens|run)Collision)(?!\w)",
        trees=(LIBRARIES,), since=since(f"{LIBRARIES}/PoUB")),
    Row("a run accepted although the claim fails", "Failure", code=r"\bdef Device\.Kept\b", trees=(LIBRARIES,)),
    Row("that the honest run is accepted, proved", "complete",
        code=r"\b(?:theorem|def) (?:Toy\.)?(?:[hH]onestRunAccepted|honest_accepted)\b", trees=(LIBRARIES,)),
    Row("that the headline's hypotheses hold together", "satisfiable", code=r"\btheorem rules_hold\b", trees=(LIBRARIES,)),
    Row("the headline at a concrete choice of parameters", "point", code=r"\btheorem h200_(?:point|satisfiable)\b",
        trees=(LIBRARIES,)),
    Row("what a run of the graph returns", "verdict", code=r"\bdef play\b", trees=(f"{LIBRARIES}/Spot",)),
    Row("one free share at most a factor of another", "WithinFactor", code=r"\bdef Within\b",
        trees=(f"{LIBRARIES}/ForcedReads",)),
    Row("what a wiped server gives back of its prior content", "recover, Recovers",
        code=r"\bkeep :|\bDevice\.Keeps\b", trees=(f"{LIBRARIES}/Wipe",)),
    Row("the outcomes, messages or challenges of a run", "set, sequence, distribution",
        prose=r"\blists? of (?:challenges|messages|blocks|stages|provers|runs)\b"),
]


def blank_code(text):
    """The text's comments alone, line numbers kept, with what stands in backticks blanked."""
    out, depth, i = [], 0, 0
    while i < len(text):
        if text.startswith("/-", i):
            depth, i = depth + 1, i + 2
        elif depth and text.startswith("-/", i):
            depth, i = depth - 1, i + 2
            out.append(" . ")
        elif not depth and text.startswith("--", i):
            end = text.find("\n", i)
            end = len(text) if end < 0 else end
            out.append(text[i + 2:end])
            i = end
        else:
            out.append(text[i] if depth or text[i] == "\n" else "")
            i += 1
    return re.sub(r"`[^`]*`", lambda m: "`" + "\n" * m[0].count("\n") + "`", "".join(out))


def under(path, tree):
    return path == tree or path == tree + ".lean" or path.startswith(tree + "/")


def sources():
    for tree in EVERYWHERE:
        top = ROOT / f"{tree}.lean"
        for p in ([top] if top.exists() else []) + sorted((ROOT / tree).rglob("*.lean")):
            text = p.read_text()
            yield str(p.relative_to(ROOT)), blank_code(text), blank_comments(text)


def main():
    files, errors = list(sources()), []
    waiting = 0
    for row in GLOSSARY:
        used = set()
        for path, prose, code in files:
            if not any(under(path, tree) for tree in row.trees) or any(under(path, e) for e in row.exceptions):
                continue
            # A phrase may break across two lines.
            for text, pattern in ((prose, (row.prose or "").replace(" ", r"\s+")), (code, row.code)):
                flags = re.MULTILINE | (re.IGNORECASE if text is prose else 0)
                for m in re.finditer(pattern, text, flags) if pattern else ():
                    held = next((e for e in row.since if under(path, e)), None)
                    if held:
                        used.add(held)
                        waiting += 1
                    else:
                        errors.append(f"{path}:{text.count(chr(10), 0, m.start()) + 1} \"{' '.join(m[0].split())}\": "
                                      f"the name of {row.concept} is {row.name}.")
        errors += [f"vocabulary.py: \"{row.concept}\" waits for {e}, which has none left. Remove its line."
                   for e in row.since if e not in used]
    print("\n".join(errors) if errors else
          f"One name for each of {len(GLOSSARY)} concepts; {waiting} uses of another name wait for a port")
    return bool(errors)


if __name__ == "__main__":
    sys.exit(main())
