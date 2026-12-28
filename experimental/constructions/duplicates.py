#!/usr/bin/env python3
"""Refuse a definition or theorem stated twice across Core, Common and the construction libraries, and a
library's own definition of a name Common defines. Run by check.sh; reads the sources alone."""
import collections, pathlib, re, sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent

# Libraries not yet ported to Common, and since when. A port removes its line; nothing adds one.
UNPORTED = {
    "ForcedReads": "2026-12-28",
    "Network": "2026-12-28",
    "PearlPlus": "2026-12-28",
    "PoUB": "2026-12-28",
    "PoUS": "2026-12-28",
    "Policy": "2026-12-28",
    "Registration": "2026-12-28",
    "Spot": "2026-12-28",
    "Wipe": "2026-12-28",
}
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


def main():
    found = [d for area in ("verity", "security") for p in sorted((ROOT / area).rglob("*.lean")) for d in declarations(p, "Core")]
    libraries = sorted(p.stem for p in HERE.glob("*.lean"))
    for library in libraries:
        found += [d for p in sorted((HERE / library).rglob("*.lean")) for d in declarations(p, library)]
    errors = [f"UNPORTED names {name}, which is no library" for name in UNPORTED if name not in libraries]
    held = [d for d in found if d.place not in UNPORTED]
    where = lambda d: f"{d.file.relative_to(ROOT)}:{d.line} {d.name}"
    groups = collections.defaultdict(list)
    for d in held:
        for key in keys(d):
            groups[key].append(d)
    reported = set()
    for (kind, _), copies in groups.items():
        named = tuple(where(d) for d in copies)
        if len({d.place for d in copies}) > 1 and named not in reported:
            reported.add(named)
            errors.append(f"one {kind} in {len(copies)} places: " + "; ".join(named) +
                          ". Keep Core's, else Common's; else move it to Common.")
    common = {d.name: d for d in held if d.place == "Common"}
    for d in held:
        if d.place not in ("Common", "Core") and d.name in common:
            errors.append(f"{where(d)} is defined by {where(common[d.name])}. Use Common's, or name what differs.")
    print("\n".join(errors) if errors else
          f"No duplicate among Core, Common and {len(libraries) - 1 - len(UNPORTED)} ported libraries")
    return bool(errors)


if __name__ == "__main__":
    sys.exit(main())
