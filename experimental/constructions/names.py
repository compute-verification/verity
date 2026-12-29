#!/usr/bin/env python3
"""Refuse a name in backticks that points at nothing, in the prose a reader starts from: the entries, the README, the
umbrellas and Flock's map (PROSE). Run by check.sh; reads the sources alone, so a name Lean makes is not seen, and a
span with a space or an operator in it is not read.

A file is looked for in the library and the proofs the text is about, then under each of BASES in order, with and
without `.lean`, then, if the citation has a directory, as the end of any path of the repository. A module's name in
dots, or a bare one of the text's own, counts as its file. A name is declared where a full name is it or ends in it
after a dot, and the declaration must be near: in the library and the proofs the text is about (with Flock's argument
for Spot and for the map), or, unless it is in OWN, in Common, Core, the two lists or the files the packages share. A
variable or a hypothesis there counts. The text is about the citing file's construction; in the README and in
`Constructions.lean`, about the one its table row or list item names first, or else about all. A match in another
construction is a finding. One in the deployed Lean counts if the citation has a dot or a capital, or if the near code
uses the name. In `name` (`File.lean`), and beside a file in a table, that file must declare the name."""
import collections, functools, os, pathlib, re, subprocess, sys

from unread import PAIRS, code

REPO = pathlib.Path(__file__).resolve().parents[2]
LIBRARIES, PACKAGES = "experimental/constructions", "security/Proofs/Constructions"
ARGUMENT, GRAPHS = "security/Proofs/Constructions/Flock", f"{LIBRARIES}/Flock"
UMBRELLAS = [package for package in PAIRS.values() if package]
PROSE = [f"{LIBRARIES}/README.md", f"{GRAPHS}.lean", *(f"{LIBRARIES}/{library}.lean" for library in PAIRS),
         f"{PACKAGES}.lean", *(f"{PACKAGES}/{package}.lean" for package in UMBRELLAS), f"{ARGUMENT}.lean"]
BASES = [LIBRARIES, PACKAGES, ARGUMENT, GRAPHS, "security/Proofs/Flock", "security/Proofs", "security", "experimental",
         "experimental/evidence", "experimental/evidence/flock", "", "tools/verity/configurations"]
CORE = ["experimental/verity", "experimental/security"]
LISTS = ["verity/protocols/remote/verifier/lean", "verity/protocols/onsite/verifier/lean"]
FLOCK = [ARGUMENT, GRAPHS, "experimental/evidence/Constructions/Flock", "security/Proofs/Veil"]
SHARED = [f"{PACKAGES}/{p.stem}.lean" for p in sorted((REPO / PACKAGES).glob("*.lean")) if p.stem not in UMBRELLAS]
OURS = [LIBRARIES, PACKAGES, "experimental/evidence", *CORE, *LISTS, *FLOCK]

# The exceptions: a file, a citation in it, and why it stands. A row that excuses nothing fails.
WIRE = "a word on the wire, not a name in Lean"
EXCEPTIONS = {
    ("Constructions.lean", "vm.max_map_count"): "a setting of Linux",
    ("Constructions.lean", "relay_check"): "a Python module",
    ("Constructions.lean", "absent"): WIRE,
    ("Constructions.lean", "foreign_bits"): WIRE,
}

WORDS = {"Prop", "Type", "Nat", "Int", "Bool", "List", "String", "Option", "Array", "Fin", "Decidable", "Strategy",
         "simp", "omega", "decide", "rfl", "sorry", "true", "false", "theorem", "lemma", "def", "example", "instance",
         "lean", "Name", "PREFIX"}
# What every library has under one name: another's, Common's or Core's does not stand for it.
OWN = {"headline", "accepts", "accepted", "accepts_holds", "graph", "honest", "complete", "satisfiable", "point", "refines"}
IDENTIFIER = re.compile(r"[^\W\d][\w'!?₀-₉]*(?:\.[^\W\d][\w'!?₀-₉]*)*")
VARIABLE = re.compile(r"[^\W\d]{1,2}|[^\W\d]{1,3}[₀-₉]+")
PATH = re.compile(r"[\w.*-]+(?:/[\w.*-]+)*/?")
EXTENSION = re.compile(r"\.(?:lean|py|sh|md|toml|cjs)$")
SPAN = re.compile(r"`([^`]+)`")
MODIFIERS = (r"(?:open\s[^\n]*\sin\s+)?(?:@\[[^\]\n]*\]\s*)*"
             r"(?:(?:private|protected|noncomputable|partial|scoped|local|unsafe|nonrec)\s+)*")
KINDS = "theorem|lemma|def|abbrev|structure|inductive|class|instance|opaque|axiom|alias"
DECLARATION = re.compile(rf"\s*{MODIFIERS}(class\s+inductive|{KINDS})\s+([^\s({{\[:]+)")
SCOPE = re.compile(r"(?:noncomputable\s+)?(namespace|section|mutual|end)\b[ \t]*(\S*)")
BINDER = re.compile(r"[({]((?:[^\W\d][\w'₀-₉]*\s+)+):(?!=)")
FIELD = re.compile(r"  \(?((?:[^\W\d][\w'₀-₉]*\s+)+)(?=[:({\[])")
CONSTRUCTOR = re.compile(r"\s*\|\s*([^\W\d][\w'₀-₉]*)")
Declared = collections.namedtuple("Declared", "name path kind")


def declarations(path):
    """Every name a file declares, with the namespaces open there, and the names its declarations bind."""
    scopes, owner, kind = [], None, ""
    text = code((REPO / path).read_text())
    for line in text.split("\n"):
        if m := SCOPE.match(line):
            if m[1] == "end":
                scopes = scopes[:-1]
            else:
                scopes.append(m[2] if m[1] == "namespace" else "")
                if scopes[-1]:
                    yield Declared(".".join(s for s in scopes if s), path, "namespace")
            owner = None
        elif (m := DECLARATION.match(line)) and m[2] != "where":
            outer = [] if m[2].startswith("_root_.") else [s for s in scopes if s]
            owner, kind = ".".join([*outer, m[2].removeprefix("_root_.")]), m[1]
            yield Declared(owner, path, kind)
        elif owner and kind in ("structure", "class") and (m := FIELD.match(line)):
            yield from (Declared(f"{owner}.{n}", path, "field") for n in m[1].split())
        if owner and "inductive" in kind:
            yield from (Declared(f"{owner}.{n}", path, "constructor") for n in CONSTRUCTOR.findall(line))
    for m in BINDER.finditer(text):
        yield from (Declared(n, path, "binder") for n in m[1].split())


def under(path, trees):
    return any(path == t or path == t + ".lean" or path.startswith(t + "/") for t in trees)


class Tree:
    def __init__(self):
        self.files = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=REPO, capture_output=True, text=True,
                                    check=True).stdout.split("\n")
        self.files = [f for f in self.files if (REPO / f).is_file()]
        self.short = collections.defaultdict(list)
        self.index(f for f in self.files if f.endswith(".lean") and under(f, OURS))

    def index(self, files):
        for f in files:
            for d in declarations(f):
                self.short[d.name.split(".")[-1]].append(d)

    def deployed(self, names):
        """Index the files outside ours that seem to declare one of these names and write all its parts."""
        if names:
            one = "(" + "|".join(sorted({n.split(".")[-1] for n in names})) + ")"
            line = rf"(^|[^[:alnum:]_])({KINDS}|namespace) +([^ ]*\.)?{one}([^[:alnum:]_']|$)|^  (\| *)?{one} :"
            found = subprocess.run(["git", "grep", "-lE", "-e", line, "--", "*.lean", *(f":!{t}" for t in OURS)],
                                   cwd=REPO, env={**os.environ, "LC_ALL": "C"}, capture_output=True, text=True).stdout.split("\n")
            texts = {f: (REPO / f).read_text() for f in found if f}
            self.index(f for f, text in texts.items() if any(all(part in text for part in n.split(".")) for n in names))

    def named(self, name):
        return [d for d in self.short[name.split(".")[-1]] if d.name == name or d.name.endswith("." + name)]

    @functools.cache
    def words(self, trees):
        """Every identifier the code of some trees writes."""
        return {w for f in self.files if f.endswith(".lean") and under(f, trees)
                for w in re.findall(r"[^\W\d][\w'!?₀-₉]*", code((REPO / f).read_text()))}


def place(name):
    """The trees of a construction, by its library's name or its package's."""
    name = name.removesuffix(".lean")
    for library, package in PAIRS.items():
        if name in (library, package):
            flock = [] if library != "Spot" else FLOCK
            return [f"{LIBRARIES}/{library}"] + ([f"{PACKAGES}/{package}"] if package else []) + flock
    if name in ("Flock", "Proofs/Constructions/Flock") or name.startswith("Proofs/Constructions/Flock/"):
        return FLOCK + [f"{LIBRARIES}/Spot"]


EVERY = [t for name in PAIRS for t in place(name)] + FLOCK


def about(prose, line):
    """The trees the text at a line is about."""
    if prose == f"{ARGUMENT}.lean":
        return place("Flock")
    own = place(pathlib.Path(prose).stem)
    if own:
        return own
    start = re.match(r"\s*(?:\||- )[^`|]*`([^`]+)`", line)
    return start and place(start[1]) or EVERY


def is_path(text):
    if not PATH.fullmatch(text) or re.search(r"(?:^|/)v\d+(?:/|$)", text):
        return False
    head = text.split("/")[0]
    return bool(EXTENSION.search(text)) or "/" in text and (head[0].isupper() or any((REPO / b / head).exists() for b in BASES))


def resolve(tree, text, bases, tail=True):
    """The files a path means, beside one of the bases."""
    text = re.sub(r"\bName\b", "*", text.rstrip("/"))
    for base in bases:
        for end in ("", ".lean"):
            if found := [str(p.relative_to(REPO)) for p in (REPO / base).glob(text + end)]:
                return found
    return [f for f in tree.files if tail and "/" in text and f.endswith((f"/{text}", f"/{text}.lean"))]


def citations(prose):
    """Each citation of a file with its line, the trees it is about and the file said to hold it."""
    text = (REPO / prose).read_text()
    lines = text.split("\n")
    fenced = re.sub(r"~~~.*?~~~", lambda m: re.sub(r"[^\n]", " ", m[0]), text, flags=re.S)
    spans = [(m, text.count("\n", 0, m.start())) for m in SPAN.finditer(fenced)]
    said = lambda i: " ".join(spans[i][0][1].split())
    gap = lambda i: text[spans[i][0].end():spans[i + 1][0].start()] if i + 1 < len(spans) else ""
    held = {}
    for i in range(len(spans)):
        # `name` (`File`), and in a table `name`, `other`, `File.lean` and `File.lean` `name`, `other`.
        if re.fullmatch(r"\s*\(", gap(i)) and not gap(i + 1).startswith(":") and (
                is_path(said(i + 1)) or re.fullmatch(r"[A-Z]\w*", said(i + 1))):
            held[i] = said(i + 1)
        if lines[spans[i][1]].startswith("|") and said(i).endswith(".lean"):
            j, between = i + 1, " "
            while j < len(spans) and gap(j - 1) == between and not is_path(said(j)):
                held[j], j, between = said(i), j + 1, ", "
            j = i - 1
            while j >= 0 and j not in held and gap(j) in (", ", " and ") and not is_path(said(j)):
                held[j], j = said(i), j - 1
    for i, (m, at) in enumerate(spans):
        # A list item's later lines are about what its first names.
        top = at
        while top and re.match(r"  +\S", lines[top]) and prose.endswith(".md") and not re.match(r"\s*- ", lines[top]):
            top -= 1
        yield said(i), at + 1, about(prose, lines[top]), held.get(i)


def main():
    tree, errors, excused = Tree(), [], set()
    cited = [(prose, *c) for prose in PROSE for c in citations(prose)]
    names = [c for c in cited if IDENTIFIER.fullmatch(c[1]) and not is_path(c[1])
             and c[1] not in WORDS and not VARIABLE.fullmatch(c[1])]
    paths = [c for c in cited if is_path(c[1])]
    shared = [f"{LIBRARIES}/Common", *CORE, *LISTS, *SHARED]
    near = lambda d, text, trees: under(d.path, trees) or text not in OWN and under(d.path, shared)
    module = lambda text, trees: resolve(tree, text.replace(".", "/"), BASES if "." in text else trees)
    left = [c for c in names if not any(near(d, c[1], c[3]) for d in tree.named(c[1])) and not c[1].startswith("Lean.")
            and not (c[1].split(".")[-1][0].isupper() and module(c[1], c[3]))]
    before = lambda text: text.rpartition(".")[0]
    tree.deployed({c[1] for c in left} | {b for c in left if (b := before(c[1])).split(".")[-1][:1].islower()})

    def fail(prose, line, text, why):
        if (pathlib.Path(prose).name, text) in EXCEPTIONS:
            excused.add((pathlib.Path(prose).name, text))
        else:
            errors.append(f"{prose}:{line} `{text}`: {why}")

    for prose, text, line, trees, _ in paths:
        if not resolve(tree, text, [*trees, *BASES]):
            fail(prose, line, text, "no such file")
    for prose, text, line, trees, file in names:
        files = file and ([f for t in trees for f in resolve(tree, file, [t], False)] or
                          is_path(file) and resolve(tree, file, BASES))
        if files and not any(d.kind != "binder" and under(d.path, files) for d in tree.named(text)):
            fail(prose, line, text, f"not declared in {file}, but in "
                 + (", ".join(sorted({d.path for d in tree.named(text) if d.kind != "binder"})[:3]) or "no file"))
    for prose, text, line, trees, _ in left:
        found = tree.named(text)
        if any(d.kind != "binder" and not under(d.path, OURS) for d in found) and (
                "." in text or text[0].isupper() or text in tree.words(tuple(trees))):
            continue
        # `Period.protocol.check` is a field of a definition.
        if "." in before(text) and any(d.kind == "def" for d in tree.named(before(text))):
            continue
        places = sorted({d.path for d in found if d.kind != "binder"})
        fail(prose, line, text, "declared only in " + ", ".join(places[:3]) if places else "no such declaration")
    errors += [f"the exception {row} excuses nothing: delete it" for row in EXCEPTIONS if row not in excused]
    print("\n".join(errors) if errors else f"{len(names)} names and {len(paths)} files cited in {len(PROSE)} places exist")
    return bool(errors)


if __name__ == "__main__":
    sys.exit(main())
