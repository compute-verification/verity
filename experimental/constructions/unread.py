#!/usr/bin/env python3
"""List every declaration of the constructions, their proofs, Flock's argument and its graphs that nothing reads.

    unread.py [PREFIX...]    after `lake build` in security/Proofs; exit 1 if a module with a PREFIX has one

Read: what a root reaches. The roots are the names in backticks in an entry (ENTRIES), each `Open.lean`, every use
outside a declaration (`#guard`, `example`), a macro's text, `main`, an instance (a guard's use of one leaves no
trace), and every use in a file outside these trees. A name in any other comment reads nothing. An edge is a
constant that a type or a value uses, or a name written in a declaration, so a lemma `simp` was given counts."""
import collections, json, pathlib, re, subprocess, sys, tempfile

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
PROOFS = REPO / "security/Proofs"
TREES = {"constructions.Flock": "experimental", "constructions": "experimental",
         "Proofs.Constructions.Flock": "security", "Proofs.Constructions": "security",
         "evidence.Constructions.Flock": "experimental"}  # the first that holds a module is its tree
FLOCK = "constructions.Flock", "Proofs.Constructions.Flock", "evidence.Constructions.Flock"
# A library and the proofs about its deployed check: a bare name in either's entry is looked up in both.
PAIRS = {"PearlPlus": "PearlPlus", "PoUS": "PoUS", "PoUB": "PoUB", "Network": "Network", "Wipe": "Wipe",
         "Registration": "Registration", "Policy": "Policy", "FlockTyped": "FlockTyped", "Spot": None, "ForcedReads": None,
         "Common": None}

# One line a constant: module, name, the constants its type and value use. Each .olean is read on its own.
DUMP = r'''
import Lean
open Lean
def used (c : ConstantInfo) : NameSet :=
  let s := c.type.getUsedConstants ++ ((c.value? (allowOpaque := true)).map (·.getUsedConstants)).getD #[] ++
    match c with
    | .inductInfo v => (v.ctors ++ v.all).toArray
    | .ctorInfo v => #[v.induct]
    | .recInfo v => v.all.toArray ++ (v.rules.toArray.map (·.rhs.getUsedConstants)).flatten
    | _ => #[]
  s.foldl (·.insert ·) {}
unsafe def main (args : List String) : IO Unit := do
  let mut all := #[]
  let mut ours : NameSet := {}
  for line in ← IO.FS.lines args[0]! do
    let [m, p] := line.splitOn "\t" | continue
    let mut parts : Array System.FilePath := #[p]
    for e in [".server", ".private"] do if ← System.FilePath.pathExists (p ++ e) then parts := parts.push (p ++ e)
    let mut seen : NameSet := {}
    -- the last part holds the full bodies
    for (d, _) in (← readModuleDataParts parts).reverse do
      for c in d.constants do
        unless seen.contains c.name do
          seen := seen.insert c.name; ours := ours.insert c.name; all := all.push (m, c)
  let h ← IO.FS.Handle.mk args[1]! .write
  for (m, c) in all do
    h.putStrLn ("\t".intercalate (m :: toString c.name :: ((used c).toList.filter (ours.contains ·)).map toString))
'''
NAME = re.compile(r"[^\W\d][\w'!?₀-₉]*(?:\.[^\W\d][\w'!?₀-₉]*)*")
OUTSIDE = re.compile(r"""'"'|"(?:\\.|[^"\\])*"|--[^\n]*|/-""")
INSIDE = re.compile(r"/-|-/")
MODIFIER = {"private", "protected", "noncomputable", "partial", "scoped", "local", "public", "unsafe", "meta"}
SYNTAX = {"macro", "syntax", "elab", "notation", "infix", "infixl", "infixr", "macro_rules", "elab_rules", "simproc"}
# A constant the compiler or `simp` made for a declaration of another file.
MADE = re.compile(r"\.(eq_\w+|match_\d\w*|splitter|_\w+|proof_\d+|injEq|sizeOf_spec|congr_\w+|induct\w*|fun_cases\w*|hcongr_\d+)(\.|$)")


def code(text):
    """The text with its comments blanked, every position kept."""
    out, depth, at = [], 0, 0
    while m := (INSIDE if depth else OUTSIDE).search(text, at):
        keep = not depth and m[0][:2] not in ("/-", "--")
        piece = text[at:m.start()]
        out.append(re.sub(r"[^\n]", " ", piece) if depth else piece)
        out.append(m[0] if keep else " " * len(m[0]))
        depth += {"/-": 1, "-/": -1}.get(m[0], 0)
        at = m.end()
    return "".join(out) + text[at:]


def public(name):
    return re.sub(r"^_private\..*?\.0\.", "", name)


def tree(module):
    return next((t for t in TREES if module == t or module.startswith(t + ".")), None)


def source(module):
    for base in ("experimental", "security", "verity"):
        if (p := REPO / base / (module.replace(".", "/") + ".lean")).exists():
            return p


def library(module):
    parts = module.split(".")
    return module if tree(module) in FLOCK else \
        parts[1] if parts[0] == "constructions" else "proofs." + (parts[2] if parts[2:] and parts[2] in PAIRS.values() else "")


class Unit:
    """A declaration written in a source file, with every constant it owns."""
    def __init__(self, module, name, start, end, text):
        self.module, self.name, self.start, self.end, self.members = module, public(name), start, end, [public(name)]
        words = re.sub(r"@\[[^\]]*\]", "", text).split()
        while words and words[0] in MODIFIER:
            words = words[1:]
        self.kind = words[0].split(":")[0] if words else "?"


def modules():
    """The built modules of the trees, and those that import one."""
    found = {}
    for p in subprocess.run(["find", REPO, "-path", PROOFS / ".lake/packages", "-prune", "-o", "-path", "*/build/lib/lean/*.ilean",
                             "-print"], capture_output=True, text=True).stdout.split():
        m = p.split("/build/lib/lean/")[1][:-6].replace("/", ".")
        if m not in found and source(m):
            found[m] = json.load(open(p)) | {"olean": p[:-5] + "olean"}
    for d in found.values():
        d["imports"] = {i[0] if isinstance(i, list) else i["module"] if isinstance(i, dict) else i for i in d["directImports"]}
    keep = {m for m in found if tree(m)}
    while more := {m for m in found if m not in keep and found[m]["imports"] & keep}:
        keep |= more
    return {m: found[m] for m in sorted(keep)}


class Graph:
    def __init__(self):
        self.built = modules()
        self.of, self.any, self.units, self.why = {}, {}, collections.defaultdict(list), collections.defaultdict(set)
        self.edges, self.short, self.texts = collections.defaultdict(set), collections.defaultdict(set), {}
        for m, d in self.built.items():
            self.declare(m, d)
        for units in self.units.values():
            for u in units:
                for n in u.members if tree(u.module) else ():
                    parts = n.split(".")
                    for i in range(len(parts)):
                        self.short[".".join(parts[i:])].add(u)
        self.constants()
        self.references()
        self.named()
        self.unbuilt()

    def declare(self, m, d):
        text = source(m).read_text()
        raw, clean = text.split("\n"), code(text).split("\n")
        self.texts[m] = raw, clean
        ranges = {n: tuple(r[:4]) for n, r in d["decls"].items()}
        # An .ilean lists a declaration only when something is referred to in it: take the rest from their positions.
        for key, v in d["references"].items():
            c = json.loads(key).get("c")
            if not c or not v["definition"] or c["n"] in ranges:
                continue
            line, col = v["definition"][:2]
            if any(r[:2] <= (line, col) <= r[2:] for r in ranges.values()):
                continue
            a = b = line
            while a and re.match(r"\s*@\[", raw[a - 1]):
                a -= 1
            if a and not clean[a - 1].strip() and raw[a - 1].rstrip().endswith("-/"):
                top = next(i for i in range(a - 1, -1, -1) if raw[i].lstrip().startswith("/-"))
                a = top if raw[top].lstrip().startswith("/--") else a
            while b + 1 < len(raw) and (not raw[b + 1].strip() or raw[b + 1][0] in " \t"):
                b += 1
            while not raw[b].strip():
                b -= 1
            ranges[c["n"]] = (a, 0, b, len(raw[b]))
        last = None
        for n, r in sorted(ranges.items(), key=lambda kv: (kv[1][:2], (-kv[1][2], -kv[1][3]))):
            if last and last.start <= r[:2] and r[2:] <= last.end:
                last.members.append(public(n))
            else:
                last = Unit(m, n, r[:2], r[2:], "\n".join(clean[r[0]:r[2] + 1]))
                self.units[m].append(last)
            self.of[m, public(n)] = last
            self.any.setdefault(public(n), last)

    def owner(self, name, module):
        n = public(name)
        while n:
            if u := self.of.get((module, n)):
                return u
            n = n.rpartition(".")[0]

    def anywhere(self, name):
        n = public(name)
        while n:
            if n in self.any:
                return self.any[n]
            n = n.rpartition(".")[0]

    def read(self, reader, unit, why):
        if unit is None or unit is reader or not tree(unit.module):
            return
        if reader and tree(reader.module):
            self.edges[reader].add(unit)
        else:
            self.why[unit].add(why)

    def constants(self):
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            (d / "Dump.lean").write_text(DUMP)
            (d / "files").write_text("".join(f"{m}\t{x['olean']}\n" for m, x in self.built.items()))
            subprocess.run(["lean", "--run", d / "Dump.lean", d / "files", d / "out"], cwd=PROOFS, check=True)
            rows = [line.split("\t") for line in (d / "out").read_text().split("\n") if line]
        home = {r[1]: r[0] for r in reversed(rows)}
        for m, n, *uses in rows:
            u = self.owner(n, m) or self.anywhere(n)
            if u is None and MADE.search(n) and "_aux_" not in n:
                continue
            for x in uses:
                self.read(u, self.owner(x, home[x]), "a constant of " + m)

    def references(self):
        for m, d in self.built.items():
            for key, v in d["references"].items():
                c = json.loads(key).get("c")
                t = c and self.owner(c["n"], c["m"])
                if not t or not tree(t.module):
                    continue
                for line, col, *_ in v["usages"]:
                    u = next((u for u in self.units[m] if u.start <= (line, col) <= u.end), None)
                    if u or not re.match(r"\s*(attribute|open|export)\b", self.texts[m][0][line]):
                        self.read(u, t, f"{m}:{line + 1}")

    def look(self, word, libraries):
        """What a name in an entry means: in each library, the outermost declaration it ends."""
        by = collections.defaultdict(list)
        for u in self.short.get(word, ()):
            if libraries is None or library(u.module) in libraries or "Flock" in libraries and tree(u.module) in FLOCK:
                by[library(u.module)].append(u)
        depth = lambda u: u.name.count(".")
        return [u for us in by.values() for u in us if depth(u) == min(map(depth, us))]

    def entry(self, text, libraries, where):
        for span in re.findall(r"`([^`]+)`", text):
            for w in NAME.findall(span):
                for u in self.look(w, libraries) if not w.endswith(".lean") else ():
                    self.why[u].add("named in " + where)

    def named(self):
        both = lambda k: {k, "Common", "proofs."} | ({"proofs." + PAIRS[k]} if PAIRS[k] else set()) | ({"Flock"} if k == "Spot" else set())
        back = {v: k for k, v in PAIRS.items() if v}
        for k, proofs in PAIRS.items():
            self.entry((HERE / f"{k}.lean").read_text(), both(k), f"{k}.lean")
            if proofs:
                self.entry((PROOFS / f"Constructions/{proofs}.lean").read_text(), both(k), f"Constructions/{proofs}.lean")
        for p in (HERE / "README.md", PROOFS / "Constructions.lean"):
            for line in p.read_text().split("\n"):
                row = re.match(r"\| `(\w+)(?:\.lean)?`", line)
                k = row and (row[1] if row[1] in PAIRS else back.get(row[1]))
                self.entry(line, both(k) if k else None, p.name)
        self.entry((HERE / "Flock.lean").read_text(), None, "Flock.lean")
        self.entry((PROOFS / "Constructions/Flock.lean").read_text(), None, "Constructions/Flock.lean")
        for m, units in self.units.items():
            _, clean = self.texts[m]
            for u in units if tree(m) else ():
                if re.fullmatch(r"constructions\.\w+\.Open", m):
                    self.why[u].add("an open item")
                if u.kind in SYNTAX or u.name.split(".")[-1] in ("main", "_example"):
                    self.why[u].add(u.kind)
                if u.kind == "instance":
                    self.why[u].add("an instance")
            # a macro's names are resolved only where it is used
            for i, line in enumerate(clean if tree(m) else ()):
                word = next((w for w in re.sub(r"@\[[^\]]*\]", "", line).split() if w not in MODIFIER), "")
                if line[:1].strip() and word in SYNTAX | {"run_cmd"}:
                    end = next((j for j in range(i + 1, len(clean)) if clean[j][:1].strip()), len(clean))
                    for w in NAME.findall("\n".join(clean[i:end])):
                        for u in self.short.get(w, ()):
                            if library(u.module) in (library(m), "Common"):
                                self.why[u].add(f"macro {m}:{i + 1}")

    def unbuilt(self):
        """A file no lake target has built, which a script may compile: its names, by their text."""
        texts, have = {}, {source(m) for m in self.built}
        for base in ("experimental", "security"):
            for p in (REPO / base).rglob("*.lean"):
                if ".lake" not in p.parts and p not in have:
                    texts[".".join(p.relative_to(REPO / base).with_suffix("").parts)] = p.read_text()
        imports = {m: set(re.findall(r"^(?:public )?import (?:all )?(\S+)", t, re.M)) for m, t in texts.items()}
        for m, d in self.built.items():
            imports[m] = d["imports"]
        for m in texts:
            sees, todo = set(), [m]
            while todo:
                new = imports.get(todo.pop(), set()) - sees
                sees |= new
                todo += new
            if any(map(tree, sees)):
                for w in set(NAME.findall(code(texts[m]))):
                    for u in self.short.get(w, ()):
                        if u.module in sees:
                            self.why[u].add("text of " + m)

    def reach(self, roots):
        seen, todo = set(roots), list(roots)
        while todo:
            new = self.edges[todo.pop()] - seen
            seen |= new
            todo += new
        return seen


def main():
    g = Graph()
    ours = [u for m, us in g.units.items() if tree(m) for u in us]
    alive = g.reach(g.why)
    named = g.reach([u for u, why in g.why.items() if why != {"an instance"}])
    dead = [u for u in ours if u not in alive and (not sys.argv[1:] or u.module.startswith(tuple(sys.argv[1:])))]
    for u in dead:
        print(f"{u.module}\t{u.start[0] + 1}-{u.end[0] + 1}\t{u.kind}\t{u.name}")
    for u in ours:
        if u in alive and u not in named and u.kind != "instance":
            print(f"read by an instance alone: {u.module}:{u.start[0] + 1} {u.name}", file=sys.stderr)
    print(f"{len(ours)} declarations, {len(g.why)} roots, {len(dead)} unread, "
          f"{sum(u.end[0] - u.start[0] + 1 for u in dead)} lines", file=sys.stderr)
    return bool(dead)


if __name__ == "__main__":
    sys.exit(main())
