"""From what vLLM did in a run: the program's inputs, its advice in the order the program asks for it, and what the program
must give. This never sees the program run."""
import dataclasses, itertools
import numpy as np
from verity_program import frontend
from . import scheduler

STEPS = 32  # what a program holds unless its settings say otherwise


def load(run):
    recs = run["trace"]
    arrive = [r for r in recs if r["kind"] == "arrive"]
    steps = sorted((r for r in recs if r["kind"] == "step"), key=lambda r: r["step"])
    assert [s["step"] for s in steps] == list(range(len(steps))) and len(steps) <= room(run)
    return arrive, steps


def room(run):
    """The steps its program holds, whatever the run needs."""
    return run.get("steps", STEPS)


def config(run):
    return scheduler.Config(steps=room(run), noise=run["vocab"] if run.get("random") else 0, prefix=run.get("prefix", False), cut="cut" in run, min_p="min_p" in run, penalties="penalties" in run, spec=tuple(run.get("spec", ())), processors=run["vocab"] if "processors" in run else 0,
                            logprobs=run.get("top", 0), stops=run.get("ends", 1), leave=run.get("leave", False), tick=tuple(run.get("tick", ())), split=run.get("split", 0), **{k: run[k] for k in (
        "requests", "positions", "layers", "budget", "max_running", "blocks", "block_size", "threshold")})


def drawn(run):
    """For each request, its temperature's bits and the noise rows of its samples in order, padded to the capacity.
    A step whose rows all sample greedily draws no noise."""
    arrive, steps = load(run)
    rows = {a["request"]: [] for a in arrive}
    for s, noise in zip(steps, run["noise"], strict=True):
        for at, (r, _, _) in enumerate(s["rows"]):
            if s["emitted"].get(r):
                rows[r].append(noise[at] if noise else [0] * run["vocab"])
    blank, f32 = [0] * run["vocab"], lambda x: int(np.array(x, np.float32).view(np.uint32))
    cut = [[k, f32(p)] for k, p in run["cut"]] if "cut" in run else [[]] * len(arrive)
    cut = [kp + [f32(m)] for kp, m in zip(cut, run["min_p"])] if "min_p" in run else cut
    out = [[f32(t), *[x for row in rows[a["request"]] + [blank] * (run["positions"] - len(rows[a["request"]])) for x in row], *kp]
           for a, t, kp in zip(arrive, run["temperatures"], cut)]
    return out + [[0] * (1 + run["positions"] * run["vocab"] + len(cut[0]))] * (run["requests"] - len(arrive))


def word(n, w):
    assert n < 2 ** w
    return format(n, f"0{w}b")


def lengths(arrive):
    return [a["prompt_len"] for a in arrive], [a["prompt_len"] + a["sampling"]["max_tokens"] for a in arrive]


def advice(run):
    """Arrivals by step, two lengths per request, and one stop bit per sample. Nothing else."""
    arrive, steps = load(run)
    w, index = config(run).width, {a["request"]: i for i, a in enumerate(arrive)}
    known, limit = lengths(arrive)
    finished = {index[r]: s["step"] for s in steps for r in s["finished"] if s["finished"][r]["reason"] == "stop"}
    out, seen = [], set()
    for t in range(room(run)):
        for i in range(run["requests"]):
            if i in seen:
                continue
            here = i < len(arrive) and arrive[i]["before_step"] <= t
            out.append("1" if here else "0")
            if here:
                seen.add(i)
                out += [word(known[i], w), word(limit[i], w)]
        for r, _, _ in steps[t]["rows"] if t < len(steps) else ():
            for k in range(steps[t]["emitted"].get(r, 0)):  # more than one with drafts accepted
                out.append("1" if finished.get(index[r]) == t and k == steps[t]["emitted"][r] - 1 else "0")
    return "".join(out)


def samples(run):
    """Each request's prefixes and the token vLLM sampled after each. Refuse two answers to one prefix."""
    table = {}
    for prompt, out in zip(run["prompts"], run["outputs"]):
        for t in range(len(out)):
            key = tuple(prompt + out[:t])
            assert table.setdefault(key, out[t]) == out[t], "one prefix sampled two tokens"
    return [[list(k), v] for k, v in table.items()]


def asked(run):
    """The program's inputs but for any weights, and how many of them are each request's own. Unused requests are empty and
    never arrive."""
    arrive, _ = load(run)
    known, limit = lengths(arrive)
    q, l = run["requests"], run["positions"]
    spare, stops = [0] * (q - len(arrive)), run["stops"]
    held = lambda stop: [*stop, *[run["vocab"]] * (run.get("ends", 1) - len(stop))]
    extra = drawn(run) if run.get("random") else [[]] * q
    if "penalties" in run:
        f32 = lambda x: int(np.array(x, np.float32).view(np.uint32))
        extra = [d + [f32(x) for x in p] for d, p in zip(extra, run["penalties"] + [(1.0, 0.0, 0.0)] * len(spare))]
    if "processors" in run:
        f32 = lambda x: int(np.array(x, np.float32).view(np.uint32))
        extra = [d + [least, *map(f32, bias)] for d, (least, bias) in zip(extra, run["processors"] + [(0, [0.0] * run["vocab"])] * len(spare))]
    inputs = [x for p, n, m, stop, d in zip(run["prompts"] + [[] for _ in spare], known + spare, limit + spare, stops + [[]] * len(spare), extra)
              for x in [*p, *[0] * (l - len(p)), n, m, *held(stop), *d]]
    gone = {(r["before_step"], r["request"]) for r in run["trace"] if r["kind"] == "leave"}
    if run.get("tick"):  # when each is released. A place not used is released after any step could end
        inputs += run["released"] + [2 ** 32 - 1] * len(spare)
    for t in range(room(run)) if not run.get("tick") else ():
        inputs += [i < len(arrive) and arrive[i]["before_step"] <= t for i in range(q)]
        if run.get("leave"):
            inputs += [i < len(arrive) and (t, arrive[i]["request"]) in gone for i in range(q)]
    return inputs, [l + 2 + run.get("ends", 1) + len(d) for d in extra]


def prepare(run):
    """The inputs and advice for a program whose kernels are single gates."""
    assert not run.get("leave"), "its advice does not cover requests that leave"
    (arrive, steps), (inputs, own) = load(run), asked(run)
    l, spare, stops = run["positions"], [0] * (run["requests"] - len(run["prompts"])), run["stops"]
    # Ask for the last layer of the last token of the last row of the last step.
    rows = steps[-1]["rows"]
    return {**dataclasses.asdict(config(run)), "inputs": inputs,
            "owners": [i if p < l else None for i, n in enumerate(own) for p in range(n)],
            # The most tokens each request can generate. A stop position is at most this.
            "limits": [a["sampling"]["max_tokens"] for a in arrive] + spare,
            # The first stop token among each request's outputs, counting from one. Zero is none.
            "stops": [next((n for n, t in enumerate(o, 1) if t in s), 0) for o, s in zip(run["outputs"], stops)] + spare,
            # A model that only looks up samples needs them. It cannot give one prompt two answers, as random sampling does.
            "samples": [] if "made" in run else samples(run), "advice": advice(run),
            "find": [["step", len(steps) - 1], ["row", len(rows) - 1], ["token", rows[-1][2] - 1], ["layer", run["layers"] - 1]]}


def with_model(run, weights):
    """The case for a program that holds the model too. Its advice is the tokens vLLM sampled and the experts its layers
    chose, and nothing else. They come in the order of the program's tests: row by row, token by token, layer by layer."""
    said, advice, scores, rings = {a["request"]: iter(o) for a, o in zip(load(run)[0], run["outputs"])}, [], [], []
    choice = lambda k, of: word(k, (of - 1).bit_length()) if of > 1 else ""
    for at, (s, made) in enumerate(zip(load(run)[1], run["made"], strict=True)):
        tokens, rows = iter(range(len(made["hidden"]))), iter(made["scores"])
        drafted = run["drafted"][at] if "drafted" in run else {}
        for r, _, n in s["rows"]:
            # Rows that sample nothing are scored too. A row with drafts is scored after each of them as well.
            scored = [next(rows) for _ in range(1 + drafted.get(r, 0))]
            for t in itertools.islice(tokens, n):
                advice += [choice(k, of) for of, chosen in made["experts"] for k in chosen[t]]
            for score in scored[:s["emitted"].get(r, 0)]:
                advice.append(choice(next(said[r]), run["vocab"]))
                scores.append(score)
        assert next(rows, None) is None
    computed = {}
    for s in load(run)[1]:
        computed |= dict.fromkeys(s["preempted"], 0) | {r: start + n for r, start, n in s["rows"]}
    for a, p, o in zip(load(run)[0], run["prompts"], run["outputs"]):
        # A ring ends turned to the first token not computed: the last, which was sampled, or an earlier one if the
        # request left. More are computed than kept when a draft is not accepted.
        ring, at = [*p, *o, *[0] * (run["positions"] - len(p) - len(o))], min(computed.get(a["request"], 0), len(p) + len(o) - 1)
        rings += ring[at:] + ring[:at]
    rings += [0] * run["positions"] * (run["requests"] - len(run["prompts"]))
    covered = [1] if run.get("prefix") else []  # the run is one the program covers
    if "logprobs" in run:  # each sample's record, in a ring turned to the next
        f32 = lambda x: int(np.array(x, np.float32).view(np.uint32))
        n, size = run["top"], 2 + 2 * run["top"]
        for o, each in zip(run["outputs"], run["logprobs"]):
            records = []
            for token, at in zip(o, each):
                mine, = [e for e in at if e[0] == token]
                records.append([f32(mine[1]), mine[2], *[x for t, v, k in sorted(at, key=lambda e: e[2])[:n] for x in (t, f32(v))]])
            records += [[0] * size] * (run["positions"] - len(records))
            covered += [x for r in records[len(o):] + records[:len(o)] for x in r]
        covered += [0] * size * run["positions"] * (run["requests"] - len(run["prompts"]))
    if "accounting" in run:  # each step's challenge comes after what is stored, and its answers after the rings
        (blank, last), told = run["accounting"]["blank"], run["accounting"]["steps"]
        weights = [*weights, *(x for s in told for x in s["challenge"]), *[0] * blank * (room(run) - len(told))]
        for s in told:
            covered += [*s["answers"], *[0] * (last - len(s["said"])), *s["said"]]
        covered += [0] * (run["accounting"]["answers"] + last) * (room(run) - len(told))
    return {"inputs": [*weights, *asked(run)[0]], "unknown": len(weights), "outputs": rings + covered,
            "advice": "".join(advice),
            # What vLLM's model made, in the order of the program's calls.
            "made": [["token", [x for p in run["made"] for x in p["hidden"]]], ["scores", scores]]}


def interfaces(defs, d):
    """How many wires a named call reads and gives. Each step of its body adds what it makes to what the rest can read."""
    d, steps = defs[d][2], 0
    while defs[d][0] == "let":
        d, steps = defs[d][3], steps + 1
    _, reads, gives, _ = defs[d]
    for _ in range(steps):
        reads = reads[1]
    return frontend.wires_of(reads), frontend.wires_of(gives)


def part(family, program, name, reads, gives):
    """The program's own definition of a named call, as a program by itself. Its size picks it out."""
    defs = frontend.read(program)[1]
    at, = [i for i, d in enumerate(defs) if d[0] == "annotate" and family.tags[d[1]] == name and interfaces(defs, i) == (reads, gives)]
    alone = frontend.reachable(defs, at)
    return frontend.write(family, frontend.build(family, lambda x: frontend.call(alone, (x,), frontend.array(gives), tags=family.tags),
                                                frontend.array(reads)))
