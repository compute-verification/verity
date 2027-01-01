"""Check every recorded run, then check that wrong inputs fail. Usage, from `experimental/`: python3 evidence/serving/check.py

Build first with `lake build serving`. `recorded/` holds what vLLM did, which is not regenerated here.
"""
import array, copy, dataclasses, json, os, resource, subprocess, sys
import numpy as np
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(__file__))
import case
from verity_vllm.mirror import scheduler
from verity_program import constructions, frontend, lean
from verity_program.gates import scalars
from case import BIN, HERE, OUT, recorded

RUNS = ["batching", "stops", "chunked", "capped", "preempt"]
soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
resource.setrlimit(resource.RLIMIT_STACK, (hard, hard))


def serving(name, c, program):
    """Run the program file on a case. None when Core refuses the advice."""
    source, file, target = (f"{OUT}/{name}.{end}" for end in ("case.json", "bin", "out.json"))
    if os.path.exists(target):
        os.remove(target)  # never read an earlier result
    json.dump(c, open(source, "w"))
    open(file, "wb").write(program)
    p = subprocess.run([BIN, file, source, target], capture_output=True, text=True)
    if "the advice was refused" in p.stderr:
        return None
    assert os.path.exists(target), p.stderr
    return {**json.load(open(target)), "line": p.stdout.strip()}


def positive(name):
    run = recorded(name)
    out = serving(name, case.prepare(run), case.program(run))
    if out is None:
        return False, f"{name}: the advice was refused"
    same, counts = case.compare(run, out)
    found = {"Core's unrolling is the recorded rows, in vLLM's order": same["gates"],
             "its named calls are the recorded steps, rows, tokens and layers": same["calls"],
             "one layer of one step is found by name": same["found"],
             "Core's execution is the same circuit": out["execution_equals_unrolling"],
             "the decisions agree": out["decisions_agree"], "stop positions recover the advice": out["stops_recover_the_advice"],
             "every changed stop position is caught": out["changed_stops_accepted"] == 0}
    return all(found.values()), f"{name}: " + "; ".join(k if v else "NOT " + k for k, v in found.items()) + f" {counts} {out['line']}"


def reject(name, settings=None, advice=None):
    """The recorded run against another registered program, or with other advice."""
    run = recorded("chunked")
    c = case.prepare(run)
    out = serving("negative-" + name.replace(" ", "-"), {**c, "advice": advice or c["advice"]},
                  case.program({**run, **(settings or {})}))
    return out is None or not all(case.compare(run, out)[0].values()), f"{name} is rejected"


def tampered():
    """Traces that did not happen. Each is compared with the circuit already unrolled for the real one."""
    run = recorded("chunked")
    out = json.load(open(f"{OUT}/chunked.out.json"))
    moved = copy.deepcopy(run)
    steps = [r for r in moved["trace"] if r["kind"] == "step"]
    x = steps[0]["rows"][0]
    y = next(r for r in steps[1]["rows"] if r[0] == x[0])
    x[2] -= 1; y[1] -= 1; y[2] += 1
    same = case.compare(moved, out)[0]
    yield same["gates"] and not same["calls"], "one token moved to the next step has the same gates and is rejected by the calls"
    swapped = copy.deepcopy(run)
    rows = next(r["rows"] for r in swapped["trace"] if r["kind"] == "step" and len(r["rows"]) > 1)
    rows[0], rows[1] = rows[1], rows[0]
    yield not case.compare(swapped, out)[0]["gates"], "two rows swapped is rejected"


def files():
    """The registered file, without running it."""
    a, b = recorded("batching"), recorded("stops")
    lengths = [len(case.load(r)[1]) for r in (a, b)]
    yield case.program(a) == case.program(b) and lengths[0] != lengths[1], (
        f"one registered file serves a run of {lengths[0]} steps and a run of {lengths[1]}")

    def load(name, data, c):
        open(f"{OUT}/{name}.bin", "wb").write(data)
        p = subprocess.run([BIN, "load", f"{OUT}/{name}.bin", *map(str, (c.requests, c.positions, c.steps))],
                           capture_output=True, text=True, timeout=60)
        return p.returncode, p.stdout.strip()
    c, data = case.config(a), case.program(a)
    yield load("tiny", data, c)[0] == 0, f"Core reads the tiny file and writes back the same bytes: {load('tiny', data, c)[1]}"
    yield load("cut", data[:-1], c)[0] == 2, "a file cut short is refused"
    yield load("shape", data, dataclasses.replace(c, positions=2 * c.positions))[0] == 2, "a file for another interface is refused"
    big = scheduler.Config(256, 131072, 80, 10 ** 6, 8192, 256, 10 ** 6, 16, 0)
    code, said = load("large", frontend.write(scheduler.FAMILY, scheduler.registered(big)), big)
    yield code == 0, f"Core reads 256 requests, 131072 positions, 80 layers and a million steps: {said}"


def compute(program, cases):
    """Run a recorded program that holds the model's arithmetic. One result for each case."""
    out = lean.check(file(program), cases)
    return [r["wrong"] == 0 and r["calls agree"] and r["unrolls to the same circuit"] for r in out], out


def file(program):
    return open(f"{HERE}/recorded/{program}.bin", "rb").read()


def weights(name):
    return array.array("I", open(f"{HERE}/recorded/{name}.weights", "rb").read()).tolist()


def token():
    """One token through vLLM's traced model against the same kernels run in Python, bit for bit, up to a full cache."""
    cases = [{**c, "inputs": [*weights("tiny"), *c["inputs"]], "unknown": len(weights("tiny")) + len(c["inputs"]) - 2, "advice": "", "made": []}
             for c in recorded("tiny-token")]
    good, out = compute("tiny-token", cases)
    yield all(good), f"one token gives the recorded bits at three cache lengths, in {[r['gates'] for r in out]} gates"
    # The inputs end with 16 cached values of width 8, newest first, then the token and its position. The last case uses 15.
    for name, at in (("weight", 5 * 16), ("cached value", -2 - 8 - 3)):
        changed = copy.deepcopy(cases[2:])
        changed[0]["inputs"][at] ^= 1 << 22
        yield not compute("tiny-token", changed)[0][0], f"a changed {name} changes the token's result"


def tiny(kind):
    """The scheduler and the model as one program, against the numbers and tokens vLLM had."""
    run = recorded("tiny")
    c = case.with_model(run, weights("tiny"))
    if kind == "output":
        c["outputs"][0] ^= 1
    elif kind == "advice":
        c["advice"] = str(1 - int(c["advice"][0])) + c["advice"][1:]
    elif kind == "weight":
        c["inputs"][run["outputs"][0][0] * 16 + 5] ^= 1 << 30  # in the embedding of a token that is sampled and then read
    elif kind == "hidden number":
        c["made"][0][1][7][3] ^= 1  # the last bit of one number
    elif kind == "score":
        c["made"][1][1][2][40] ^= 1
    (good,), (r,) = compute("tiny", [c])
    if kind != "real":
        return not good, f"a changed {kind} is caught"
    steps = [[n for _, _, n in s["rows"]] for s in case.load(run)[1]]
    spans = case.rows(r["calls"]) == (steps + [[]] * (case.room(run) - len(steps)), {run["layers"]})
    hidden, scores = (sum(map(len, each)) for _, each in c["made"])
    return good and spans, (f"computing vLLM's Llama gives its {hidden} hidden numbers and {scores} scores bit for bit, "
                            f"its {len(c['advice']) // 6} tokens and its rows: {r['gates']} gates, {r['tests']} tests, {r['advice']} bits of advice")


def sampled(kind):
    """Random sampling: vLLM's noise is an input, and the program computes each token from it."""
    run = recorded("sampled")
    c, w = case.with_model(run, weights("sampled")), len(weights("sampled"))
    each = run["positions"] + 4 + run["positions"] * run["vocab"]  # a request's inputs: prompt, lengths, stop, temperature, noise
    if kind == "temperature":
        c["inputs"][w + run["positions"] + 3] = 0  # the first request's, which draws from vLLM's generator: now greedy
    elif kind == "noise":
        # The seeded request's first noise row, at the token it drew: large enough that it can no longer win.
        c["inputs"][w + each + run["positions"] + 4 + run["outputs"][1][0]] = int(np.array(1e30, np.float32).view(np.uint32))
    (good,), (r,) = compute("sampled", [c])
    if kind != "real":
        return not good, f"a changed {kind} is caught"
    random = sum(t > 0 for t, o in zip(run["temperatures"], run["outputs"]) for _ in o)
    return good, (f"random sampling: {random} tokens drawn at temperatures {sorted(set(run['temperatures']) - {0.0})}, one request with "
                  f"its own seed, and {len(c['advice']) // 6 - random} greedy, bit for bit: {r['gates']} gates, {r['advice']} bits of advice")


def cut(kind):
    """Top-k and top-p: each random sample keeps the scores vLLM's rule keeps, after sorting the row and summing it in order."""
    run = recorded("cut")
    c, w = case.with_model(run, weights("cut")), len(weights("cut"))
    each = run["positions"] + 4 + run["positions"] * run["vocab"] + 2  # prompt, lengths, stop, temperature, noise, top-k, top-p
    if kind == "top-k":
        c["inputs"][w + each - 2] = run["vocab"]  # the first request's top-k of 5: now none
    elif kind == "top-p":
        c["inputs"][w + 3 * each - 1] = int(np.array(1.0, np.float32).view(np.uint32))  # the third request's top-p of 0.35: now none
    (good,), (r,) = compute("cut", [c])
    if kind != "real":
        return not good, f"a changed {kind} is caught"
    drawn = sum(len(o) for o, (k, p) in zip(run["outputs"], run["cut"]) if k < run["vocab"] or p < 1)
    return good, (f"top-k and top-p: {drawn} tokens drawn with top-k {[k for k, _ in run['cut']]} and top-p "
                  f"{[p for _, p in run['cut']]} of a vocabulary of {run['vocab']}, bit for bit: {r['gates']} gates")


def penalized(kind):
    """Penalties: each request's scores change with the tokens of its prompt and the ones it has made, before it samples."""
    run = recorded("penalized")
    c, w = case.with_model(run, weights("penalized")), len(weights("penalized"))
    each = run["positions"] + 4 + run["positions"] * run["vocab"] + 3  # prompt, lengths, stop, temperature, noise, penalties
    f32 = lambda x: int(np.array(x, np.float32).view(np.uint32))
    # The third request, which has none and repeats itself: now with one of each.
    if kind == "repetition":
        c["inputs"][w + 3 * each - 3] = f32(2.0)
    elif kind == "presence":
        c["inputs"][w + 3 * each - 1] = f32(5.0)
    (good,), (r,) = compute("penalized", [c])
    if kind != "real":
        return not good, f"a changed {kind} penalty is caught"
    return good, (f"penalties: {sum(map(len, run['outputs']))} tokens of requests with (repetition, frequency, presence) "
                  f"{[tuple(p) for p in run['penalties']]}, greedy and drawn, bit for bit: {r['gates']} gates")


def logprobs(kind):
    """Log probabilities: each sample gives its token's, its rank and the three likeliest tokens with theirs."""
    run = recorded("logprobs")
    c = case.with_model(run, weights("logprobs"))
    rings = run["positions"] * run["requests"]
    if kind == "value":
        c["outputs"][rings + (-len(run["outputs"][0])) % run["positions"] * 8] ^= 1  # the first token's, by its last bit
    (good,), (r,) = compute("logprobs", [c])
    if kind != "real":
        return not good, "a changed log probability is caught"
    return good, (f"log probabilities: {sum(map(len, run['outputs']))} tokens, greedy and drawn, each with its own, its rank and "
                  f"the {run['top']} likeliest, bit for bit: {r['gates']} gates")


def min_p(kind):
    """Min-p: each random sample drops the tokens whose softmax is less than the largest times the request's min-p."""
    run = recorded("min_p")
    c, w = case.with_model(run, weights("min_p")), len(weights("min_p"))
    each = run["positions"] + 4 + run["positions"] * run["vocab"] + 3  # prompt, lengths, stop, temperature, noise, top-k, top-p, min-p
    if kind == "min-p":
        c["inputs"][w + each - 1] = 0  # the first request's min-p of 0.3: now none
    (good,), (r,) = compute("min_p", [c])
    if kind != "real":
        return not good, "a changed min-p is caught"
    return good, (f"min-p: {sum(map(len, run['outputs']))} tokens with min-p {run['min_p']}, two with top-k or top-p too, "
                  f"bit for bit: {r['gates']} gates")


def parallel(kind):
    """Parallel sampling: vLLM makes a request with n samples into n children, which here are n requests."""
    run = recorded("parallel")
    c, w = case.with_model(run, weights("parallel")), len(weights("parallel"))
    each = run["positions"] + 4 + run["positions"] * run["vocab"]
    if kind == "noise":  # the second child's noise is the first child's, so it would draw the first child's tokens
        a, b = w + each + run["positions"] + 4, w + 2 * each + run["positions"] + 4
        c["inputs"][b:b + run["positions"] * run["vocab"]] = c["inputs"][a:a + run["positions"] * run["vocab"]]
    (good,), (r,) = compute("parallel", [c])
    if kind != "real":
        return not good, "a child given another child's noise is caught"
    (first, n), = run["parallel"].items()
    children = run["outputs"][int(first):int(first) + n]
    return good, (f"parallel sampling: one request with n = {n}, whose children share a prompt and draw {children}, beside two "
                  f"others, bit for bit: {r['gates']} gates")


def bf16(kind):
    """bfloat16: the weights are bfloat16, and each operation that makes one rounds to it, as PyTorch does."""
    run = recorded("bf16")
    c = case.with_model(run, weights("bf16"))
    (good,), (r,) = compute("bf16" if kind == "real" else "sampled", [c])
    if kind != "real":
        return not good, "the same run, with the program that does not round to bfloat16, is caught"
    return good, (f"bfloat16: {sum(map(len, run['outputs']))} tokens, greedy and drawn, served in bfloat16, and every layer's "
                  f"numbers, bit for bit: {r['gates']} gates")


def processed(kind):
    """vLLM's least number of tokens and logit bias: the first request's stop token is kept out until it has made six,
    and the second has two tokens biased."""
    run = recorded("processed")
    c, w = case.with_model(run, weights("processed")), len(weights("processed"))
    each = run["positions"] + 4 + run["vocab"]  # prompt, lengths, stop, least, biases
    if kind == "least":
        c["inputs"][w + run["positions"] + 3] = 0
    elif kind == "bias":
        c["inputs"][w + each + run["positions"] + 4 + 63] = 0  # its bias of -5, which keeps that token out
    (good,), (r,) = compute("processed", [c])
    if kind != "real":
        return not good, f"a changed {'least number of tokens' if kind == 'least' else 'logit bias'} is caught"
    return good, (f"least number of tokens and logit bias: {sum(map(len, run['outputs']))} tokens, greedy, bit for bit: "
                  f"{r['gates']} gates")


def ends(kind):
    """Several stop tokens for a request: the first stops on its third, and the second is kept from two of its own until it
    has made five."""
    run = recorded("ends")
    c, w = case.with_model(run, weights("ends")), len(weights("ends"))
    each = run["positions"] + 2 + run["ends"] + 1 + run["vocab"]  # prompt, lengths, stops, least, biases
    if kind != "real":
        q, token = (0, 24) if kind == "stop" else (1, 34)
        at = c["inputs"].index(token, w + q * each + run["positions"] + 2)
        assert at < w + q * each + run["positions"] + 2 + run["ends"]
        c["inputs"][at] = run["vocab"]
    (good,), (r,) = compute("ends", [c])
    if kind != "real":
        return not good, f"a stop token taken away {'is caught' if kind == 'stop' else 'while the request was kept from it is caught'}"
    return good, f"several stop tokens: {sum(map(len, run['outputs']))} tokens, greedy, bit for bit: {r['gates']} gates"


def leaves(kind):
    """Requests that leave while running, part way through a prompt, while waiting and on arrival."""
    run = recorded("leaves")
    c, w = case.with_model(run, weights("leaves")), len(weights("leaves"))
    if kind != "real":  # the first request stays
        q, (t, _) = run["requests"], [(r["before_step"], r) for r in run["trace"] if r["kind"] == "leave" and r["request"] == "r0"][0]
        at = len(c["inputs"]) - 2 * q * (run["steps"] - t) + q
        assert c["inputs"][at] is True
        c["inputs"][at] = False
    (good,), (r,) = compute("leaves", [c])
    if kind != "real":
        return not good, "a request kept after it left is caught"
    left = sum(r["kind"] == "leave" for r in run["trace"])
    return good, f"requests that leave: {left} of {len(run['outputs'])}, {sum(map(len, run['outputs']))} tokens, bit for bit: {r['gates']} gates"


def state(kind):
    """A Mamba layer and one that attends. Rows of generated tokens go before those of prompts."""
    run = recorded("state")
    c = case.with_model(run, weights("state"))
    if kind != "real":
        c["made"][0][1][9][3] ^= 1
    (good,), (r,) = compute("state", [c])
    if kind != "real":
        return not good, "a changed number of a model with a state is caught"
    return good, f"a model with a state: {sum(map(len, run['outputs']))} tokens and every number, bit for bit: {r['gates']} gates"


def live(k):
    """A run of the live server's, on the program made before it listened. The second starts with nothing cached."""
    run = recorded("live")["runs"][k]
    (good,), (r,) = compute("live", [case.with_model(run, weights("live"))])
    return good, (f"live server, run {k + 1}: {len(run['outputs'])} requests over HTTP, {sum(map(len, run['outputs']))} tokens, bit for bit: "
                  f"{r['gates']} gates")


def spec(kind):
    """N-gram speculative decoding: drafts from the tokens so far, checked by sampling after each, and forgotten when
    rejected."""
    run = recorded("spec")
    c = case.with_model(run, weights("spec"))
    if kind == "draft":
        # The advice for the first draft vLLM accepted, now another token: the next sample no longer matches it.
        steps, at = case.load(run)[1], 0
        for s in steps:
            for r, _, _ in s["rows"]:
                if s["emitted"].get(r, 0) > 1:
                    break
                at += s["emitted"].get(r, 0)
            else:
                continue
            break
        width = (run["vocab"] - 1).bit_length()
        k = (at + 1) * width - 1
        c["advice"] = c["advice"][:k] + "10"[int(c["advice"][k])] + c["advice"][k + 1:]
    elif kind == "prompt":
        # The second request's prompt, which repeats one token, now with one other: vLLM's drafts for it change.
        c["inputs"][len(weights("spec")) + run["positions"] + 3 + 2] = 11
    (good,), (r,) = compute("spec", [c])
    if kind != "real":
        return not good, f"speculative decoding: a changed {'accepted draft' if kind == 'draft' else 'prompt'} is caught"
    drafted = sum(n for d in run["drafted"] for n in d.values())
    extra = sum(n - 1 for s in case.load(run)[1] for n in s["emitted"].values())
    return good, (f"speculative decoding: {sum(map(len, run['outputs']))} tokens, {drafted} drafts of which {extra} accepted, "
                  f"bit for bit: {r['gates']} gates")


def prefix(kind):
    """Prefix caching: requests that find their first block already computed start after it, and read its entries."""
    run = recorded("prefix")
    c, w = case.with_model(run, weights("prefix")), len(weights("prefix"))
    if kind == "prompt":
        c["inputs"][w + run["positions"] + 3 + 5] ^= 1  # the second request's sixth token: its first block is no longer shared
    elif kind == "coverage":
        c["outputs"][-1] = 0
    (good,), (r,) = compute("prefix", [c])
    if kind != "real":
        return not good, f"a changed {kind} is caught"
    steps = case.load(run)[1]
    return good, (f"prefix caching: two requests find a block of {run['block_size']} computed, one while its first holder runs and one "
                  f"after it has finished, and vLLM's {sum(s['T'] for s in steps)} computed tokens, numbers and tokens match: "
                  f"{r['gates']} gates, {r['advice']} bits of advice")


def accounted(name, kind):
    """The examples (`example.py`): accounting composed with vLLM's layers, or in front of its scheduler. The run's values at the
    edges of some kernel calls have to be Lean's too."""
    run, stored = recorded(f"accounted-{name}"), weights(f"accounted-{name}")
    c = {**case.with_model(run, stored), "ports": run["ports"]}
    if kind == "kernel":  # a wrong value, of one bit
        c["ports"][len(c["ports"]) // 2][1][1][0] ^= 1
    elif kind == "release":  # the second request's, one bucket later
        c["inputs"][1 - run["requests"]] += 100_000
    if kind in ("real", "kernel", "release"):
        (good,), (r,) = compute(f"accounted-{name}", [c])
        differ = len(r["kernels that differ"])
        if kind == "kernel":
            return good and differ == 1, f"{name}: a changed bit of a kernel call's values is caught"
        if kind == "release":
            return not good, "network: a request released later than it was is caught"
        what = {"plain": "vLLM's own linear layers", "reads": "weights by forced reads", "multiplies": "forced multiplies",
                "both": "forced reads and multiplies, composed", "network": "starts set by certified releases"}[name]
        told = "answers" in run.get("accounting", {}) and sum(len(s["answers"] + s["said"]) for s in run["accounting"]["steps"])
        return good and not differ and r["kernels"] == len(run["ports"]), (
            f"{what}: vLLM's tokens and numbers{f', its {told} answers' if told else ''} and the values of {r['kernels']} kernel calls, "
            f"bit for bit: {r['gates']} gates, {r['advice']} bits of advice")
    (each, last), rings = run["accounting"]["blank"], run["requests"] * run["positions"]
    size, changed = run["accounting"]["answers"] + last, list(c["inputs"])
    step = lambda out, t: out[rings + t * size:rings + (t + 1) * size]
    if kind == "challenge":
        changed[len(stored) + 3 * each] ^= 1  # a word of step 3's challenge for the reads
        changed[len(stored) + 4 * each - 1] ^= 1  # and the one for its multiplies
    else:
        changed[next(i for i, v in enumerate(stored) if v >> 16) - 300] ^= 1  # the keys and encodings come before the other weights
    out = lean.execute(file(f"accounted-{name}"), [changed], len(c["outputs"]))[0]["outputs"]
    same = [step(out, t) == step(c["outputs"], t) for t in range(len(run["accounting"]["steps"]))]
    if kind == "challenge":
        read = run["accounting"]["answers"]
        both = all(step(out, 3)[a:b] != step(c["outputs"], 3)[a:b] for a, b in ((0, read), (read, size)))
        return same[:3] == [True] * 3 and both, "another challenge at one step changes both answers there, and none before it"
    return not any(same), "a changed word of what the reads store changes the answers of every step"


def supplied():
    """The accounted kernels in that program are the constructions' programs, as Lean saves them now."""
    program = file("accounted-both")
    family, defs = scalars(recorded("accounted-both")["tags"]), frontend.read(program)[1]
    for name, call in (("forced read", constructions.read), ("forced matmul", constructions.multiply)):
        found = {case.interfaces(defs, i) for i, d in enumerate(defs) if d[0] == "annotate" and family.tags[d[1]] == name}
        good, sizes = bool(found), []
        for reads, gives in sorted(found):
            n = 16 if name == "forced read" else gives // 2
            k = 16 if name == "forced read" else reads // (2 + 2 * n)
            ours = frontend.build(family, lambda *x: call(*x), *map(frontend.array, (k * n, k * n, k) if name == "forced read" else (k, k * n) * 2))
            good &= same(*(case.part(family, p, name, reads, gives) for p in (program, frontend.write(family, ours))))
            sizes.append(f"{k} by {n}")
        yield good, f"every {name} in it is the constructions' own program: {', '.join(sizes)}"


def same(*programs):
    """The same program, however its definitions are ordered."""
    known, ends = {}, set()
    for p in programs:
        at = []
        for d in frontend.read(p)[1]:
            at.append(known.setdefault(repr([at[x] if j in frontend.inside(d) else x for j, x in enumerate(d)]), len(known)))
        ends.add(at[-1])
    return len(ends) == 1


if __name__ == "__main__":
    a = case.prepare(recorded("chunked"))["advice"]
    k = a.rfind("0", 0, len(a) // 2)
    jobs = [(live, 0), (live, 1), (leaves, "real"), (leaves, "stay"), (state, "real"), (state, "changed")] + [(accounted, n, "real") for n in ("plain", "reads", "multiplies", "both", "network")] + [
        (accounted, "both", k) for k in ("challenge", "encoding", "kernel")] + [(accounted, "network", "release")] + [(tiny, k) for k in ("real", "output", "hidden number", "score", "advice", "weight")] + [
        (sampled, k) for k in ("real", "temperature", "noise")] + [(prefix, k) for k in ("real", "prompt", "coverage")] + [(cut, k) for k in ("real", "top-k", "top-p")] + [(penalized, k) for k in ("real", "repetition", "presence")] + [(spec, k) for k in ("real", "draft", "prompt")] + [(processed, k) for k in ("real", "least", "bias")] + [(ends, k) for k in ("real", "stop", "held")] + [(logprobs, k) for k in ("real", "value")] + [(min_p, k) for k in ("real", "min-p")] + [(parallel, k) for k in ("real", "noise")] + [(bf16, k) for k in ("real", "float32")] + [(positive, n) for n in reversed(RUNS)] + [
        (reject, "token budget 7", dict(budget=7)), (reject, "chunk limit 4", dict(threshold=4)),
        (reject, "advice cut", None, a[:-1]), (reject, "advice with one bit flipped", None, a[:k] + "1" + a[k+1:])]
    results = []

    def said(found):
        for ok, what in found:
            results.append(ok)
            print("ok  " if ok else "FAIL", what, flush=True)
    with ThreadPoolExecutor(4) as pool:
        said(f.result() for f in [pool.submit(*j) for j in jobs])
    for found in (tampered, files, token, supplied):
        said(found())
    sys.exit(not all(results))
