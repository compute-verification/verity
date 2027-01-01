"""Mirror models on a GPU's kernels: serve each tiny on the CPU with the kernels of `gpu.py`, and run its program on bits.

Usage: on_gpu.py OUT.json [--run [--lean]] [ARCHITECTURE ...]. The models, their sizes and the result of each are `survey.py`'s.
vLLM computes each kernel with the library's reference, and the program holds the kernel's circuit. Each model's result names
the calls that no kernel rule covers, which keep the arithmetic of `fixed_order.py`. With `--run`, a model that has all its
kernels is compared with vLLM bit for bit: the hidden state and scores of each token's pass, then the tokens of the whole
serving program. With `--lean`, Lean runs the last prompt token's program too.
"""
import functools, json, os, pathlib, resource, subprocess, sys
os.environ.setdefault("SURVEY_DTYPE", "bfloat16")
ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "library/circuits")]
sys.path.append(str(ROOT / "tests/integrations/program"))
sys.setrecursionlimit(100_000)
import survey
import numpy as np
import case
from verity_vllm.mirror import from_torch, gpu

# The kernels' tiles need wider rows than the survey's: a head's width is a multiple of 16, and so is a product's depth.
WIDER = [k for k, v in survey.SMALL.items() if v in (8, 16) and isinstance(v, int) and not k.startswith(("max_", "original_", "mamba", "n_pos", "seq_"))
         and k not in ("sliding_window", "swa_v_head_dim")]
# What needs no kernel of its own: moves, whole numbers, and sums, products and comparisons of two numbers.
PLAIN = {"add.Tensor", "add.Scalar", "sub.Tensor", "mul.Tensor", "mul.Scalar", "neg.default", "to.dtype", "_to_copy.default", "eq.Scalar", "gt.Scalar",
         "ge.Scalar", "lt.Scalar", "logical_and.default", "maximum.default", "minimum.default", "circuit.default", "attention.default",
         "_assert_tensor_metadata.default", "full.default", "full_like.default", "empty.memory_format", "empty_permuted.default", "zeros.default",
         "ones.default", "scalar_tensor.default", "constant_pad_nd.default", "sym_size.int", "arange.start_step", "add"}


@functools.cache
def translated():
    return library.Library()


@functools.cache
def supply(name):
    """A kernel's circuit as a program on bits. Kernels share their parts."""
    return library.translate(gpu.bound(name)[0], translated())


def one_token(ours):
    """A token's pass and its scores, as a program on bits. Inputs and outputs are words: the weights, the cache, the token
    and its position, to the hidden state, the scores and the cache."""
    from verity_program.frontend import Array, array, gate, join, size, unpack
    parts = frontend.shape((ours.weights, ours.cache, 1, 1))

    def main(flat):
        w, cache, token, position = unpack(parts, flat.wires)
        x, cache = ours.forward(w, token, position, gate("add", position, gate("const", param=1)), cache)
        y = ours.scores(w, x)
        return Array(len(x) + len(y) + len(cache), 1, join([x.wires, y.wires, cache.wires]))
    numbers = frontend.build(from_torch.FAMILY, main, array(size(parts)))
    return lower.lower(from_torch.FAMILY, numbers, ((size(parts), 32),), supply)


def bits(words, widths):
    return [w >> j & 1 for w, n in zip(words, widths, strict=True) for j in range(n)]


def words(x, kinds):
    x, at, made = np.asarray(x, np.uint64), 0, []
    for n, w in kinds:
        made += (x[at:at + n * w].reshape(n, w) @ (np.uint64(1) << np.arange(w, dtype=np.uint64))).tolist()
        at += n * w
    return made


def in_lean(name, program, x, made):
    """Lean's result for the program is the same."""
    file = f"{case.OUT}/gpu-{name}"
    open(f"{file}.bin", "wb").write(program)
    json.dump([x], open(f"{file}.json", "w"))
    room = lambda: resource.setrlimit(resource.RLIMIT_AS, (11 << 30, 11 << 30))  # so that a big one fails alone
    p = subprocess.run(["bash", "-c", 'ulimit -s unlimited; exec "$0" "$@"', str(ROOT / "experimental/.lake/build/bin/program-values"), "values",
                        f"{file}.bin", f"{file}.json", str(len(made))], capture_output=True, text=True, preexec_fn=room)
    assert p.returncode == 0, p.stderr[-300:]
    return json.loads(p.stdout)["outputs"] == [int(b) for b in made]


def tokens_alone(arch, ours, passes, tokens):
    """Each token's pass: the hidden state and scores against vLLM's, the cache carried from one to the next."""
    family, defs, out = one_token(ours)
    data, run = frontend.write(family, defs), compiled.Compiled(defs)
    hidden, scores = ([x for p in passes for x in p[k]] for k in ("hidden", "scores"))
    cache, width, room, last = [0] * frontend.size(ours.cache), len(hidden[0]), len(scores[0]), len(survey.PROMPT) - 1
    found = {"token's bytes": len(data), "token's gates": [], "wrong by token": []}
    for n, token in enumerate(survey.PROMPT + tokens[:-1]):
        x = [int(b) for b in ours.numbers] + cache + [token, n]
        x = bits(x, [32] * len(x))
        made, gates = run(x)
        got = words(made, out)
        if LEAN and n == last:
            found["Lean agrees"] = in_lean(arch, data, x, made)
        want = hidden[n] + (scores[n - last] if n >= last else [])
        found["token's gates"].append(gates)
        found["wrong by token"].append(sum(a != b for a, b in zip(got, want)))
        cache = got[width + room:]
    return found


def whole(run, ours):
    """The serving program: the scheduler, the cache, the model and the choice of each token. Its outputs are the tokens."""
    c = case.with_model(run, ours.numbers.tolist())
    family, defs = from_torch.FAMILY, from_torch.serving_program(case.config(run), ours)
    flags = case.room(run) * run["requests"]
    kinds = (len(c["inputs"]) - flags, 32), (flags, 1)
    low, made, out = lower.lower(family, defs, kinds, supply)
    got, gates = compiled.Compiled(made)(bits([int(x) for x in c["inputs"]], [32] * kinds[0][0] + [1] * flags), 1 << 30)
    wrong = sum(a != int(b) for a, b in zip(words(got, out), c["outputs"], strict=True))
    return {"bytes": len(frontend.write(low, made)), "gates": gates, "wrong outputs": wrong}


def lacking(ours):
    """The calls no kernel rule covers: those `gpu.py` passed on, and PyTorch's own operations other than the plain ones."""
    names = set()
    for n in (n for t in (ours.body, ours.head) for n in t.given[0].graph.nodes if n.op == "call_function"):
        name = getattr(n.target, "__name__", str(n.target))
        if name not in from_torch.MOVES | PLAIN:
            given = {str(v.dtype)[6:] for a in n.all_input_nodes if hasattr(v := a.meta["val"], "dtype")}
            names.add(f"{name.removesuffix('.default')} of {' and '.join(sorted(given))}")
    return {**gpu.MISSING, "PyTorch's own": sorted(names)}


def compute(arch, run, ours):
    found = {"missing": {k: v for k, v in lacking(ours).items() if v}}
    if RUN and not found["missing"]:
        found |= tokens_alone(arch, ours, run["made"], run["outputs"][0]) | whole(run, ours)
        good = not any(found["wrong by token"]) and not found["wrong outputs"] and found.get("Lean agrees", True)
        found |= {"level": "exact"} if good else {"why": "the program differs from what vLLM served"}
    return found


if __name__ == "__main__":
    import compiled
    from verity_program import frontend, library, lower
    out, *rest = sys.argv[1:]
    RUN, LEAN = "--run" in rest, "--lean" in rest
    survey.CARD, survey.compute = "sm_120a", compute
    import vllm, transformers  # noqa: F401 - once, before the forks
    from vllm import LLMEngine  # noqa: F401
    from vllm.model_executor.models import registry
    archs = [a for a in rest if not a.startswith("--")] or list(registry._TEXT_GENERATION_MODELS)
    sizes, found = dict(survey.SMALL), {}
    for wider in (True, False):  # some models take only the survey's own sizes
        survey.SMALL = sizes | ({k: 2 * sizes[k] for k in WIDER} | {"vocab_size": 32, "padded_vocab_size": 32} if wider else {})
        for arch, r in survey.survey(archs, int(os.environ.get("SURVEY_AT_ONCE", 3)), int(os.environ.get("SURVEY_SECONDS", 300))):
            if wider or r["level"] not in ("not running", "served"):
                found[arch] = r if wider else r | {"sizes": "the survey's"}
            print(arch, r["seconds"], r["level"], r.get("why", ""), "; ".join(r.get("missing", ())), flush=True)
        archs = [a for a in archs if found[a]["level"] in ("not running", "served")]
    survey.write(found, out)
