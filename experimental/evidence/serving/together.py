"""Serve overlapping requests of a surveyed model through `VerityVLLM`, and compare everything with Lean.

`survey.py` serves one request alone, which cannot show a step's rows in the wrong order or a state left by an earlier
request. Here three requests share two places: one's prompt is cut, and the last takes a finished one's place.

Usage: together.py OUT.json MODEL... with vLLM built for the CPU. Each model must be exact in recorded/models.json, which
says what its configuration starts from.
"""
import json, os, re, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
import survey, case, record


def one(arch, wanted):
    from vllm import SamplingParams
    from verity_vllm import integration
    from verity_vllm.mirror.serve import Request, Room
    engine = integration.engine

    def grown(arguments):
        """vLLM's random weights are under 0.001, which would hide a wrong layer."""
        llm = engine(arguments)
        llm.apply_model(lambda m: [p.data.mul_(300) for p in m.parameters() if p.is_floating_point()] and None)
        return llm
    integration.engine = grown
    ask = lambda prompt, n, step: Request(prompt, SamplingParams(temperature=0, max_tokens=n, detokenize=False, ignore_eos=True), step)
    with tempfile.TemporaryDirectory() as d:
        json.dump(survey.configuration(arch, wanted), open(f"{d}/config.json", "w"))
        model = integration.VerityVLLM(dict(
            model=d, skip_tokenizer_init=True, language_model_only=True, load_format="dummy", dtype=survey.DTYPE, max_model_len=survey.POSITIONS, block_size=record.BLOCK,
            max_num_batched_tokens=5, max_num_seqs=2, enable_prefix_caching=False, num_gpu_blocks_override=17, seed=0, disable_log_stats=True),
            Room(requests=3, steps=12))
        run = model.serve([ask([5, 6, 7, 8, 9, 3], 2, 0), ask([9, 4, 11], 3, 1), ask([12, 5], 2, 2)])
        open(f"{d}/program.bin", "wb").write(model.program)
        json.dump([run.case], open(f"{d}/case.json", "w"))
        p = subprocess.run([f"{case.BIN}-model", f"{d}/program.bin", f"{d}/case.json"], capture_output=True, text=True)
    r = json.loads(p.stdout)
    print("==" + json.dumps({"exact": p.returncode == 0, "gates": r["gates"], "wrong tokens": r["wrong"], "numbers agree": r["calls agree"]}), flush=True)
    os._exit(0)


def child(arch):
    """A process of its own: vLLM keeps one engine's state for a process."""
    known = json.load(open(f"{case.HERE}/recorded/models.json"))[arch]
    start, wanted = time.time(), [survey.DEFAULTS] if known.get("from") == "class defaults" else []
    while True:
        p = subprocess.run([sys.executable, "-B", __file__, "-", arch, *wanted], capture_output=True, text=True, timeout=1500)
        lacks = re.findall(r"^(?:\[rank0\]: )?AttributeError: '\w+' object has no attribute '(\w+)'", p.stderr, re.M)
        if not lacks or lacks[-1] in wanted:
            break
        wanted.append(lacks[-1])  # vLLM asked for a setting that the class lacks, as in the survey
    said = [json.loads(l[2:]) for l in p.stdout.splitlines() if l.startswith("==")]
    errors = re.findall(r"^(?:\[rank0\]: )?([\w.]*(?:Error|Refused).*)", p.stderr, re.M)
    r = (said[0] if said else {"exact": False, "why": errors[-1][:200] if errors else p.stderr[-200:]}) | {"seconds": round(time.time() - start, 1)}
    print(arch, json.dumps(r), flush=True)
    return arch, r


if __name__ == "__main__":
    out, *archs = sys.argv[1:]
    if out == "-":
        one(archs[0], tuple(archs[1:]))
    with ThreadPoolExecutor(int(os.environ.get("SURVEY_AT_ONCE", 3))) as pool:
        survey.write(dict(pool.map(child, archs)), out)
