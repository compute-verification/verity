"""Write the files `check.py` needs for a recorded run, as `record.py` is run: model.py RECORDED DIR"""
import json, sys, tempfile
import record  # sets vLLM's environment
import torch
import case
from verity_vllm.mirror import fixed_order, from_torch
from verity_vllm.mirror.model import attentions, entry, export, kind, window


def main(recorded, folder):
    """The files `check.py` needs for a recorded run of a model: the program, its weights, and one token at several
    cache lengths."""
    run = json.load(open(recorded))
    c = case.config(run)

    def write_all(model):
        traces = export(model, c.positions)
        ours = from_torch.Model(c.positions, *traces)
        name = f"{folder}/{run['scenario']}"
        open(f"{name}.bin", "wb").write(from_torch.serving(c, ours))
        ours.numbers.astype("<u4").tofile(f"{name}.weights")
        if run["scenario"] != "tiny":  # the one whose tokens are also checked alone
            return
        open(f"{name}-token.bin", "wb").write(from_torch.one_token(ours))
        json.dump(list(token_cases(model, traces[0], ours)), open(f"{name}-token.json", "w"))
    sc = record.SCENARIOS[run["scenario"]]
    fixed_order.install()
    with tempfile.TemporaryDirectory() as d:
        record.engine(record.arguments(sc, d)).apply_model(write_all)


def token_cases(model, forward, ours):
    """One token after 2, 7 and as many cached entries as fit. The weights are left out."""
    torch.manual_seed(0)
    flat = lambda ts: [b for t in ts for b in from_torch.bits(t).tolist()]
    rooms = [ours.room(n) for n in ours.caches]
    for n in (2, 7, ours.capacity - 1):
        old = [[torch.randn(heads, min(n, window(m, ours.capacity) - 1), width, dtype=kind(model)) for heads, width in entry(m)]
               for m in attentions(model)]
        with fixed_order.InOrder(), torch.no_grad():
            hidden, new, _ = forward.module()(torch.tensor([5]), torch.tensor([n]), old)
        full = lambda pairs: flat(torch.cat([t[:, :room], torch.zeros(len(t), room - min(room, t.shape[1]), t.shape[2], dtype=t.dtype)], 1)
                                  for t, room in zip(ours.in_order([t for pair in pairs for t in pair]), rooms))
        yield {"inputs": [*full(old), 5, n], "outputs": [*flat([hidden]), *full(new)]}


if __name__ == "__main__":
    main(*sys.argv[1:])
