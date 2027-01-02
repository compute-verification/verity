"""Write the program for a model at its real size, from its published configuration alone.

Usage: full.py CONFIG.json OUT.bin [POSITIONS], with vLLM built for the CPU. When OUT is a folder, the program goes into it
as a dataset entry (`verity_program.dataset`), named after the configuration. vLLM builds its own model class with tensors that have a
shape and no numbers, so this needs no weights and no GPU. The program is the scheduler and the model, as in `harness.py`.
"""
import json, sys, tempfile, time
from pathlib import Path
import record  # sets vLLM's environment
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from verity_vllm.mirror import fixed_order, from_torch, model, scheduler


def build(path, positions):
    """vLLM's model, without numbers."""
    from vllm import EngineArgs
    from vllm.config import set_current_vllm_config
    from vllm.distributed import parallel_state
    from vllm.model_executor.model_loader.utils import initialize_model, process_weights_after_loading
    from vllm.utils.torch_utils import set_default_torch_dtype
    fixed_order.install()
    with tempfile.TemporaryDirectory() as d:
        published = json.load(open(path))
        json.dump(published, open(f"{d}/config.json", "w"))
        config = EngineArgs(model=d, skip_tokenizer_init=True, load_format="dummy", dtype="float32", max_model_len=positions,
                            enforce_eager=True, enable_prefix_caching=False, async_scheduling=False).create_engine_config()
        parallel_state.init_distributed_environment(1, 0, f"file://{d}/meet", 0, "gloo")
        with set_current_vllm_config(config):
            parallel_state.ensure_model_parallel_initialized(1, 1)
        fake = FakeTensorMode(allow_non_fake_inputs=True)
        with set_default_torch_dtype(torch.float32), fake:
            m = initialize_model(config)
            process_weights_after_loading(m, config.model_config, torch.device("cpu"))
            return m.eval(), fake


def main(config, out, positions=None):
    clock, start = {}, time.time()

    def lap(name):
        nonlocal start
        clock[name], start = round(time.time() - start, 1), time.time()
    published = json.load(open(config))
    positions = int(positions or published["max_position_embeddings"])
    m, fake = build(config, positions)
    from vllm import ir
    lap("build")
    with fake:
        with ir.enable_torch_wrap(False):  # vLLM's norms as the operations they are made of
            traces = model.export(m, positions)
    lap("trace")
    ours = from_torch.Model(positions, *traces)
    c = scheduler.Config(steps=10 ** 6, requests=256, positions=positions, layers=len(model.attentions(m)), budget=8192,
                         max_running=256, blocks=32768, block_size=16, threshold=0)
    defs = from_torch.serving_program(c, ours)
    data = from_torch.write(from_torch.FAMILY, defs)
    lap("write")
    name = config.split("/")[-1].removesuffix(".config.json").removesuffix(".json")
    about = {"config": config.split("/")[-1], "architecture": published["architectures"][0], "positions": positions,
             "weights": sum(t.numel() for t in ours.tables), "bytes": len(data), "seconds": clock}
    if Path(out).is_dir():
        from verity_program import dataset
        dataset.save(out, f"inference/{name}", from_torch.FAMILY, defs, kind="inference", source="vLLM d9105ea on CPU, traced",
                     settings={"architecture": about["architecture"], "positions": positions, "requests": c.requests,
                               "budget": c.budget, "weights": about["weights"]},
                     check="written")
    else:
        open(out, "wb").write(data)
    print(json.dumps(about))


if __name__ == "__main__":
    main(*sys.argv[1:])
