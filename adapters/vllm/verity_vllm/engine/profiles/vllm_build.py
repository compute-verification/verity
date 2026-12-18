"""The vLLM build this tree derives and serves on."""
from __future__ import annotations


#: The vLLM commit this tree derives and serves on: the running vLLM's version with its commit (`vllm_revision`) must
#: carry ``+g<VLLM>`` (``TargetProfile.vllm_revision``).
#: A move of it rewrites, in one change: the wheel URL, its sha256 and its readiness check in ``ops/pod_bootstrap.sh``; this name,
#: which every workload file's ``engine.vllm`` states; benchmarks' ``VLLM_PIN`` (``verity_bench.vllm.presets``) and each benchmark
#: spec's ``vllm_pin``; and PoUW's serving venv (``benchmarks/pouw/pearl_c_vllm/setup.sh``).  ``git grep`` of the old short sha
#: lists the rest.
VLLM = "d9105ea80"


def vllm_revision() -> str:
    """The installed vLLM's version with its commit in it, which a target's ``vllm_revision`` is held to: its ``__version__``
    where that carries ``+g<commit>`` (the pin's does), and at a tagged build, whose version names none, with
    ``+g<commit>`` after it.  It imports vLLM when called."""
    import vllm

    version = str(vllm.__version__)
    if "+g" in version:
        return version
    from vllm._version import __commit_id__

    return f"{version}+g{__commit_id__.removeprefix('g')}"
