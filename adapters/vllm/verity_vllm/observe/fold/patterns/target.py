"""The record target's facts the patterns pin against: its `TargetProfile`, read from the run header, the registered GEMM
specialization of that target, and how often the fold issues a weight-only Call (`WeightOnlyCalls`)."""

from __future__ import annotations

from verity.circuits.refs import runs

from verity_vllm.observe.fold.resolver import Shared, StepContext, spec_label
from verity_vllm.program.frontend.gemm_targets import try_gemm_target_for
from verity_vllm.program.frontend.rules.vocab import vocabulary_for
from verity_vllm.program.frontend.target_profile import DEFAULT_TARGET, TargetProfile

X01_SCRATCH_KEY = "x01_num_sms"


def _targets():
    from verity_vllm.program.frontend import targets as T
    return T


def target_of(ctx: StepContext) -> tuple[TargetProfile, bool]:
    """[X-01] The record's `TargetProfile` — the ONE SM-count fact both builder bets and this resolver pin against.  For a
    captured log it is the capture host's own device query, recorded by the GPU phase in the run header
    (`RunHeader.profile["gpu"]`: `verity_vllm.engine.engine_profile.gpu_info` -> `multi_processor_count`, `compute_capability`) and read
    back through `TargetProfile.from_gpu_document`; a header without a GPU document (synthetic / hand-built logs) keeps
    `DEFAULT_TARGET`.  Returns (profile, recorded) where `recorded` says the header carried the fact."""
    return target_of_header(getattr(ctx, "header", None))


def record_device(ctx: StepContext) -> str | None:
    """The capture host's device name (`RunHeader.profile["gpu"]["name"]`); where the header carries no device document, the
    name the declared target's card reports (`TargetProfile.device_name`); None where it declares no card either."""
    header = getattr(ctx, "header", None)
    gpu = (getattr(header, "profile", None) or {}).get("gpu")
    name = gpu.get("name") if isinstance(gpu, dict) else None
    if isinstance(name, str) and name:
        return name
    tp, recorded = target_of_header(header)
    return tp.device_name if recorded else None


def vocab_kind(ctx: StepContext, role: str, **statics):
    """The Definition the record target's vocabulary binds the Build's `role` to at `statics`: the Build's `ctx.kind`, so a Compute
    over it is the Build's Call."""
    spec = vocabulary_for("profile", target_of(ctx)[0].numerics_profile).kind(role, **statics)
    if spec is None:
        raise ValueError(f"the record target's vocabulary binds no {role!r}")
    return spec


def target_of_header(header) -> tuple[TargetProfile, bool]:
    """`target_of` for a run header."""
    try:
        # the DECLARED profile when the capture recorded one (`profile["target"]`: exact, incl. `flash_attn_version`), else the
        # device document + the layers' reported FA version (`TargetProfile.from_run_profile`)
        tp = TargetProfile.from_run_profile(header.profile or {})
    except (AttributeError, TypeError, ValueError):
        tp = None
    return (tp, True) if tp is not None else (DEFAULT_TARGET, False)


class WeightOnlyCalls:
    """The record target's `weight_only_calls` in the fold.  Under `once`, a Compute that reads only weight leaves (every operand
    `Shared`, every run in the weights parameter `w_idx`) is issued at its first step; a later Compute of the same Definition, rows and
    weight runs (`vllm_bindings.norm_chain.AddScalarRule`'s key) emits nothing and writes the first one's outputs.  Under `per-forward`
    every Compute is issued."""

    def __init__(self, header, w_idx: int) -> None:
        self.w_idx = w_idx
        self.issued: dict[tuple, list] | None = {} if target_of_header(header)[0].effective_weight_only_calls() == "once" else None

    def key(self, c, rows: list) -> tuple | None:
        if self.issued is None or not rows or not all(isinstance(op, Shared) for op in c.operands):
            return None
        read = tuple(tuple(tuple(r) for r in runs(col.refs)) for col in rows[0])
        return (spec_label(c.spec), c.rows, read) if all(r[:2] == ("p", self.w_idx) for col in read for r in col) else None

    def emit(self, c, rows: list, emit, root) -> list:
        """`emit(c, rows, root)`'s `(output, meta)` rows, or the first issue's outputs (with a meta nothing reads) when `c` was issued before."""
        issued, key = self.issued, self.key(c, rows)
        if issued is None or key is None:
            return emit(c, rows, root)
        if key in issued:
            return [(out, {"output_views": []}) for out in issued[key]]
        outs = emit(c, rows, root)
        issued[key] = [out for out, _ in outs]
        return outs


def header_gemm_arch_family(ctx: StepContext):
    """The tuned-GEMM arch family the CAPTURE host reported (`RunHeader.profile["gpu"]["tuned_gemm_arch_family"]`, written by
    `verity_vllm.engine.engine_profile.gpu_info` from vLLM's own `_get_tuned_matmul_arch_family`), or `...` when the header predates the field
    (the registry then derives it from the capability alone)."""
    try:
        gpu = (ctx.header.profile or {}).get("gpu")
    except AttributeError:
        return ...
    return gpu["tuned_gemm_arch_family"] if isinstance(gpu, dict) and "tuned_gemm_arch_family" in gpu else ...


GEMM_TARGET_SCRATCH_KEY = "r13_gemm_target"


def gemm_target_of(ctx: StepContext):
    """The registered GEMM specialization of the record's target (`TargetProfile.gemm_target()` on `target_of(ctx)`, with
    the family the capture host reported): `(GemmTarget, None)` or `(None, refusal)` — the ONE source of the launch geometry every
    `matmul_kernel_persistent` launch must show (`GemmTarget.launch_config`), shared with Bet A (`vllm_bindings.gemm_pins_for`).  The
    selection is recorded once in `ctx.scratch[GEMM_TARGET_SCRATCH_KEY]` for the fold / resolution report."""
    tp, recorded = target_of(ctx)
    fam = header_gemm_arch_family(ctx)
    gt, refusal = try_gemm_target_for(tp.compute_capability, fam)
    if ctx is None or not isinstance(getattr(ctx, "scratch", None), dict):
        return gt, refusal
    rec = ctx.scratch.setdefault(GEMM_TARGET_SCRATCH_KEY, {"target": gt.key if gt else None, "dot": gt.dot if gt else None, "refusal": refusal,
                                                            "compute_capability": list(tp.compute_capability), "target_recorded": recorded,
                                                            "header_tuned_gemm_arch_family": None if fam is ... else fam,
                                                            "tuned_table_sha256": gt.table_sha256() if gt else None, "launches": 0,
                                                            "basis": "R13 ampere: launch geometry = the registered GEMM target's (verity_vllm.program.frontend.gemm_targets)"})
    rec["launches"] += 1
    return gt, refusal


def pinned_num_sms(ctx: StepContext, profile_pin: int) -> int:
    """[X-01] The `NUM_SMS` a persistent-GEMM launch must show: the record target's `num_sms` when the header recorded the device
    (exact — a launch for another GPU on this host is still a pin mismatch), else the profile's own pin (`DEFAULT_TARGET.num_sms`).
    `NUM_SMS` is the persistent grid size (how many CTAs walk the tile list): every output tile is one f32 accumulator advanced over
    the same ascending 64-wide k tiles whatever the grid, so it is a scheduling parameter of the launch, not a numerical one —
    which is why the value comes from the target and not from the numerics profile.  The choice is counted in
    `ctx.scratch[X01_SCRATCH_KEY]` so the fold / resolution report record which target fact was applied."""
    tp, recorded = target_of(ctx)
    if not recorded:
        return int(profile_pin)
    rec = ctx.scratch.setdefault(X01_SCRATCH_KEY, {"pinned": int(tp.num_sms), "source": "RunHeader.profile.gpu.multi_processor_count (TargetProfile.from_gpu_document)",
                                                   "profile_default": int(profile_pin), "compute_capability": list(tp.compute_capability), "launches": 0,
                                                   "basis": "X-01: NUM_SMS = the target's SM count (persistent grid size; scheduling only under BI)"})
    rec["launches"] += 1
    return int(tp.num_sms)
