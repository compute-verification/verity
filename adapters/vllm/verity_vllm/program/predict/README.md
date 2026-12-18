# verity_vllm.program.predict

A Build's Programs predicted ahead of time from a workload's facts, without tracing, and what is built on the
prediction. The package's docstring lists every module.

## Interface

- **Provides:** the predicted Program (`build`) of a workload's facts φ (`phi`; `score.phi_of` reads a workload's from
  its declared inputs) and its comparison with the traced one (`aot`); a workload's ahead-of-time Build (`aot`,
  `compiled`), with the names the audit reads written down from φ (`naming`); `steps`, which compiles a served run's
  advice into the Programs its committed rows must pass, with what one served engine step calls for (`step_needs`); an
  epoch's advice compiled into its circuit's description (`epoch_circuit`, with `served_needs`, `served_wires`,
  `served_step` and `wiring`); a served window as its class's one Circuit (`window_circuit`, with `window_class`,
  `window_weights` and `scan_state`); a day's inference blocks counted from its windows' circuit records
  (`block_counts`); and the commands `verity-vllm predict` and `verity-vllm block-counts`.
- **What others import:** code outside the integration imports the modules `tests/test_vllm_public_api.py` names
  public, from each only the names its `__all__` lists, and those that test lists as known until their importers move.
  Besides the command line's two, library code reads one name
  as text, so it stays where it is: `steps.compile_steps`, the registered compiler's name that a run's advice is
  bound to (`pipeline.advice.COMPILER`).
- **Loaded by:** `benchmarks/prove_path`, `benchmarks/inference_only`, `benchmarks/compile_cost`,
  `benchmarks/one_stage`, `benchmarks/route_capture`, `benchmarks/spot_proved`, `adapters/vllm/tools` and a test of
  `verity/circuits/requirement`; the command line (`pipeline.cli`) loads `cli` and `block_counts` by name. No module of the Build, the Match or the Commit imports it.
- **Loads:** `verity.circuits`, `verity_vllm.definitions`, `verity.commitments.periods` and `verity.commitments`;
  SPOT's modules under `verity.protocols.proof.spot.verifier` (the network attester's scan state only through its
  declared scheme's port, `scan_state.PORT`); and the integration's `program`, `config`, `pipeline`, `engine`, `check`,
  `records`, `observe`, `acquire`, `query`, `protocols`, `correspondence`, `target_family` and `errors`, with `commit`
  inside a function.
