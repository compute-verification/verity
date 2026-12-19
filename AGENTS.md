# Verity

Verity represents AI datacenter computations exactly as Boolean circuits, proves claims about them, and derives compute,
memory and network accounting from those proofs. `ARCHITECTURE.md` has the architecture and `GLOSSARY.md` the Glossary.
The same words everywhere: code, Lean, docs and output use its terms. One meaning per word: registered is said only of
information, declared only of the declared circuit, incorrect only of a proof block, and hidden only of hardware. This
file states what holds on `main` now; what a package contains is read from its code. Your checkout and your prompt can
be older than `main`: `git show origin/main:AGENTS.md` wins.

## Map and commands

The tree is in the layout below. `tests/tree.toml` is the layout of record, and `tests/test_tree.py` holds the tree to
it; a line marked "Decided, not yet made" says what the tree lacks.

- `verity/`: the distribution `verity` (the root `pyproject.toml`; `verity/README.md` outlines it). Import from the
  owning module (`from verity.circuits import Program`); `verity` re-exports nothing.
  - `verity/protocols/`: the three layers (Design rules), a directory each, and six beside them:
    - `proof/`: the proof layer: `flock`, with `spot` and `recursion` on it, `spot_flock` on those and
      `spot_flock_recursion` on top, what the other protocols call to prove.
    - `accounting/`: the accounting layer: `compute/pouw`, `memory/pous`, `memory/poub` and `network`, each attester
      inside its accounting protocol. Compilation, which comes first, has no directory yet.
    - `policy/`: the policy layer, `training_detection/inference_only`.
    - `remote/` and `onsite/`: the two lists an auditor accepts, each a spec (`verifier/lean/`):
      `remote/`, an auditor with no devices at the datacenter; `onsite/`, one with devices there.
    - `run/`: no protocol. Its `verifier/` holds the Lean both lists read to join their entries, beside the older
      format's composition (`lean/`), and the auditor device's challenger service (`live_challenger/`).
    - `registration/`: the registration protocol (its site log's types are the Site's).
    - `Spec.lean`: the spec format, with `build` in `verity/runtime/lean/`; `interface/`: each check's Lean interface.
    - `experimental/`: the protocols being tried that no configuration lists (`dither/`, `pearl_c4/`).

    Inside a protocol, `verifier/` is trusted code (its Lean verifier, `lean/`, and while one stands, a Python copy that
    is to go), `prover/` is what its prover builds and its verifier doesn't read, and `attester/` is the
    auditor's device (the network attester, the memory attester).
    `flock/` is the proof system: its Lean verifier and the outer prover (`flock/verifier/`, `Flock.ZkServer`), its prover
    (`flock/prover/`: `verity_flock`, its own distribution) and the agreement with upstream's verifier
    (`flock/prover/agreement/`). `spot/verifier/` is SPOT, with the integrity profile (`profile`).
    `spot_flock/verifier/lean/` is SPOT[Flock], the argument SPOT builds over Flock: what stands on the two lists
    for the proofs, with the recursive audit. The inference-only policy's verifier (`inference_only/verifier/lean/`),
    `spot_flock/`, `remote/` and `onsite/` are Lean only; the policy's Python is its
    `scheme.py` and its Lean's scripts. Code the move brought from `benchmarks/`, which the listing below
    keeps apart from `verity`'s places (a distribution of its own each, `poub/verifier/poub_session/` a place of its
    own): `pouw/prover/clear/`, `pouw/verifier/receipts/`, `poub/attester/live_verifier/`, `poub/verifier/poub_session/`
    and `run/verifier/live_challenger/`.
  - `verity/circuits/`: the circuit language (format in `circuits/PROTOCOL.md`). Three base Lean packages, which Flock's
    verifier and the packages requiring it load, hold the shared Lean: `verity/circuits/base/` (bytes, hashes and
    parsing), `verity/circuits/lean/` (the circuit format) and `verity/commitments/lean/` (frame-v3 and the
    sampling of proof blocks). The circuits written in it are under `verity/circuits/` too: `ops` (the primitive circuits'
    Definitions), `silicon` (the GPUs' exact semantics), `kernels`, `private_circuits` (the universal circuit), and the
    evaluator and a circuit's requirement in Lean (`evaluate`, `requirement`). The served kernels' circuits are
    `library/circuits/`'s (`op_circuits`). Decided, not yet made: every workload circuit Definition moves
    to library/circuits/, and `verity/circuits/` keeps the circuit language, the circuits a protocol itself names and
    only the primitives defining work needs.
  - `verity/commitments/`: the commitment schemes, with `crypto`, `randomness` (the one challenge derivation), `lms`
    and `identity` (Lean), `attest` (an auditor's device's signed period roots) and `periods` (what an adapter hands
    the prover for each epoch).
  - Files directly under `verity/`: the shared interface (`party.py`, `channel.py`, `protocol.py`, `build.py` and
    `errors.py`), served events (`hooks.py`), a Lean verifier's launch (`lean_process.py`), a free port (`ports.py`)
    and a network attester's release formats (`release.py`); `verity/runtime/`, the runtime; and `verity/site/`, the
    Site (`lean/` and `device.py`). `verity_config`, a distribution, is `tools/config/`.
  - `tools/difftest/`: the differential tests that hold the Python to each Lean (`verity_difftest`).
- `calibration/`: the cards, the probes and the measurements that choose parameters. `calibration/hardware/` is the
  data sheets, and data only: `cards/` (one TOML data sheet per GPU, host or server model, or time
  base) and `nodes/` (one per kind of node). `verity.site.device`'s readers (`load_card`, `load_node`) read them.
  Decided, not yet made: the data sheets move to library/hardware/.
- `security/`: the Lean every guarantee is stated and proved in (Lean, below).
- `adapters/`: one directory per serving system, holding its adapter (Design rules). `adapters/vllm/` (`verity_vllm`)
  records each epoch's advice while vLLM serves, compiles it into the epoch's circuit and replays the blocks the
  prover asks for. `adapters/torch/` (`verity_torch`) is the translator from PyTorch to circuits, which also traces a
  training step.
- `library/`: what adapters and benchmarks share and Verity never looks at. Nothing under `verity/` imports it, and
  it may import `verity`. `library/datasets/` holds the input datasets (`input_datasets`, its own distribution): one read
  API over definitions. `library/circuits/` holds the served kernels' circuits (`op_circuits`, its own distribution).
- `benchmarks/`: the measuring side: seven benchmarks (serving, PoUW, proving, the verifier, quality, memory and the
  profile), each a directory whose `benchmark.py` binds one `Benchmark` of `bench.py`, with `workload.py`, the requests
  a serving benchmark sends; its README tables them. `calibration/census/` is data that `verity` only takes as
  parameters.
- `unplaced/`: protocol code that stood under `benchmarks/`, held at its old relative path until its owner places it;
  its README has a row a path, and it only shrinks.
- `tools/verity/`: the `verity` command (`cli/`), `configurations/` (what `verity run` reads: `*_list.toml`, which it
  runs, and `remote.toml` and `onsite_full.toml`, which it refuses; its README tables them), `circuit_check/`, `graph/`
  (the check as a graph of tasks) and `lean/` (the Lean check); `tools/check/`: the one check; `tools/measure/`
  (`verity_measure`): the one record of a measurement, which benchmarks and calibration write, and the machine's
  record, with `machine.py` its shell front.
- `artifacts.json`: the fixture registry, every replicated fixture by `art:` id (no root `fixtures/`: each file sits beside
  its reader). `tests/`: invariants of the whole tree. The tree keeps no archive directory: code that is retired is
  deleted, and history keeps every file. The archived proof systems (A-GKR, B-Ligero, D-SP1, the VOLE prover) were
  deleted in `2091252fe3`; `git checkout 2091252fe3^ -- archive` restores them. The H200 demo and the rest of what the
  layout set aside went with the directory; `git checkout 61f13c2275 -- archive` restores it as it last stood.
- The team's own tooling and machines, which nothing in `verity/` reads: `tools/research/` (runs, the evidence store,
  messaging, pods), `tools/agent-guard/`, `tools/move/` and `infra/` (the team skill). They stay here, and this
  repository is public whole; new infra goes here too. The `platform` repository (compute-verification/infra) is where
  the team's development, coordination and CI harness live: the website, the executor (its `infra/`) and its `.cursor`.

Dependencies point inward, and which folder may import which is one listing, `tests/import_order.toml`, which
`tests/test_boundaries.py` holds the tree to. Its order, its distributions and each place's paths are kept by hand; its
tables are the tree's own, written by `uv run tools/check/import_order.py`, so the listing's diff shows what a
change opens. A file loads only what its own row of the listing or an earlier row holds, in Python and in Lean, but for
the ties the listing names by file (`against`, which only shrinks). No file under a `verifier/` loads one under a
`prover/`. `verity`'s own Python is in places, each the directories and files its `place` entry names, and a place's
Python imports only its own place and the places its `loads` lists: to allow an import, write it, run the generator
and say why in the pull request. A place under a `verifier/`, an `attester/` or a `device/`, or one the listing marks `trusted` (the
wire, the deployment layer, the Site, the record, the Lean of the verifiers' side with its tests), is
the verifiers' side, trusted code; the rest is the provers' side and the Python that mirrors the Lean for speed. Until
its protocol's verifier is Lean, a trusted place loads and reaches only the places the listing froze for it, and from
outside the trusted places only the files its `loaded_by` names import one, a test included; these lists only shrink,
and the generator writes a line into one only under `--grow`. What the trusted places reach outside themselves is the
soundness path, which only shrinks: `verity/circuits`, `verity/commitments`, `verity/commitments/crypto` and
`verity/commitments/randomness` (the first two hold a few files outside those directories too, which their `paths`
name); none reaches the catalog (`verity/circuits/ops/` and `silicon/`) or the kernels. The rest can't affect
soundness. Python of `verity` in no place only groups packages and imports the standard library alone. A directory
under `verity/` with an import root of its own is a distribution the listing names with its owner: `verity` loads none
of them by name (a load by file is read only into `benchmarks/`) and imports no other distribution of the workspace.
`infra/` is the last row, so nothing outside it loads it but a listed tie, and nothing under `verity/` imports an
adapter (`KNOWN` in `tests/test_integration_boundaries.py`).
A Lean package requires Flock's verifier only while `REQUIRES_FLOCK_VERIFIER` lists it, and the three base packages
require nothing above them (`BASE_LEAN`).
`benchmarks/` is measurement only: nothing outside it imports its code, by package name or by a path put on `sys.path`
or loaded by file (`BENCHMARKS_IMPORTERS` names today's importers); a number a protocol uses reaches it through a card
file citing an `art:` id. Target, not yet enforced: the layout's own rules. The runtime imports no protocol, and no
protocol or adapter imports it; `circuits/` imports nothing and `commitments/` only `circuits/`; no code imports
`security/` or the hardware data; inside `verity/protocols/`, flock is at the bottom, spot and recursion on it,
spot_flock and the audits on those, and the two lists last; no protocol imports a configuration.

`verity` is the one command: `verity check [tests|lean|circuits]`, `verity bench NAME`, `verity run CONFIG`, `verity verify proof ARGS`,
`verity --help`.

~~~text
uv sync --all-packages --extra torch-cpu        # the whole workspace, editable, with CPU-only torch (GPU work: a member's `torch` extra)
uv run tools/check/suites.py             # the suites whose inputs changed; --quick: no slow tests
uv run --extra torch-cpu verity check           # the whole check
uv run verity bench [NAME]; uv run verity figures  # the benchmarks (benchmarks/README.md); the bounds per period
~~~

The team's agents run these remotely (the team skill).

## Design rules

The rules in force, each stated as itself; the friction skill has the standing rulings stated nowhere else.

- **A protocol is written once, as a spec, and one loop runs every party.** A spec (`Core.Spec`) is one run: its parties
  and its rounds in order, each round one message, the last the verifier's: the run's bit. A spec may import specs and
  hold runs of them, as SPOT, the recursion layer and a list do; none is on top and nothing
  orchestrates. `build` gives each party its algorithm, the one loop over the order (`Core.Order.walk`), the prover's
  too. A message is a Lean function of what its sender holds, or a function of its device that the spec names; an abort
  ends the run rejected. The parties are the prover, the verifier and the attesters; a layer above the spec splits one
  into subparties and changes no message. The runtime (`verity/runtime`) runs any spec: it carries the messages, reads
  each party's clock, flips its coins and stores what its device keeps. The placement is its input, no part of a
  spec or the hardware description. The accounting layer gives the policy layer verified properties of blocks, and
  nothing else. Where `main` differs: ARCHITECTURE.md's section 7.
- **The workload is the developer's private input:** a compiler (a function from advice to a circuit and its
  partitions), the advice and the trace (the compiled circuit's values). Requests are advice: the advice's length is
  the number, in log space, of choices the prover made after registration about what its registered circuit is. A
  workload reads its circuit's inputs from an input dataset through the one read API (`library/datasets`); Verity
  quantifies over all input datasets, which are not protocol structure, and timing is a view over one. In the first
  version compilation is a protocol that accepts everything, every result says "compilation not verified" beside it,
  and there is no outer proof, so the auditor sees the circuit's description.
- **One circuit, one commitment, SPOT with levels.** This is the shape every protocol and adapter is to have. An
  adapter hands Verity one circuit C per workload, registered by digest before any coin, with its partition into
  blocks and its public layout, which gates are the system's external inputs and outputs. C's wires are its edges, and
  no dataflow lives in side text. One public, deterministic registered compiler builds C and fixes its partition and
  wiring, not the prover; what is registered is C's compact description (templates, batches, scans), which the verifier
  reads and never unrolls. The prover commits a trace (Circuits and values). SPOT has one form, with levels: the auditor
  fixes a list of levels before any coin, each a partition with its sampling design; live coins sample blocks level by
  level, and each block sampled at the last level gets a zero-knowledge proof that its committed outputs are the block
  applied to its committed inputs. One level is the basic form, and two are the default unless the audit is composed
  with useful work. An author supplies the workload, the design and δ; an accept reports ε at δ. The other protocols
  stand on the same C and commitment: PoUW credits blocks of C, the exfiltration, infiltration and inference-only limits
  are corollaries of SPOT's guarantee computed from C's description, the memory and network audits tie C's registered
  inputs and external gates to the machine, and the one verdict reads every subprotocol's. Where `main` differs:
  ARCHITECTURE.md's section 7.
- **Circuits and values.** A circuit holds only gates. Everything a program or a request brings, every intermediate and
  every output, is a value, touched only inside a zero-knowledge proof. Only the values on wires that cross a block
  boundary are committed, each under a hiding leaf; the values inside a block never are. Each such wire is to have one
  commitment that every block reading or writing it shares, so there is no wire check to switch on; today each
  block commits its own rows, and a wiring check (`HmLinks`) ties them only where an audit's case names a wiring.
  A hiding leaf's salt is fresh operating-system bytes, or the randomness module's keyed SHA-512 stream under a key
  made fresh for the one step, pass or registration it salts. No other derivation salts a leaf, and no verifier
  chooses or learns a key (`verity/commitments/hm96/PROTOCOL.md`, section 3; `tests/test_no_keyed_salts.py` enforces it).
- **Everything zero-knowledge.** Every protocol is, PoUS included. Only four kinds of things are public, each with its
  reason: protocol structure, the protocol's outputs, the verifier's coins and samples, and hiding commitments. Partitions
  are private and their properties public: a proof block's outputs fit its Definition's public size class, a power of two
  from 16 to 262,144 bits, and its output bits count in leakage (provisional; `SIZE_CLASS_MAX` = 16 restores the
  16-bit limit). A plain path, Flock without `--zk`, stays for a deployment whose values needn't be hidden: it
  works end to end beside the zero-knowledge paths, tests cover both, its guarantee is soundness alone, and
  `verity verify proof` refuses a plain run past what the plain theorem covers (one table today).
- **One proof system, in layers,** for PoUW, PoUS and network attestation: the inner prover behind the outer prover,
  the challenger and the verifier. Flock, the argument system, proves one statement; the sampling layer (SPOT) samples
  blocks on live coins and owns the selection and the integrity profile; the recursion layer's outer proofs stand for
  the developer's proofs; the ZK layer (the outer prover) is the only exit to the auditor. A protocol states what is
  committed, which blocks need proofs, the public Program each must pass and what it does with the outcome; the layers
  and `verity.commitments` own commitments, live coins, the record, the selection, proving and verifying. A protocol
  carries no policy parameter: it surfaces what its sample established (ε at δ), and the model's size is public. These
  core protocols wrap SPOT[Flock], the sampled proof system, in the recursion layer and the outer prover. SPOT takes
  its argument system at build (SPOT(X) for any X) and knows one prover, not how it is split: the research release's
  inference server, which serves and commits its values, and its proof server, which replays the sampled requests,
  proves them and talks only to the verifier, are the prover's subparties. Bits sent to the verifier are not
  exfiltration. The demonstration adds the network attester as a separate layer: it stamps each request's release order
  and bucket at ingress, which the certified tick admits by, so the scheduler's choice of batch is no longer advice.
  SPOT[Flock] reads that stamp as a certified input and never imports network attestation, which has its own code, guarantee
  and proof; the two compose only above both.
- **One hash: SHA-512 with its whole output, everywhere.** Commitments are hiding commitments (`hm96` rows, or keyed
  leaves: a subtree's digest SHA-512(ks ‖ salt ‖ M_top) under a window's secret key) in frame-v3-sha512 trees, and signatures
  are hash-based (LMS, n = 64). Two named exceptions: Pearl's FP8 scheme as Pearl defines it,
  and Duo receipts, PoUW's per-step keyed u32 mul/xor/rotl folds over committed accumulator words, which bind under the
  assumption H-μ⁺ (`ResourceAccounting.Assumptions.TS.OperandHMu`). Transport has one more: ML-KEM-1024, for a cableless remote
  party's sessions only, its key always XORed with a SHA-512 one (never below hash-only) and never on pair links
  (`ind-cca/ml-kem-1024`).
- **Live coins only.** No Fiat–Shamir, except at two rates where live coins are impractical: PoUB's pass seeds
  inside an epoch, from its live challenge and the previous pass's root; and PoUW's noise seeds, which hash
  the epoch's live salt (`pouw.salt`) and commitments fixed before the noise is used. Under Pearl+, a fixed
  operand's seed is s512("seed-B", salt ‖ root_B), once per fixed operand and epoch, and an activation row's is
  s512("seed-A", salt ‖ its row digest ‖ root_B ‖ call index, row). Grinding is priced where the developer picks after
  the salt: Pearl+'s guarantee charges it as oracle queries in TT_OUT's game, with no μ^m term. H1's
  seed is one per matmul, seed_j = SHA-512(tag ‖ salt ‖ position ‖ root(A_j) ‖ root(B_j)), which a sampled proof block's
  proof derives, and its guarantee prices grinding at μ^m a try for a steer that needs m noised coordinates. No
  retries: a failed proof is a visible failure, and nothing resamples. In the core protocols each of the outer prover's
  statements is fixed before any run flips coins and gets exactly one run, with its own live coins; no
  statement reads another run's transcript or coins; every run is recorded and
  every verdict counts (provisional).
- **Output accounting: every output bit is explained, certified or charged.** What leaves (y, the network attester's record of
  every byte out, timing included) must be a function of what came in (x, certified), registered information (weights,
  configs, the compiler B, Definitions), advice (a, committed before the coins) and the wrong blocks: given those, at most
  one y is self-consistent (else the bound adds log₂ of how many are). Explanation: the circuit C = B(x, y, a) outputs y's
  serialization and the audit checks the equality, and every bit B reads from y is such an output. Prefix stability:
  changing y at or after step s doesn't change what C computes before s. Every block is a function of its committed
  inputs. Anything the prover chooses that reaches y or B is advice and is charged; anything else that leaves is refused
  by the egress spec.
- **Nondeterminism is quantified, never buried.** Every value a circuit reads is the output of one of its
  blocks, a certified input, a registered value, or advice charged at its width. A value the served hardware decides
  (an atomics order, a split choice) that no block computes is never a free witness checked by a relation: serving makes it
  canonical so a block computes it, or it is advice. A relation check stands in for computing only where its outputs are
  unique: a Lean lemma, once per Definition and for all its other inputs, that any two witnesses it accepts give the
  same value on every output wire. Its witness then carries no bits; until the lemma holds, it counts as free input at
  its width.
- **Verifier cost: O(circuit description), never O(unrolled circuit).** A verifier works in
  proportion to the descriptor it reads (its Definitions, nodes and references) and never walks every gate, batch member
  or scan iteration: it summarizes once per specialized Definition and multiplies through batches and scans
  (`InferenceOnlyCheck.Desc`). An unrolled walk survives only as a difftest's reference. `tests/test_verifier_cost.py` enforces it
  (the walks still open are its `ALLOWED`), and `benchmarks/verifier/` measures it.
- **PoUW is mostly useful work.** A PoUW scheme leaves the useful work at least half of the honest developer's GPU
  effort, its commitments and checks included. The trivial PoUW, which hashes every product and leaves
  useful work near 1% of that effort, is ruled out as an answer; it stays on main only as a reference. Pearl+ is held
  to the same floor. Useful work's GPU code is one subsystem of three kinds of piece, a scheme (the mathematics,
  once), a build (one scheme for one GPU architecture) and one driver, with two seams, the hardware and the commitment,
  which is Verity's. It keeps Dither as a protocol, the FP4, FP8 and INT8 matmul paths and the filler, modular over
  H100, H200, B300 and RTX PRO (`verity/protocols/accounting/compute/pouw/prover/README.md`).
- **Auditor-trusted devices.** The network attesters and memory attesters sign what they see; what they sign is
  witness and never reaches the auditor in the clear. Each is the auditor's hardware on a machine the developer doesn't
  control, never a process on the developer's node, and trust in it and its host is the named assumption `trusted-device`.
  Nothing the developer runs or hosts is trusted. "Network attester" is its one name, never "network certifier", "warden" or "tap".
- **The audited hardware is untrusted, and so is its vendor.** No guarantee rests on a GPU attesting its own
  SKU, firmware or clocks. Hardware constants (f_max, peak rates) come from the data sheet under two or three readings,
  and later from a separate physical calibration. A device's capacity is an assumed bound on its true peak compute
  capacity, and nothing else: no power attester, power ceiling, energy floor or meter enters a protocol, premise or
  plan.
- **Lean is the definition and the only verifier.** Python never decides a verdict and never
  re-implements a verifier. The provers' Python (the listing's untrusted places) mirrors the Lean for the prover's
  speed, held to it by difftest. A Python copy of a Lean verifier is deleted in one change with its generator and its
  difference test, once the Lean program's cases are frozen as a committed fixture or `#guard`s; until then it and what
  it loads stay on the soundness path (the listing's trusted places), which gains no load.
- **Soundness and zero knowledge in Lean; completeness may be Python.** What a guarantee says about a cheating
  prover is proved in Lean or rests on an auditor-trusted device; that honest serving passes may be checked in Python.
- **That a circuit computes what the model computes is completeness, never proved.** It decides only whether
  honest serving passes: every guarantee is about the registered circuit, one that passes circuit-check, and the
  developer's completeness tests hold it to what the engine computes (circuit-check, hardware captures, served outputs,
  the vLLM adapter's tests), one kept and consolidated set of tools. Nobody proves it, lists it
  as an assumption or counts it as a gap. Lean holds one description of the circuit, the parsed circuit file the verifier
  checks, and defines every other layer's circuit from it.
- **Adapters are frontends, and Verity owns what verification rests on.** Everything soundness or
  zero knowledge rests on is in `verity/`; an adapter holds only what completeness rests on: it finds the engine's
  values and calls Verity's commitment functions, and holds no commitment, salt, sample, record or verdict code of its
  own. An adapter may import any part of `verity`. Its compiler is the adapter's, written in the circuit language.
  Verity has no notion of torch: its vocabulary is circuits, values (bit strings, not typed tensors), commitments,
  coins, proofs and verdicts; models, checkpoints, requests, batches and schedulers stay out of `verity/`, and
  those still in it (network attestation's advice format) move out to the adapter. An adapter hands Verity only: one
  circuit per workload, whose wires are its edges, partitioned into blocks, with its public layout of external I/O,
  registered by digest before any coin; for run-time
  choices, a registered compiler (a circuit with a public length cap) and the advice it compiles, a bit string Verity
  never interprets, whose length is charged; the values, committed in a `verity.commitments` scheme and registered
  before any coin (under a two-stage sampling design, a sampled replay block's interior between its two stages); and on a
  sample, the sampled proof blocks' openings, to the inner prover.
- **Results are per monitoring period, over all compute.** The time length of interest is the monitoring
  period (Glossary), not the epoch or the demo. Every result, in a report, a
  table, a PR or a message, is presented for monitoring periods of one week, one month and one year, and over
  all compute, in AND gates: the world's (*adversary resource model*), a datacenter's beside it, though a demo checks
  one. The datacenter's size (from `calibration/census/`) and the epoch's length are stated parameters, and a
  figure scaled from one machine says which parts are proved and which are scaled. Give each bound as its pooled total over
  the period and as a share of the compute it covers, beside the per-epoch figure, never instead of it: a
  per-epoch δ that looks weak is not the result.

## Tests

Every test is under `tests/`: X's in `tests/X`, one suite each, run in its own process and cached by input; `tests/`'s
top holds only whole-tree invariants. Running them, what a suite may read, slow tests, fixtures and dummy credentials:
the testing skill.

No test reads wall-clock time (no sleeps, clock readings or timeouts: wait on the event or inject the clock;
`tests/test_no_wall_clock.py`, exceptions in `ALLOWED`). A test that flakes is deleted, not rerun. A test adding over
about a minute to `check` says in its docstring what it catches that a cheaper one can't.

**No dishonest runs.** That a cheating prover fails, the guarantees say and the Lean proofs establish; nobody runs one
end to end to see it. No benchmark or served run has a dishonest arm, and no gate or goal asks for one. An
end-to-end run is one honest run the verifier accepts, a smoke test; a benchmark measures. A verifier's named refusal
keeps one small test or Lean `#guard` in its package's suite. A demo of a refused cheat waits for Daniel to ask.

**A test run shows the code runs; its size carries no guarantee.** Run each variant at the smallest size that runs its
code: a sample taking every proof block is no reason to hold a run back or enlarge it. The proofs give the guarantee; a
result extrapolates it to all compute.

Bookkeeping, fixable after landing with no claim false meanwhile, warns for a later PR to fix: the root suite's
bookkeeping tests (`BOOKKEEPING` in `tests/conftest.py`: lane text, retired terms, doc paths, naming, stale allowlists,
Markdown caps) and ruff's style findings. Ruff's errors, a crashed scan and whatever can make a claim false or can't be
undone fail.

## Circuits

A change that adds or modifies a circuit (a Definition, a subcircuit template, a Boolean lowering) passes
`uv run circuit-check <definition|template|sidecar>`, with its report in the PR. A new Definition gets a binding in its
module's sidecar (`<module>.circuit-check.py`, pins in `.circuit-check.json`), which the suite enforces.

## Checking and merging

**ci's one goal is the landing metrics, and ci has full autonomy over the landing system** (Daniel's ruling: only he
changes or removes this paragraph). The metrics are the time from a ready mark to `main`, as a median and as the slowest
tenth, and the share of marked PRs on `main` within two hours; ci keeps them well specified, each counted in one place.
To make them go down ci does whatever it takes: it changes or removes any process, limit, gate, hold or other constraint
of the landing system (the mark and its preflight, the readers, the queue, the check and what it gates), experiments and
takes risks, without asking anyone, whatever the rest of this file, a skill or a lead's order says. It tells an owner
after removing something of theirs; nobody restores it or asks ci to justify it first.

There is no GitHub Actions CI. `check` (`verity check`, `tools/check/check.py`) is the one check: every suite,
`circuit-check --all`, Flock's Rust build and tests, the Lean verifier's build and partition check, the Lean check, and
`lean-agreement` (against upstream's Rust verifier) when Flock or its Lean verifier changes. The runners report facts: each
suite, test, target and step's real verdict. What gates and what may stay red is the landing policy,
`tools/check/policy.toml`: its `off_gate` jobs, and its allowances, each an id, an owner, a UTC expiry and a reason, under
which the verified queue takes a failure as not red until it expires. `circuit-check` is off the merge gate until
`circuit-check --all` fits inside the rest of the check: a recorded check and the move of `main` leave it out; a
candidate's check still runs it, and its red there holds nothing.

A pass of a test suite, a circuit-check target or a Lean package's Lean check is reused only while every input it read is
unchanged.

A part's verdict is reused while a hash of its declared inputs, the base image and its runner is unchanged, so a
docs-only change reruns nothing; a nightly uncached check must agree, and a disagreement is fixed in the check. Every commit of
`main` is checked whole, before it lands or, for a plain candidate under `--gate verdict`, right after: the verified queue's
loop (`research queue vqueue`, ci's) merges the marked PRs that have a land
verdict, are low-risk or are certified moves onto `main` as a candidate, checks it (by default graph2's tasks, with lean-agreement and
ratchet-gate run beside them; under `--gate check`, every job in shards), and fast-forwards `main` only to a candidate with
no new failure: each gating task passed, failed only where an unexpired allowance of policy.toml at its base covers, or
fails on its base too. Under `--gate verdict` a plain candidate lands on its members' land verdicts and the quick tier,
`main`'s whole check follows each landing, and a red check reverts the one culprit or, with no culprit, sends plain
candidates back to the whole check until `main` is green; a candidate is plain when each member has a land verdict of its
own, is no move and touches nothing drive.toml's `verdict_excludes` names, nor any entry of its `lowrisk_excludes` that
`verdict_plain` doesn't list (with either of the first two empty, none is plain), so every other candidate (Lean, a lock, a move, a verifier or device, the soundness path, the Lean check) keeps
the whole check before landing. A failure the candidate's base shares blames none of its PRs;
any other's suspects are the PRs whose change touches what it names (its files, the files declaring a Lean declaration it
names), every PR when none does: a lone suspect is ejected, several are bisected, and in the same tick the candidate and
those above it are rebuilt without them. A candidate holding a Lean, lock or spec change runs lean-audit alone first (its records run) and is checked on the
commit of the lock records it regenerated, so `main` moves only to regenerated records. What drive.toml lets warn (its
`warn_gates` and `warn_steps`), a step off the gate and a lock's bookkeeping hold nothing, and the owner fixes it in their
next PR: a warn gate's failure is printed at the ready mark, a red off the gate that its base's run doesn't share is rung to
who acts on it under the loop's `--gate check` or `verdict` (to no one under graph2), and a lock's bookkeeping is told to `lean` and each
owner a warning names. How a PR lands, from its ready mark to `main`, and the loop's rule for each case: the team skill's
Landing.

An owner closes its own PR once `main` holds its change or another PR carries it, with one line naming the commit or PR
that holds it. Nobody is asked first, and a superseded PR is not left open as a record: the closed PR is the record.

## Lean

- **Soundness is one theorem.** Protocol soundness (`Verity.Soundness`) is to be one theorem over everything the compiled
  Lean verifier accepts, for arbitrary Boolean circuits, with no hypothesis on the circuit file or the statement's form;
  this is a requirement, not a claim that `main` proves it. The verifier refuses any form its proof does not cover: the
  two-stage form is built and refused by name (`Spot.Levels.TWO_LEVELS_REFUSED`) until a soundness theorem covers its
  accept. Circuit inputs and outputs use one canonical format, proved in general, so a new workload needs no verifier or
  proof change.
- **The math is modular.** Soundness and zero knowledge are each one theorem in layers, each layer proved once over the
  guarantee of the layer below: one run's knowledge soundness for sampling, sampling's for recursion and for an
  audit, an audit's for an accounting bound, and every subprotocol's for the one verdict. Each configuration
  (zero-knowledge, plain, recursive) and each protocol instantiates those theorems: each deployed guarantee is to be an
  instance of a layer theorem, not a proof of its own (today most are proved on their own), and a proof that redoes a
  layer is refactored onto the shared one. The ZK, sampling and recursion layers are each to be one generic compiler,
  generic in the argument system and the circuit type; Flock over Boolean circuits is one instance, today the only one.
- **One vocabulary.** A concept more than one guarantee reads (the circuit, commitments and hashes, coins and samples,
  probability, partitions, levels and proof blocks, devices and signatures) has one definition, in `Core` or `Hash`,
  which every area and protocol reads; an area defines only its own, and no new Lean or Python adds a second definition
  (`tests/test_lean_vocabulary.py`).
- **Lean is code or security analysis.** Code stays with its subsystem and never requires `security/`: Flock's
  executable verifier and the outer prover (`verity/protocols/proof/flock/verifier/`, its release side in
  `verity/protocols/proof/recursion/verifier/zk_server/`), the PoUS grader (`tools/pous_grader/`); the network attester's
  program, the policy's verifier and PoUB's verifier, each in its protocol's `lean/` with a difftest. Under
  `FC_ZK_SERVER=1` every byte that leaves is computed by `Flock.ZkServer`; the ZK theorem
  (`Flock.zk_server_lean_loop`) reads the released bytes through
  hypotheses not yet proved about the live path. The analysis is `security/`, three trees: definitions
  (`Definitions/`, the package `security`, Mathlib only: the vocabulary, named assumptions and guarantee
  statements a reader checks), properties (`Properties/`, `security_properties`: statements about the code's Lean
  functions) and proofs (`Proofs/`, `security_proofs`, ArkLib allowed: every proof, lemma and proof-only definition, with
  `<Area>.SecurityProofs.G : <Area>.Guarantees.G` for each proved guarantee). No statement or module of the definitions
  or properties trees reads the proofs tree (`trees` in `security/lean-audit.json`, whose `except` is the cleanup's to-do). A subsystem's Lean goes in its own area of each tree (`Core`, `InferenceOnly`,
  `Pouw`, `Pous`, `Certifier`, `Flock`, `ResourceAccounting`). All packages share one toolchain and one Mathlib revision,
  bumped together in a PR of their own.
- **The Lean check** (`tools/verity/lean/check.py`) builds every file and replays every declaration through the kernel:
  only `propext`, `Classical.choice` and `Quot.sound`; no `sorry`, `axiom`, `native_decide` or kernel bypass; a
  premise is a named `Prop`, taken as a hypothesis or read in a guarantee's statement, listed by name in the lock: a
  named assumption (`assumptions`) is declared in `security/Definitions/Assumptions.lean` or a module under it, and
  every other premise is open (`open`, with the Linear issue that discharges it and its due date), a list a PR's
  `--update` never adds to, unless it is part of what its guarantee says (`domain`, with a one-line why; an honest
  witness must conclude it). A guarantee is deployed (`deployed`) only with an honest witness, a theorem that an honest
  run is accepted, and the check fails on one without. Each deployed guarantee rests, outside the trust base (`trust.base`: SHA-512's
  collision resistance, uniform randomness, an honest verifier) and the premises a ruling's rule lets it alone rest on
  (`trust.extra`, each with its reason), only on the premises its `trust_gap` entry lists, which `--update` never adds
  to; the check prints each one's gap, the number Daniel drives to zero.
- **The lock.** Each package's `lean-audit.json` lists its guarantees, and `check.py --update` records each one's
  statement, the definitions it reads and the premises it takes, so a changed statement is a changed record, which a PR's
  own check regenerates rather than fails on and a candidate's records commit carries (`vqueue_records`).
  A guarantee that only moved keeps its record (`--update --moved MOVES.json`). Bookkeeping warns rather than fails
  in a candidate's records run. A PR's own check still fails on it. The records run repairs it in its records commit and
  warns, naming each entry's owner, and the next PR fixes it. Bookkeeping is an unlisted or misfiled premise, an
  `unwitnessed` entry its guarantee's statement moved from (re-keyed), a stale entry, a premise a `trust_gap` entry lists that its guarantee
  no longer rests on, a missing owner, or a cap of `unread-caps.json` or
  `tests/test_lean_packages.py`. A cap more than its room above its count only warns, in every check. The build, the replay, the axioms, `sorry`, `native_decide`, a kernel bypass and a
  malformed lock always fail, and so does a guarantee the witnesses rule holds to witnesses it lacks with no `unwitnessed`
  entry: an exemption is a ruling, which no run writes. Lock files conflict on merge only where `tools/verity/lean/merge.py` can't vouch for the
  merge: a lock in a `format` newer than it knows, the worktree's copy merging in newer merge rules, or a merge that would
  drop most of a section. The registered driver runs `origin/main`'s copy wherever the repository has that ref.
- How to work on Lean (the edit loop, why two agents never share a writable `.lake`, `upstream` watch entries): the
  lean-proofs skill.

## Working principles

- Solve the task with the smallest clear implementation, reusing code and commands before adding any. Enforce
  deterministic requirements in code, with the fix in the failure message, rather than in prose. Remove obsolete rules and
  machinery rather than accumulating them.
- **Add only what was asked for.** A design, a page, a schema, a goal or a message holds what solves the stated problem
  and nothing else. A field, count, label, option or caveat goes in only when it answers a question someone has asked:
  that the information is at hand, or might be useful later, is no reason. Offer an extra in one line, and don't build it in.
- **Something broken becomes a benchmark.** A step that fails or costs far too much (an OOM, hours where minutes would
  do) gets a directory under `benchmarks/` with one or two numbers, a guard that a faster version is still correct, its
  baseline and a target. Several workers then drive the numbers down, each with its own approach, branch and `research
  run` compute. Each measured run carries a label with its numbers, and the best one that passes the guard lands.
- **A slip made twice becomes a tool.** When you make the same kind of mistake a second time, or see that two agents
  have each made it, a note to be more careful is no fix. That day, change the tool so that kind of mistake can't happen,
  or fails with the fix in its message (a refusal in the shell hook, a default, a check), in a PR that names the slips it
  ends. Watch for the signs in your own work and in what you read of others': a rule kept by hand, a slip listed for a
  later review. Another owner's tool gets the PR all the same, and its owner is told.
- **The tree gets smaller over time.** Make two interfaces or definitions of one thing one, make things extensible,
  delete dead and superseded code, and move data and logs to the evidence store.
- **Consolidate onto the shared interface.** When you touch code or Lean near the one circuit, the one commitment, the
  levels or a layer theorem, move it onto the shared one in the same change, without asking. Add no second definition,
  serve path, audit path, id, record field or proof of a layer; where the shared one lacks what you need, extend it and
  tell its owner, never copy it. A reader holds a change that adds a duplicate.
- **A decision rolls out in the change that records it.** A PR that records a ruling, or retires a term, a path or a
  procedure, rewrites every place that states the old way: `git grep` this file, ARCHITECTURE.md, GLOSSARY.md, the
  skills, READMEs, docstrings and CLI help. Fix a stale statement on sight. `tests/test_doc_paths.py` warns on a doc
  naming a dead path.
- **A survey is answered at once.** A question sent to several people for their answers (a survey, a what-if, a price)
  asks each to answer on reading it, with what they know now, and sets no later deadline. An answer that lacks a figure
  says "not known" and the hour it will be known. Each answer is passed on as it arrives, not held for the rest.
- Never print a secret's value. List environment variable names with `compgen -e`, never `env`, `printenv` or tmux's
  `show-environment`, and an env file's with `python3 tools/agent-guard/envnames.py FILE...` (on another machine,
  `ssh HOST python3 - FILE... < tools/agent-guard/envnames.py`), never `cat`, `sed`, `cut` or `grep` on it or on a glob
  over its directory, which matches the keys beside it. Look at a key with `stat`, `sha256sum` or
  `openssl pkey -in FILE -pubout`.

## Where writing goes

**The repository says what is true now and how to reproduce it. It is not a record.** A reader learns from it what each
part is and does, its contract in the Glossary's terms, the rules, and how to run each measurement (a benchmark's runner
and its parameters). What a run measured, what happened and who decided live outside it, and the tree doesn't cite them:

- **In the tree:** code, tests, Lean, circuits and their pins, the parameters and configuration code reads (with their
  public sources: a data sheet, the census), small fixtures beside their generators, and maintained current-truth docs
  (`README.md`, `AGENTS.md`, `ARCHITECTURE.md`, the root's `GLOSSARY.md`, `DESIGN.md`, `DISCREPANCIES.md`, `SKILL.md`,
  `CHANGELOG.md`, `*.template.md`, `PROTOCOL.md`; `tests/test_repository.py`). The root has no README: an agent starts at
  this file and `ARCHITECTURE.md`, and a directory keeps a README only where an agent couldn't find its way without one.
  A protocol keeps its `PROTOCOL.md` only while experimental: the PR whose Lean covers it deletes it. Every protocol's
  and subsystem's README is its architecture on one screen, very concise, an architectural reference.
- **Not in the tree, and not cited from it** (code, comments, docstrings, Lean, READMEs, docs): measured results
  (numbers, tables, plots, overheads), reports and drafts, and the process's ids and names: run, `art:` and `note:` ids,
  Notion pages, Linear issues, Slack threads, PR numbers, agent ids, lane and worker names, dates, and attributions such
  as "(name, date)". A rule or a constraint is stated as itself. Only the skills, which describe the team's process,
  name its roles (a handle as an owner). Results are published from the store, never copied into the tree: a
  reader who finds no overhead figure in the repository has found it working as intended, and runs the benchmark or reads
  the published result.
- **Where those live:** results in the evidence store, why a line changed in git, and open work, decisions and reports
  outside the repository (the team skill).
- **An id a tool reads is data, not prose.** It goes in a declared data file the tool reads (`artifacts.json`'s
  `art:` ids and digests, a lock's records, the handle registry, a table's runs of record), never in a comment, a
  docstring or a doc.

## Comments and docstrings

The default is none. A reader has this file, `ARCHITECTURE.md` and the Glossary, and can read code. Write one only for:

- **A file:** at most one sentence saying what it is, where its path doesn't.
- **A function, class or declaration:** what a caller must know that its name and signature don't say (a unit, an
  invariant, when it refuses), in one to three lines. No `Args:` or `Returns:` that restates the signature.
- **A line:** why it is the way it is, where a careful reader would otherwise "fix" it, in one or two lines at that
  line.

Each is in the present tense, about the code as it is, in the Glossary's words. None restates the code or another file,
or says what the code used to be, what changed, or anything "Where writing goes" keeps out of the tree. Text a program
reads keeps its form: a tool's directive (`# noqa`, `# type:`, a licence line), a docstring printed as `--help`, text a
test pins, and the docstring of a Lean declaration a lock lists (the lean-proofs skill). When unsure whether something
is surprising, leave it out.

## Skills

`.agents/skills/`: `testing`, `lean-proofs`, `kernel-engineering` (PoUW GPU kernels on sm_120), `smell-check` (before you
call something served, end to end, proved or credited), `writing-runs` (a job for `research run`), `friction` (when
something is in your way, and the standing rulings), `process-design` and `authoring-skills` (at most 16 KB a skill).
The team's own agents start with `team` (machines, landing, lanes, and where work, notes and evidence live), then
`coordinating`, `using-slack`, `asking-daniel`, `writing-goals` (your goals in the plan Daniel reads) and `team-shapes`
(which team a piece of work gets, each shape with what its uses measured, and how any agent tries a different practice).
