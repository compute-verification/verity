# Extracting a protocol's minimal security proof

How we bring one protocol's security proof out of the deployed tree (`security/Definitions`, `security/Proofs`) into
the smallest coherent construction that supports its theorems. Flock and VEIL are the worked example
(`Proofs/Veil/*`, `Proofs/Core/Game/Coins.lean`); PoUW, PoUS and PoUB follow the same steps.

## The bar

DRY, modular, well named, intuitive, extensible: a reviewer should rate it 9.5/10. No duplication with what we keep;
no concept introduced that an existing one already covers; every name says what the thing is.

## Architecture (Core's rules)

1. **Software, mathematics and constructions stay separate.**
   - Software: protocols are ordinary pure functions producing sequences of messages. Reuse the experimental protocol
     framework (`experimental/verity`, Core's `Rounds`); never add a second execution model. `Exchange` is legacy.
   - Mathematics: completeness, soundness, knowledge soundness, SHVZK and zero knowledge are separate, generic
     properties (`experimental/security/Definitions/Argument.lean`, `Goals.lean`).
   - Constructions: each protocol or transformation is its own construction with its own theorem stating which
     properties it preserves or establishes, and at what cost.
2. **Definitions are Mathlib-free where practical**; Mathlib and ArkLib are fine in proofs.
3. **Construction-specific error terms** (SHA-512 collisions, field sizes) live in the construction, never in a generic
   definition. Generic definitions take an arbitrary error bound.
4. **Efficiency of extractors and simulators stays abstract** (a predicate).
5. **Transformations work at their own level of abstraction.** There is no universal compiler interface. Generalize
   only what a proof already shows to be generic.

## Shared pieces (use these; do not redefine them)

- **A deviating party** (`experimental/security/Properties/Interaction.lean`): `Strategy`, `Protocol.deviate` (replace
  one party's rounds, keep everything else), `trial` (one run with every request answered), `view` (what one party
  observes), `accepts`, `Accepted`, `Implements` (a strategy that changes no history is the honest prover). Theorem
  `deviate_valid`: a deviation never makes Core reject the protocol, so soundness can't hold vacuously.
- **A model fixed before the adversary** (`Rounds.Model`): the adversary picks a program; the model fixes what it sends
  at each oracle and what it uses on each trial. Costs, oracle calls, hashed inputs and state are the model's report,
  never a free field of a statement.
- **One bound for finite experiments** (`experimental/security/Definitions/Finite.lean`): `atMost runs ε event`, and
  `uniform runs` (every run exactly once) so an empty or partial experiment can't satisfy a bound.
- **Generic properties** (`Definitions/Goals.lean`, `Definitions/Argument.lean`): state every property as an instance.
- **The oracle** is a parameter of the construction (`protocol : Oracle → …`) and part of each trial; privacy draws it
  with the prover's tape and lets the simulator output it (programmable oracle). PoUW is the worked example
  (`Properties/PoUW.lean`, `Proofs/Protocols/Exhaustion.lean`).

## Method: the pyramid

1. **Top layer first.** Write down only the most abstract statements: what the protocol is (as a construction over the
   experimental framework) and the theorems it should satisfy. Stop and get review before going lower.
2. **Recurse one layer down.** For each top-layer statement, find in the deployed tree the proof that supports it and
   the smallest set of lemmas that proof needs. Use the import graph (a script over `import` lines) and, for each file,
   which declarations are actually used; deployed files often import far more than they use.
3. **Hoist what is generic.** A lemma that never mentions the protocol (a coin bound, a code fact) moves to the generic
   layer (`Proofs/Core/Game/*`, `Veil/Code.lean`). Example: VEIL's inner proof imported three Flock phases only for
   three probability lemmas; they now live in `Core/Game/Coins.lean`.
4. **Bundle repeated parameter lists** into a structure plus a validity predicate (`Veil.PadCode`,
   `PadCode.Valid`): the same `(dom, nP, q, pos, hpos, hL, hδ)` was threaded through a dozen signatures.
5. **Preserve the mathematical argument.** Move proofs, don't rewrite them. Rewrite statements; keep bodies.

## Working fast (Lean must not be the bottleneck)

- **New modules, not edits to shared ones.** A new module that nothing imports builds in seconds. Editing a module the
  deployed tree depends on forces a rebuild of thousands of jobs (about 40 minutes on 4 cores). Stage the minimal
  hierarchy as new modules; switch the deployed tree over in one batched landing at the end.
- **Check one file:** `lake env lean -DwarningAsError=true <file>` from `security/Proofs` (needs its imports built), or
  `lake build <Module>` to build just its closure.
- **Never run two lake builds in one workspace**, and watch memory: two heavy Lean processes can be killed for lack of
  it. Use a separate package (a slice with its own `.lake`) for parallel iteration.
- **Mathlib and ArkLib come from caches**; do not rebuild them.

## Deliverable per layer

A short note listing: the modules added, each top-level definition and theorem with one line on what it says, what was
hoisted or bundled and from where, open gaps (statements without proofs yet), and build time.
