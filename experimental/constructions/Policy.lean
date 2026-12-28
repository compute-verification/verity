import constructions.Policy.Protocol
import constructions.Policy.Honest
import constructions.Policy.Sound

/-! # The inference-only policy check

The developer declares a circuit and its division into blocks. The verifier accepts where every
block is small and reads few bits that are neither its own nor registered inputs.

## (i) What is fixed before what

1. The verifier's limits (`Limits`): `gamma` gates a block, `num / den` fresh bits a gate.
2. The declaration, the prover's choice: the circuit, the inputs taken as registered, the width of
   each gate's value, and the division into blocks (`Declared`, over Core's `CircuitDescription`).

The protocol is Core's graph `Rounds.policyCheck` at the test `policy read l` (`graph`): the
declaration is its input and the verifier takes the one turn. There is no coin and the prover has
no turn, so after the declaration it chooses nothing. `read`, how bits spell a declaration, is a
parameter; the deployed spelling is the refinement's.

## (ii) What acceptance establishes

Each line is about ONE execution, with error 0 and no assumption beyond the hypotheses named.

* `accepted`: for any prover, an accepted run's declaration spells a declared circuit `c` with
  `check l c`. Hypothesis: the verifier is not the prover.
* `check_iff`: `check l c` holds exactly when `den` is positive and every block has at most `gamma`
  gates and `fresh * den ≤ num * gates`, `fresh` being the widths of its distinct sources outside
  the block, registered inputs excepted.
* `within`, `policy_true`: `c` then satisfies Core's relation `Security.Within`, and Core's
  executable `CircuitDescription.policy`, at `gamma` operations and `num * gamma / den` charged
  sources a block. Hypothesis: no gate's width is 0, decidable, which the check does not test.
* `Honest.lean`: accepted and rejected runs by evaluation, on a chain of four gates.

For any declared circuit and any `read`: nothing is fixed to an example. The limits are the
verifier's and do not depend on the declaration.

Not established: that the machine computed the declared circuit, what its operations are (the
check reads gates, wires and widths alone), or that a registered input holds a registered value.

## (iii) How Verity uses it

* `core` is Core's `Security.policy` applied: its hypothesis `ok` is `policy_true`. Its other
  hypothesis `pinned`, Core's `Security.Registered`, is the first missing one: registration fixes
  the table (`Constructions.Registration.registeredAtSetup`), and that a run's inputs hold its
  entries is the proof layer's, a `Prop` still to be proved.
* `Rounds.period v declaration (policy read l) proof accounting` runs `graph read l v` beside the
  proof and the accounting, by definition.

## The change from the deployed check

One: a gate here counts as one of Core's operations whatever its width. The deployed analysis
instead expands a gate of w bits into w one-bit gates, which gives `gamma * width` operations a
block. The refinement (`Proofs.Constructions.Policy.Refines`) ties the deployed check to `check`
at the declared word-level circuit; the bounds `check_iff` states are the deployed ones. -/
