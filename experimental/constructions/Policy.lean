import constructions.Policy.Protocol
import constructions.Policy.Honest
import constructions.Policy.Sound

/-! # The inference-only policy check

The developer declares a circuit and its division into blocks. The verifier accepts where every
block is small and reads few bits that are neither its own nor registered inputs.

## (i) What is fixed before what

1. The verifier's limits (`Limits`): `gamma` gates a block, `num / den` fresh bits a gate.
2. The declaration, the prover's choice: the circuit, the inputs taken as registered, each gate's
   width, and the division into blocks (`Declared`, over Core's `CircuitDescription`).

The protocol is Core's graph `Rounds.policyCheck` at the test `policy read l` (`graph`): its input
is the declaration and the verifier takes the one turn. There is no coin and the prover has no
turn. `read`, how bits spell a declaration, is a parameter: the deployed spelling is the
refinement's.

## (ii) What acceptance establishes

Each line is about ONE execution, for any declared circuit and any `read`, with error 0.

* `accepted`: for any prover, an accepted run's declaration spells a declared circuit `c` with
  `check l c`. No assumption; the verifier is not the prover.
* `check_iff`: `check l c` holds exactly when `den` is positive and every block has at most `gamma`
  gates and `fresh * den ≤ num * gates`, `fresh` being the widths of its distinct sources outside
  the block, registered inputs excepted. No assumption.
* `within`, `policy_true`: `c` then satisfies Core's relation `Security.Within` and Core's
  executable `CircuitDescription.policy`, at `gamma` operations and `num * gamma / den` charged
  sources a block. Hypothesis: no gate's width is 0, decidable, which the check does not test.
* `Honest.lean`: accepted and rejected runs by evaluation.

Not established: that the machine computed the declared circuit, what its operations are, or that
a registered input holds a registered value.

## (iii) How Verity uses it

`core` is Core's `Security.policy` applied, with `policy_true` as its hypothesis `ok`. Its other
hypothesis `pinned`, Core's `Security.Registered`, is the first missing one, a `Prop` still to be
proved: registration fixes the table and the proof layer must show a run's inputs hold it.
`Rounds.period v declaration (policy read l) proof accounting` runs `graph read l v`, by definition.

One change from the deployed analysis: a gate counts as one of Core's operations whatever its
width, where the deployed analysis expands a gate of w bits into w one-bit gates. The bounds of
`check_iff` are the deployed ones (`Proofs.Constructions.Policy.Refines`). -/
