module

public import constructions.Policy.Protocol
public import constructions.Policy.Honest
public import constructions.Policy.Sound

/-! # The inference-only policy check

The prover declares a circuit and its division into blocks. The verifier accepts where every block is
small and reads few bits that are neither its own nor registered inputs. The graph is Core's
`Rounds.policyCheck` at the test `policy read l` (`graph`): one turn, the verifier's.

In Core's design. Computation: none: this is a test of a declared circuit's division into blocks. Construction:
none: the prover has no turn, and there is no y and no T. Response: the declaration itself. Handoff: not
applicable: `core` supplies the conclusion of Core's `Security.policy`, given `pinned`. Program form: plain
Lean functions called from the graph's rounds; none is in Core's Dataflow yet, and the declared circuit is
Core's `CircuitDescription`.

## (i) What the prover has to solve

Fixed before each challenge: there is no challenge, and the prover has no turn.
* Before the declaration, which is the graph's input: the verifier's limits (`Params`), `gamma` operations a
  block and `num / den` fresh bits for each, and how bits spell a declaration (`read`), Lean parameters
  no message carries.

Still the prover's choice:
* The whole declaration (`Declared`): the circuit, the inputs taken as registered, each gate's width
  and the division into blocks. What a gate is charged (`cost`) is a parameter of the reading: one a
  gate, or its width.

## (ii) What acceptance establishes

* `accepted`. ONE execution, any prover. No assumption. The declaration spells a declared circuit `c`
  with `accepts l c`. Error 0.
* `accepts_iff`, the headline. ONE declared circuit, no assumption: `accepts l c` holds exactly when `den`
  is positive and every block has `size ≤ gamma` and `fresh * den ≤ num * size`. `size` is the sum of
  its gates' costs, `fresh` the sum of the widths of its distinct sources outside the block,
  registered inputs excepted.
* `policy_true`, `within`. ONE declared circuit: it satisfies Core's `CircuitDescription.policy` and
  `Security.Within`, at `gamma` operations and `num * gamma / den` charged sources a block.
  Hypotheses on the declaration, decidable, which the check does not test: no gate's cost is 0 and no
  gate's width is 0.

* `satisfiable` (`Satisfiable.lean`): the hypotheses of `core` hold together.

Not established:
* That the machine computed the declared circuit, what its operations are, or that a registered input
  holds its registered value.

## (iii) How Verity uses it

`core` is Core's `Security.policy` applied, with `policy_true` as its hypothesis `ok`. First missing
hypothesis: `pinned`, Core's `Security.Registered`, a `Prop` still to be proved. Registration fixes the
table, and the proof layer must show that a run's inputs hold it. `Rounds.period` runs `graph read l v`
when its policy is `policy read l`, by definition.

The deployed check (`security/Proofs/Constructions/Policy/Refines.lean`):
* `refines_iff`. On a case in its form that carries the auditor's limits, it accepts exactly when `accepts` does on
  the registered circuit the case declares, at cost one a gate.
* At cost its width a gate, `size` is the block's size with each gate expanded into one-bit gates.
  That the expanded circuit satisfies `Security.Within` needs the expansion, which is not Core's.

Parameter point: none in the library. `gamma` is in operations a block, `num / den` in bits an
operation.

Do not conclude: that a small block does inference. The check limits sizes and fresh bits, and reads
no meaning. -/

@[expose] public section
