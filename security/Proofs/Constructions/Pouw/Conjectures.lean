import Proofs.Constructions.Pouw.Forced
import security.Definitions.Complexity
import security.Definitions.Correspondence

/-!
# PoUW, the two conjectures: stated, not proved

`forced` says the values behind the ticket solve the problems. Two statements about the prover's actual computation are
needed beyond it, and neither is a theorem:

* `JointHard`: the problems one salt family poses are jointly expensive;
* `CommitmentMaterialized`: the values behind the ticket are values of the prover's computation before the sample.

Both are stated over a family of runs `E` with one circuit, or one source gate, for the whole family, as Core's `fits` and
`Matches` are. That is the restriction to one topology across salts: where the prover's circuit varies with the salt, no
one circuit or gate serves `E`, and both statements must be re-posed over a distribution of circuits.
-/

set_option autoImplicit false

namespace Verity.Constructions.Pouw

variable {Op : ℕ → Type} {Salt Wire Bit : Type}

/-- **(a) The joint complexity conjecture.** Fix the declared operands and, for each salt, the activations the prover
chooses after it; `given σ` is their bits and the salt's, free to the circuit. `solution σ` is the bits of every problem's
outputs at salt `σ`, `outputs g` the bits of problem `g`'s, and `work G` the price of the problems `G`. For every set `G`
of the problems and every budget below `work G`, no one circuit with that many computed gates, and `advice` extra bits a
run, gives the outputs of `G` from the given bits on every salt of `E`. The problems of `G` share inputs and noise
(`Problem.Linked`); `work` is of the set, not a sum fixed here. -/
def JointHard (eval : ∀ {n}, Op n → (Fin n → Bool) → Bool) (E : Salt → Prop) (given : Salt → Wire → Bool)
    (solution : Salt → Bit → Bool) (problems : List Problem) (outputs : Problem → Bit → Prop)
    (work : List Problem → ℕ) (advice : ℕ) : Prop :=
  ∀ G : List Problem, G.Sublist problems → ∀ c < work G,
    given ↛[eval, E, c, advice] fun σ (b : { b : Bit // ∃ g ∈ G, outputs g b }) => solution σ b.1

/-- **What the prover fixes with the ticket**, so after the salt: the passes it retains, each call's shape and record
(real rows, kept width, the rows it declares excluded and the rows it gives up), which together are the problems and
their tickets, and `values`, every activation row and committed word. Where the declaration carries no window record at
version 2, `values` holds the fixed operands' rows too. -/
structure Choice (Values : Type) where
  problems : List Problem
  values : Values

/-- **`JointHard` over what the prover still chooses.** `choose` is any function of the salt into the choices the check
admits (`admitted`), degenerate ones included: zero rows, which carry no credit; repeated or low-rank activations, which
the check admits, comparing no two rows or calls; and activations picked for their noise, an activation row's seed hashing
the row's own digest. `G σ` is any set of the problems chosen at `σ`. No one circuit below the least `work` of `G σ` over
the family gives the outputs of `G σ` on every salt of `E`. `work` reads the choice: on repeated rows it is not the sum of
the problems' multiply-accumulates, and the conjecture is false of any `work` that is. The salt buys that a fixed
operand's noise, seeded by the salt and the operand's root, is not computed before the salt; it buys nothing against
repetition. -/
def JointHardAdaptive {Values : Type} (eval : ∀ {n}, Op n → (Fin n → Bool) → Bool) (E : Salt → Prop)
    (admitted : Salt → Choice Values → Prop) (given : (Salt → Choice Values) → Salt → Wire → Bool)
    (solution : (Salt → Choice Values) → Salt → Bit → Bool) (outputs : Problem → Bit → Bool)
    (work : Choice Values → List Problem → ℕ) (advice : ℕ) : Prop :=
  ∀ choose : Salt → Choice Values, (∀ σ, E σ → admitted σ (choose σ)) →
    ∀ G : Salt → List Problem, (∀ σ, (G σ).Sublist (choose σ).problems) →
      ∀ c, (∀ σ, E σ → c < work (choose σ) (G σ)) →
        given choose ↛[eval, E, c, advice] fun σ (b : Bit) => (G σ).any (outputs · b) && solution choose σ b

/-- **(b) The commitment assumption, as Pearl+ requires it.** `E` is one prover's runs, `τ` their actual traces, `before`
the gates computed before the ticket is sent, and `leaf w` the bits behind the ticket in run `w`: the activation rows, the
fixed operands' rows and the words of **every** problem, sampled or not. Each such bit is the value of one gate computed
before the ticket, the same gate in every run of `E`. No hash gate is asked for: the statement is that a program which
sends a root, and then opens whichever leaves the sample names, already held every leaf on a wire. -/
def CommitmentMaterialized {Run Gate : Type} (E : Run → Prop) (τ : Run → Gate → Bool) (before : Gate → Prop)
    (leaf : Run → Bit → Bool) (committed : Bit → Prop) : Prop :=
  Verity.Matches E τ leaf before committed

/-- (b) for a class of provers: every prover of the class that opens its ticket holds the leaves. `Opens P` is that its
runs open, to the ticket's roots, each committed bit on some sample; what it must be in probability is Core's to fix. -/
def CommitmentAssumption {Prover Run Gate : Type} (E : Prover → Run → Prop) (τ : Prover → Run → Gate → Bool)
    (before : Prover → Gate → Prop) (leaf : Prover → Run → Bit → Bool) (committed : Prover → Bit → Prop)
    (Opens : Prover → Prop) : Prop :=
  ∀ P, Opens P → CommitmentMaterialized (E P) (τ P) (before P) (leaf P) (committed P)

end Verity.Constructions.Pouw
