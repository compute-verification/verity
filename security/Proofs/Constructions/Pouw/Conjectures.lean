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

/-- `JointHard` over every choice of activations: the prover picks them after the salt, so the conjecture Pearl+ needs
holds whatever function of the salt they are. -/
def JointHardAdaptive {Act : Type} (eval : ∀ {n}, Op n → (Fin n → Bool) → Bool) (E : Salt → Prop)
    (given : (Salt → Act) → Salt → Wire → Bool) (solution : (Salt → Act) → Salt → Bit → Bool)
    (problems : List Problem) (outputs : Problem → Bit → Prop) (work : List Problem → ℕ) (advice : ℕ) : Prop :=
  ∀ act : Salt → Act, JointHard eval E (given act) (solution act) problems outputs work advice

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
