import constructions.Policy.Protocol
import security.Proofs.Protocols.Policy
import security.Proofs.Protocols.Strategy

/-! What an accepted run of the policy check establishes, for any prover. ONE execution, no coin,
    error 0, no assumption. -/
set_option autoImplicit false
namespace Constructions.Policy
open Verity Rounds Rounds.Execution
variable {Op : Nat → Type} {l : Params} {c : Declared Op}

/-- The check decides the limits: a positive denominator, and for every block the two bounds. -/
theorem accepts_iff : accepts l c = true ↔ 0 < l.den ∧
    ∀ j, c.size j ≤ l.gamma ∧ c.fresh j * l.den ≤ l.num * c.size j := by
  simp [accepts]

private theorem length_le_sum {G : Type} (w : G → Nat) : ∀ xs : List G, (∀ g ∈ xs, 1 ≤ w g) →
    xs.length ≤ (xs.map w).sum
  | [], _ => Nat.le_refl _
  | g :: xs, h => by
    have := length_le_sum w xs fun x m => h x (List.mem_cons_of_mem _ m)
    have := h g List.mem_cons_self
    simp only [List.length_cons, List.map_cons, List.sum_cons]
    omega

/-- **Core's executable policy holds of an accepted declaration**, where no gate's cost or width is 0: a
    block has at most `gamma` gates and at most `num * gamma / den` charged sources. This is the
    hypothesis `ok` of Core's `Security.policy`. -/
theorem policy_true (ok : accepts l c = true) (charged : ∀ g, 1 ≤ c.cost g) (wide : ∀ g, 1 ≤ c.width g) :
    c.circuit.policy c.registered c.blockOf l.gamma (l.num * l.gamma / l.den) = true := by
  obtain ⟨pos, all⟩ := accepts_iff.mp ok
  have size : ∀ j, (c.gates j).length ≤ l.gamma := fun j =>
    Nat.le_trans (length_le_sum c.cost _ fun g _ => charged g) (all j).1
  refine (c.circuit.policy_iff ..).mpr fun j => ⟨size j, ?_⟩
  refine Nat.le_trans (length_le_sum c.width _ fun g _ => wide g) ((Nat.le_div_iff_mul_le pos).mpr ?_)
  exact Nat.le_trans (all j).2 (Nat.mul_le_mul_left _ (all j).1)

/-- **The relation**: an accepted declaration, under the same two hypotheses, satisfies Core's
    `Security.Within` at its declared division. -/
theorem within (ok : accepts l c = true) (charged : ∀ g, 1 ≤ c.cost g) (wide : ∀ g, 1 ≤ c.width g) :
    Security.Within c.circuit (fun g => c.registered g = true) c.blockOf l.gamma (l.num * l.gamma / l.den) :=
  Properties.policy _ _ _ _ _ (policy_true ok charged wide)

variable {I : Inputs}

/-- **What an accepted execution establishes, for any prover.** The declaration spells a declared
    circuit that passes the check at the verifier's limits. -/
theorem accepted (σ : Strategy) {read : Message → Option (Declared Op)} {prover v : Party}
    (hv : v ≠ prover) {input : Nat → Provider I Id} {d : Message}
    (yes : ((σ.play prover input (graph read l v) fun _ => some d).run []).1 () = some [true]) :
    ∃ c, read d = some c ∧ accepts l c = true := by
  have hvb : (v == prover) = false := beq_eq_false_iff_ne.mpr hv
  have ran : ((σ.play prover input (graph read l v) fun _ => some d).run []).1 () =
      some [policy read l d] := by
    simp [Strategy.play, graph, policyCheck, interactFlow, Dataflow.foldM, Strategy.record, Action.test,
      Action.respond, PrivateInput.respond, hvb, StateT.run, bind, StateT.bind, pure, StateT.pure]
  rw [ran] at yes
  have pass : policy read l d = true := by simpa using yes
  exact (Option.any_eq_true ..).mp pass |>.imp fun _ h => h

/-- **Core's `Security.policy` at an accepted declaration.** Where the registered inputs hold their
    registered values (`pinned`), each source a block reads is its own, one of at most
    `num * gamma / den` charged ones, or an input that holds its registered value. -/
theorem core {X V : Type} {θ : X → V} {ref : c.circuit.Gate → Option X} {values : c.circuit.Gate → V}
    (ok : accepts l c = true) (charged : ∀ g, 1 ≤ c.cost g) (wide : ∀ g, 1 ≤ c.width g) (names : ∀ g, c.registered g = (ref g).isSome)
    (pinned : Security.Registered θ ref values) (j : Fin c.blocks) :
    (c.gates j).length ≤ l.gamma ∧
    ∃ charged : List c.circuit.Gate, charged.Nodup ∧ charged.length ≤ l.num * l.gamma / l.den ∧
      ∀ h ∈ c.gates j, ∀ g ∈ c.circuit.sources h, g ∈ c.gates j ∨ g ∈ charged ∨
        (c.circuit.computed g = false ∧ ∃ i, ref g = some i ∧ values g = θ i) :=
  Security.policy c.blockOf pinned ((funext names : c.registered = _) ▸ policy_true ok charged wide) j

end Constructions.Policy
