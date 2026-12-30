module

public import security.Proofs.Protocols.Online
public import security.Proofs.Protocols.Stopping

/-! Why the three exact conditions live on the composition. Each example
    is a one-bit interface with two choices on either side. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Verity.Examples.Preservation
open Security Rounds Rounds.Recursion

/-- Even one failing cross-pair rules out a conjunction of separate
    necessary and sufficient tests. -/
private theorem crossing (good : Bool → Bool → Prop) {a b c d : Bool}
    (left : good a b) (right : good c d) (bad : ¬ good a d) :
    ¬ ∃ f g : Bool → Prop, ∀ i j, good i j ↔ f i ∧ g j := by
  rintro ⟨f,g,iff⟩
  exact bad ((iff a d).mpr ⟨((iff a b).mp left).1,((iff c d).mp right).2⟩)

/-- A valid statement can be either bit. The honest sender always
    produces i. The outer verifier succeeds only on j. -/
theorem completeness :
    ¬ ∃ f g : Bool → Prop, ∀ i j : Bool, (i == j) = true ↔ f i ∧ g j :=
  crossing (fun i j => (i == j) = true) (a := false) (b := false)
    (c := true) (d := true) rfl rfl (by decide)

def commit (reveal m : Bool) := reveal && m

/-- On a false instance send m, then receive the uniform challenge c.
    In either protocol every fixed message wins exactly once. -/
def inner (sensitive m c : Bool) := if sensitive then m == c else c

def score (check : Bool → Bool → Bool) (m : Bool) :=
  [false,true].countP (check m)

theorem half (sensitive m : Bool) : score (inner sensitive) m = 1 := by
  cases sensitive <;> cases m <;> rfl

/-- A perfect outer check. An opening can even be found by enumerating
    the two bits after seeing c. The prover sends d before seeing c. -/
def outer (sensitive reveal d c : Bool) :=
  [false,true].any fun m => commit reveal m == d && inner sensitive m c

theorem perfect_relation (sensitive reveal d c : Bool) :
    outer sensitive reveal d c = true ↔
    ∃ m, commit reveal m = d ∧ inner sensitive m c = true := by
  simp [outer]

theorem loss (sensitive reveal : Bool) :
    Preserves (score (inner sensitive)) (score (outer sensitive reveal)) 0 ↔
      sensitive = false ∨ reveal = true := by
  simp only [Preserves,half,Nat.add_zero,Bool.forall_bool]
  cases sensitive <;> cases reveal <;> simp [score,outer,inner,commit] <;> try omega
  exact ⟨1,by decide⟩

/-- The same outer proof checks the exact relation in all four cases. -/
theorem soundness :
    ¬ ∃ f g : Bool → Prop, ∀ i c, Preserves (score (inner i)) (score (outer i c)) 0 ↔
      f i ∧ g c := by
  apply crossing _ (a := true) (b := true) (c := false) (d := false)
  all_goals simp [loss]

/-- On true instances the supported secret x determines the response
    only in the sensitive protocol. The verifier sees just its commitment. -/
def view (sensitive reveal : Bool) (_ : Unit) (x : Bool) :=
  [commit reveal (sensitive && x)]

def hidden (sensitive reveal : Bool) :=
  Private (Dist := List) (view sensitive reveal) (fun _ => True)
    (fun _ => True) (Close (fun _ => True) 0)

theorem hidden_iff (i c : Bool) : hidden i c ↔ i = false ∨ c = false := by
  constructor
  · intro zk
    have same := ((Leakage.private_iff_common false trivial).mp zk).1 () true trivial false trivial
    cases i <;> cases c <;> simp [view,commit] at same ⊢
  · rintro (rfl | rfl) u <;> refine ⟨[false],trivial,fun x _ => ?_⟩ <;>
      apply Leakage.exact_iff_perm.mpr <;> simp [view,commit]

theorem privacy :
    ¬ ∃ f g : Bool → Prop, ∀ i c, hidden i c ↔ f i ∧ g c := by
  apply crossing _ (a := true) (b := false) (c := false) (d := true)
  all_goals simp [hidden_iff]

/-- These sufficient conditions cannot both hold unconditionally at a
    reachable slot with two different messages. -/
theorem hiding_or_binding {C : Commit} {k : Nat} {r : Message} {rs : List Message}
    {x y : Message} (draw : r ∈ rs)
    (binding : Commitment.Binding (fun d m => ∃ b, C k m b = d))
    (hidden : (rs.map (C k x)).Perm (rs.map (C k y))) : x = y := by
  obtain ⟨s,_,eq⟩ := List.mem_map.mp (hidden.mem_iff.mp (List.mem_map_of_mem draw))
  exact binding _ _ _ ⟨r,rfl⟩ ⟨s,eq⟩

/-- Two strategies can have equal score while winning on disjoint tapes.
    Preserving a numerical bound costs less than same-run implication. -/
theorem different_tapes :
    Preserves (fun _ : Unit => score (inner true) false)
      (fun _ : Unit => score (inner true) true) 0 ∧
    ¬ Transfers [false,true] 0 (fun c => inner true true c = true)
      (fun c => inner true false c = true) := by
  constructor
  · exact Preserves.of_comparison (fun _ => ⟨(),by simp [half]⟩)
  · unfold Transfers
    rw [hits.count _ (fun c => c) (by intro c; cases c <;> decide)]
    decide

/-- Fixing the hidden tape is too strong for a necessary ZK test.
    The public prefix is constant. Every conditional law given the
    prefix is uniform even though each fixed tape separates the secrets. -/
theorem hidden_tape :
    let final := fun x : Bool => [false,true].map (fun r => x ^^ r)
    Leakage.Conditional (fun _ => True) final (fun _ => ()) ∧
    ∀ r : Bool, (false ^^ r) ≠ (true ^^ r) := by
  intro final
  have inv : Leakage.Invariant (fun _ => True) final := by
    intro x _ y _
    cases x <;> cases y <;> first | exact List.Perm.refl _ | exact List.Perm.swap _ _ _
  exact ⟨((Leakage.invariant_iff_conditional _).mp inv).2,by decide⟩

namespace Batch
open Rounds.Recursion.Slots

private abbrev Requests : Inputs := fun _ => Option
private abbrev Slot := Normalized.Slot Requests "P" "V"
private def supply : Supply Requests := fun _ {_ _} req => req
private def reply (b : Option Bool) : Slot :=
  .reply 1 b (fun _ => true) (fun v _ => some [v])
private def ask : Slot := .challenge (some [],1) (fun _ => true)

/-- No reply in this pending batch gets delivered. Even a test allowing
    no hiding assumptions succeeds. -/
theorem discarded (b : Bool) :
    Covered (fun _ _ _ => False) supply (fun _ => none)
      [reply (some b),reply none,ask] 0 0 [] := by
  intro m eq
  change some [b] = some m at eq
  cases eq
  exact ⟨fun visible => False.elim (visible rfl),fun _ missing => by contradiction⟩

/-- Removing the failed reply delivers the batch before the refusal. -/
theorem refused (b : Bool) :
    ¬ Covered (fun _ _ _ => False) supply (fun _ => none)
      [reply (some b),ask] 0 0 [] := by
  intro cover
  exact (cover [b] rfl).1 (by change (some 0 : Option Nat) ≠ some 1; decide)

end Batch
end Verity.Examples.Preservation
