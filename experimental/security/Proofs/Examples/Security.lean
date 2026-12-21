import security.Proofs.Accounting.Enforced
import security.Proofs.Protocols.Policy
import security.Proofs.Composition
import evidence.Examples.Matrix.Sampling

/-! A four-tile period. One declaration supplies every operand, result and
    registered byte. The physical relation must concern that declaration.
    The arithmetic error is derived from the actual verifier and sampler. -/
set_option autoImplicit false
namespace Verity.Matrix
open Security Accounting
variable {H C : Type}

def products (d : Declaration) :=
  ∀ i, recover d (result i) =
    Pearl.dot (recover d (source i 0),recover d (source i 1))
      (recover d (source i 2),recover d (source i 3))

/-- Each history has four possible continuations. The subsequent conversation
    and the actual computation may change with the sample. A physical failure
    can be correlated with a missed incorrect tile. Count both on all trials. -/
theorem products_sound (child : Child) (proof : proves child) (histories : List H)
    (data : Store.Data) (send : H → Send child) (salt : H → Bits 8)
    (later : H → Fin 4 → Later child)
    (actual : H × Fin 4 → C) (link : C → Declaration → Prop)
    (hardware prohibited : C → Prop) (feasible : ∀ w, hardware (actual w))
    (exclude : ∀ c, hardware c →
      enforced (fun x d => link x d ∧ Registered (registeredValues data) registeredAt (recover d) ∧
        policy 4 2 = true ∧ products d) c → ¬prohibited c)
    (δ : Nat) :
    let runs := histories.flatMap fun h => (List.finRange 4).map (Prod.mk h)
    let one := fun w : H × Fin 4 => (system child).verify (register data,())
      (trial child (send w.1) (salt w.1) w.2 (later w.1 w.2)) = true
    let d := fun w : H × Fin 4 => fixed child (send w.1) (salt w.1)
    hits runs (fun w => one w ∧ ¬link (actual w) (d w)) ≤ δ →
    Sound one actual prohibited (fun event => hits runs event ≤ histories.length * 2 + δ) := by
  intro runs one d physical
  apply compose runs one actual d _ hardware prohibited feasible _ exclude
  have sample := two_of_four child proof histories (fun _ => register data) send salt later
  refine Nat.le_trans (hits.split runs ?_) (Nat.add_le_add sample physical)
  intro w h
  by_cases bad : ∃ i, M (d w) i
  · exact .inl ⟨h.1,bad⟩
  refine .inr ⟨h.1,fun measured => h.2 ?_⟩
  have checks := checked child proof (register data)
    (trial child (send w.1) (salt w.1) w.2 (later w.1 w.2)) h.1
  rw [derived] at checks
  exact ⟨measured,values_agree checks.1,(Bool.and_eq_true_iff.mp checks.2.1).2,
    fun i => product (fun broken => bad ⟨i,broken⟩)⟩

/-- One exceptional event for all four tiles and both forms of the product.
    The source hypothesis is independent of the arithmetic check. Distinctness
    or a work bound must be justified on the surviving family itself. -/
theorem matched_products (child : Child) (proof : proves child) (histories : List H)
    (reg : H → Registration) (send : H → Send child) (salt : H → Bits 8)
    (later : H → Fin 4 → Later child) (observed : H × Fin 4 → Prop) (δ : Nat) :
    let runs := histories.flatMap fun h => (List.finRange 4).map (Prod.mk h)
    let one := fun w : H × Fin 4 => (system child).verify (reg w.1,())
      (trial child (send w.1) (salt w.1) w.2 (later w.1 w.2)) = true
    let d := fun w : H × Fin 4 => fixed child (send w.1) (salt w.1)
    hits runs (fun w => one w ∧ ¬observed w) ≤ δ →
    let E := fun w => one w ∧ observed w ∧ ∀ t, ¬M (d w) t
    hits runs (fun w => one w ∧ ¬E w) ≤ histories.length * 2 + δ ∧
      ∀ {G : Type} (τ : H × Fin 4 → G → Bool) (S : G → Prop) (formed : Bool),
        PoUW.Matches (fun w => one w ∧ observed w) τ (fun w => declaredBit (d w) ∘ productPosition formed) S (fun _ => True) →
        PoUW.Matches E τ (fun w => productBit formed (d w)) S (fun _ => True) := by
  intro runs one d miss E
  constructor
  · have sample := two_of_four child proof histories reg send salt later
    refine Nat.le_trans (hits.split runs ?_) (Nat.add_le_add sample miss)
    intro w h
    by_cases bad : ∃ i, M (d w) i
    · exact .inl ⟨h.1,bad⟩
    exact .inr ⟨h.1,fun obs => h.2 ⟨h.1,obs,fun i hi => bad ⟨i,hi⟩⟩⟩
  · intro G τ S formed seen
    apply match_products formed (d := d) (keep := fun _ => True)
    · intro i _
      obtain ⟨g,hg,eq⟩ := seen i trivial
      exact ⟨g,hg,fun w hw => eq w ⟨hw.1,hw.2.1⟩⟩
    · exact fun t _ w hw => hw.2.2 t

end Verity.Matrix
