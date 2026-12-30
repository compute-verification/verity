module

public import security.Properties.Policy
public import verity.protocols.policy.Inference
public import security.Proofs.Protocols.Registration

/-! The policy constrains D. Every external source is either charged once
    to this block or is a primary input with the registered value. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Security
variable {Op : Nat → Type} {V : Type} {n c k : Nat} {D : CircuitDescription Op}

theorem policy {I : Type} {θ : I → V} {ref : D.Gate → Option I} {values : D.Gate → V}
    (blockOf : D.Gate → Fin n) (pinned : Registered θ ref values)
    (ok : D.policy (fun g => (ref g).isSome) blockOf c k = true) (j : Fin n) :
    (D.blockGates blockOf j).length ≤ c ∧
    ∃ charged : List D.Gate, charged.Nodup ∧ charged.length ≤ k ∧
      ∀ h ∈ D.blockGates blockOf j, ∀ g ∈ D.sources h,
        g ∈ D.blockGates blockOf j ∨ g ∈ charged ∨
        (D.computed g = false ∧ ∃ i, ref g = some i ∧ values g = θ i) := by
  have bound := (D.policy_iff ..).mp ok j
  refine ⟨bound.1,_,D.chargedSources_nodup ..,bound.2,?_⟩
  intro h mem g source
  rw [D.mem_blockGates] at mem ⊢
  rw [D.mem_chargedSources]
  cases op : D.computed g with
  | true =>
    by_cases same : blockOf g = j
    · exact .inl ⟨rfl,same⟩
    · exact .inr (.inl ⟨⟨h,mem,source⟩,by simp [same]⟩)
  | false =>
    cases e : ref g with
    | none => exact .inr (.inl ⟨⟨h,mem,source⟩,rfl⟩)
    | some i => exact .inr (.inr ⟨rfl,i,rfl,pinned g i e⟩)

end Verity.Security

namespace Verity.Properties
theorem policy {Op : Nat → Type} {n : Nat} (D : CircuitDescription Op)
    (reg : D.Gate → Bool) (blockOf : D.Gate → Fin n) (c k : Nat) : Policy D reg blockOf c k := by
  intro ok j
  let ref := fun g => if reg g then some () else none
  have pin : Security.Registered (fun _ : Unit => ()) ref (fun _ => ()) := fun _ _ _ => rfl
  have eq : (fun g => (ref g).isSome) = reg := by funext g; dsimp [ref]; cases reg g <;> rfl
  obtain ⟨size,charged,nd,bound,uses⟩ := Security.policy blockOf pin (eq.symm ▸ ok) j
  refine ⟨size,charged,nd,bound,?_⟩
  intro h hh g hg
  rcases uses h ((D.mem_blockGates ..).mpr hh) g hg with inside | paid | ⟨input,i,id,_⟩
  · exact .inl ((D.mem_blockGates ..).mp inside)
  · exact .inr (.inl paid)
  · exact .inr (.inr ⟨input,by simpa [ref] using id⟩)
end Verity.Properties
