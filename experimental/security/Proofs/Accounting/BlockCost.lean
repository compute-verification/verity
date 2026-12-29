module

public import verity.circuits.Evaluation
public import security.Proofs.Accounting.Compute.Block
public import verity.protocols.policy.Inference

@[expose] public section

set_option autoImplicit false
namespace Verity.Learning
open CircuitDescription Complexity
variable {Op : Nat → Type} {Run T Out : Type} {m k a c r : Nat}
  (eval : ∀ {n}, Op n → (Fin n → Bool) → Bool)
  (E : Run → Prop) (θ : Run → T → Bool) (d : CircuitDescription Op)
variable {n : Nat} (reg : d.Gate → Bool) (blockOf : d.Gate → Fin n) (j : Fin n)

/-- A block sees its own operation results and the wires those operations use. -/
def Visible (g : d.Gate) :=
  g ∈ d.blockGates blockOf j ∨ ∃ t ∈ d.blockGates blockOf j, g ∈ d.sources t

/-- One decoder for every exposed value together. The block may be
    interleaved with other blocks. Registration is charged by source. -/
theorem local_cost_at (x : Run → d.Trace) (name : d.Gate → T)
    (registered : ∀ w, E w → ∀ g, d.computed g = false → reg g = true → x w g = θ w (name g))
    (ops : (d.blockGates blockOf j).length ≤ c) (limit : (d.chargedSources reg blockOf j).length ≤ k)
    (read : Out → d.Gate) (seen : ∀ i, Visible d blockOf j (read i)) :
    θ ⟶[eval, E, c, k] (fun w => d.evaluate eval (x w) ∘ read) := by
  let L := d.chargedSources reg blockOf j
  let code (w : Run) (i : Fin k) := if h : i.val < L.length then
    d.evaluate eval (x w) L[i.val] else false
  let feed (g : d.Gate) : T ⊕ Fin k :=
    if h : g ∈ L then .inr ⟨L.idxOf g,Nat.lt_of_lt_of_le (List.idxOf_lt_length_of_mem h) limit⟩
    else .inl (name g)
  classical
  let S := fun g => g ∈ d.blockGates blockOf j
  have work : d.work S (fun g => if d.computed g then 1 else 0) ≤ c := by
    rw [Accounting.units,List.filter_filter]
    apply Nat.le_trans _ ops
    apply Nat.le_of_eq
    apply congrArg List.length
    unfold blockGates
    apply congrArg (fun f => (List.finRange d.size).filter f)
    funext g
    by_cases same : blockOf g = j <;> cases h : d.computed g <;>
      simp [S,mem_blockGates,same,h]
  apply relax eval E _ work (Nat.le_refl _)
  refine ⟨code,Accounting.producers d S eval x E (joint θ code) feed ?_ _ ?_⟩
  · intro g cross w hw
    rcases cross with ⟨inside,raw⟩ | ⟨inside,t,ht,used⟩
    · exact absurd ((d.mem_blockGates blockOf j g).mp inside).1 (by simp [raw])
    change Sum.elim (θ w) (code w) (feed g) = _
    by_cases hit : g ∈ L
    · have lt := List.idxOf_lt_length_of_mem hit
      simp [feed,hit,code,lt,List.getElem_idxOf lt]
    · have usedOp := (d.mem_blockGates blockOf j t).mp ht
      have basic : d.computed g = false ∧ reg g = true := by
        have excluded := mt (d.mem_chargedSources reg blockOf j g).mpr hit
        cases flag : d.computed g with
        | false =>
          cases rflag : reg g with
          | true => exact ⟨rfl,rfl⟩
          | false => exact (excluded ⟨⟨t,usedOp,used⟩,by simp [flag,rflag]⟩).elim
        | true =>
          have ne : blockOf g ≠ j := fun e => inside ((d.mem_blockGates blockOf j g).mpr ⟨flag,e⟩)
          exact (excluded ⟨⟨t,usedOp,used⟩,by simp [flag,ne]⟩).elim
      rw [evaluate_input d eval _ g basic.1,registered w hw g basic.1 basic.2]
      simp [feed,hit]
  · intro i _
    refine ⟨read i,?_,fun _ _ => rfl⟩
    by_cases h : S (read i)
    · exact .inl h
    · exact .inr (.inr ⟨h,(seen i).resolve_left h⟩)

theorem local_cost (x : Run → d.Trace) (name : d.Gate → T)
    (registered : ∀ w, E w → ∀ g, d.computed g = false → reg g = true → x w g = θ w (name g))
    (ok : d.policy reg blockOf c k = true)
    (read : Out → d.Gate) (seen : ∀ i, Visible d blockOf j (read i)) :
    θ ⟶[eval, E, c, k] (fun w => d.evaluate eval (x w) ∘ read) := by
  obtain ⟨ops,limit⟩ := (d.policy_iff reg blockOf c k).mp ok j
  exact local_cost_at eval E θ d reg blockOf j x name registered ops limit read seen

end Verity.Learning
