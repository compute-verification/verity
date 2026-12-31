module

public import verity.circuits.Evaluation
public import security.Proofs.Accounting.Compute.Conditional
public import security.Proofs.Accounting.Producers

@[expose] public section

namespace Verity.Accounting
open Replay
variable {W Pos : Type} {Op : Nat → Type} (C : CircuitDescription Op)

/-- All credited bits have fixed, distinguishable sources inside the selected block.
    The same substitutions save one Boolean operation per bit locally
    and witness a conditional complexity bound for the whole output.
    The association to actual gates is a hypothesis on the full family E. -/
theorem compute (S : C.Gate → Prop) (opsOnly : ∀ g, S g → C.computed g = true)
    (eval : ∀ {n}, Op n → Bits n → Bool) (x : W → C.Trace)
    (E : W → Prop) (v : W → Pos → Bool) (credit : List Pos)
    (supply : Matches E (fun w => C.evaluate eval (x w)) v S (· ∈ credit))
    (distinct : DistinctOn E v credit) :
    let τ := fun w => C.evaluate eval (x w)
    (∃ r : List (C.Gate × Pos), r.map Prod.snd = credit ∧
      (∀ z ∈ r, S z.1) ∧
      C.work S (fun g => if (r.lookup g).isNone then 1 else 0) + credit.length ≤
        C.work S (fun _ => 1) ∧
      ∀ w, E w → run C eval r (inputs C (τ w)) (v w) = τ w) ∧
    (available C τ v credit) ⟶[eval, E, (C.computedGates.length - credit.length)] (fun w => τ w ∘ C.output) := by
  classical
  intro τ
  let ops := (List.finRange C.size).filter fun g => decide (S g)
  have within (g : C.Gate) : g ∈ ops ↔ S g := by simp [ops]
  obtain ⟨r,used,unique,locality,ok⟩ := Replay.of_matches C eval E τ v
    (fun w _ => C.evaluate_correct eval (x w)) ops credit
    (by simpa only [Matches,within] using supply) distinct
  have located (z) (h : z ∈ r) := (within _).mp (locality z h)
  have length : credit.length = r.length := by rw [← used,List.length_map]
  refine ⟨⟨r,used,located,?_,ok⟩,recover_outputs eval C E τ v credit r used ?_ ok⟩
  · have all : C.work S (fun _ => 1) = ops.length := by
      simpa [ops] using units C S (fun _ => true)
    rw [length,all,units C S (fun g => (r.lookup g).isNone)]
    exact charge C ops ((List.nodup_finRange _).filter _) r unique locality
  · rw [length]
    exact charge C _ ((List.nodup_finRange _).filter _) r unique
      (fun z h => List.mem_filter.mpr ⟨List.mem_finRange _,opsOnly _ (located z h)⟩)

/-- A record of all computed bits in the selected block. Supply the credited values once
    and one bit per remaining operation. Inputs read directly without
    computing a gate have to be accounted for outside this record. -/
theorem computed_capacity (S : C.Gate → Prop) (opsOnly : ∀ g, S g → C.computed g = true)
    (eval : ∀ {n}, Op n → Bits n → Bool) (x : W → C.Trace)
    (E : W → Prop) (v : W → Pos → Bool) (credit : List Pos)
    (supply : Matches E (fun w => C.evaluate eval (x w)) v S (· ∈ credit))
    (distinct : DistinctOn E v credit)
    {h : Nat} (cap : possibilities E (fun w => fun i : {i // i ∈ credit} => v w i.val) (2^h)) :
    possibilities E (fun w => C.values S (C.evaluate eval (x w)))
      (2^(C.work S (fun _ => 1) - credit.length + h)) := by
  classical
  obtain ⟨r,used,_,budget,ok⟩ := (compute C S opsOnly eval x E v credit supply distinct).1
  let rest := ((List.finRange C.size).filter fun g => decide (S g)).filter
    fun g => (r.lookup g).isNone
  rw [units] at budget
  have size : rest.length ≤ C.work S (fun _ => 1) - credit.length :=
    Nat.le_sub_of_add_le budget
  rw [Nat.pow_add]
  let τ := fun w => C.evaluate eval (x w)
  have raw := bits E (fun w => τ w ∘ rest.get)
  obtain ⟨xs,len,mem⟩ := raw
  have left : possibilities E (fun w => τ w ∘ rest.get)
      (2^(C.work S (fun _ => 1) - credit.length)) :=
    ⟨xs,Nat.le_trans len (Nat.pow_le_pow_right (by decide) size),mem⟩
  apply (left.pair cap).determines
  intro u w hu hw same
  obtain ⟨free,paid⟩ := Prod.mk.inj same
  funext g
  change τ u g.val = τ w g.val
  cases hit : r.lookup g.val with
  | none =>
    have inside : g.val ∈ rest := by simp [rest,g.property,hit]
    obtain ⟨i,hi⟩ := List.mem_iff_get.mp inside
    rw [← hi]
    exact congrFun free i
  | some i =>
    have member : i ∈ credit := by
      obtain ⟨l,t,eq,_⟩ := List.lookup_eq_some_iff.mp hit
      rw [← used,eq]; simp
    have value (z) (hz : E z) : τ z g.val = v z i := by
      have eq := congrFun (ok z hz) g.val
      unfold run at eq
      erw [(substitute C r).evaluate_input eval] at eq
      · simpa only [supplied,hit] using eq.symm
      · simp [substitute,CircuitDescription.computed,hit]
    exact (value u hu).trans ((congrFun paid ⟨i,member⟩).trans (value w hw).symm)

end Verity.Accounting
