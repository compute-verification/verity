module

public import security.Proofs.Transfer.FixedGates
public import security.Proofs.Transfer.Bound

/-! Ordinary NAND hardness on each challenge distribution suffices
    for an external input bound. The task input coordinates must have
    controlled marginals. No intermediate checkpoint is required. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.FixedGates
open Verity Program Classical InputComplexity
variable {A V R I J : Type} {C : CircuitDescription BitOp}
  {s L num den a b d factor δ k : Nat} {xs : List A} {rs : List R}
  {u : A → V → Bool} {coins : R → I → Bool}
  {feed : C.Gate → (V ⊕ Bool) ⊕ I} {cost : Cost}

private theorem many_rows {E : A × R → Prop}
    (often : (num+δ)*(pairs xs rs).length < den*hits (pairs xs rs) E) :
    δ*xs.length < den*hits xs (fun x => num*rs.length < den*hits rs (fun r => E (x,r))) := by
  let P x := num*rs.length < den*hits rs (fun r => E (x,r))
  let low (w : A × R) := E w ∧ ¬P w.1
  let high (w : A × R) := P w.1
  have h := bound_rows xs rs low (fun _ => True) den (num*rs.length) (by
    intro x _
    by_cases e : P x
    · simp [low,e,hits]
    have bound : den*hits rs (fun r => E (x,r)) ≤ num*rs.length := Nat.le_of_not_gt e
    simpa [low,e] using bound)
  have lo : den*hits (pairs xs rs) low ≤ num*(pairs xs rs).length := by
    simpa [hits,pairs_length,Nat.mul_left_comm] using h
  have hi : hits (pairs xs rs) high ≤ hits xs P * rs.length := by
    have h := bound_rows xs rs high P 1 rs.length (by
      intro x _
      by_cases hx : P x <;> simp [high,hx,hits])
    simpa using h
  have cover : hits (pairs xs rs) E ≤ hits (pairs xs rs) low + hits (pairs xs rs) high :=
    hits.split _ (fun x hx => if h : P x.1 then .inr h else .inl ⟨hx,h⟩)
  have split := Nat.lt_of_lt_of_le often (Nat.mul_le_mul_left _ cover)
  rw [Nat.mul_add,Nat.add_mul] at split
  have right := Nat.mul_le_mul_left den hi
  rw [← Nat.mul_assoc] at right
  have h' : δ*(pairs xs rs).length < den*hits xs P*rs.length := by omega
  rw [pairs_length,← Nat.mul_assoc] at h'
  exact Nat.lt_of_mul_lt_mul_right h'

/-- The gate count stays unchanged. With one block, a bound on the
    distinct task inputs covers even a trace with repeated input wires. -/
theorem whole (pos : 0 < (pairs xs rs).length)
    (limited : ∃ vs : List V, vs.length ≤ k ∧
      ∀ i ∈ C.computedGates, ∀ p ∈ C.sources i, C.computed p = false →
        ∀ v, feed p = .inl (.inl v) → v ∈ vs)
    (hc : C.computedGates.length ≤ cost.cLoc) (hk : k ≤ cost.kLoc)
    (gc : C.computedGates.length ≤ cost.cTot) (gk : k ≤ cost.kTot) :
    InformationalSimplicity (pairs xs rs) Prod.fst xs (data u) cost (fun _ => True)
      (trace C feed (inputs u coins)) := by
  obtain ⟨vs,len,cover⟩ := limited
  refine ⟨_,rs,fun r x => (x,r),?_,?_,?_⟩
  · rwa [pairs_length,Nat.mul_comm,← pairs_length]
  · intro E
    rw [swap rs xs _]
    simp [Nat.mul_comm]
  intro r
  let layout (p : C.Gate) := Sum.elim id (fun i => Sum.inr (coins r i)) (feed p)
  have used i (hi : i ∈ C.computedGates) p (hp : p ∈ C.sources i) (h : C.computed p = false) :
      layout p ∈ vs.map Sum.inl ∨ ∀ x y, data u x (layout p) = data u y (layout p) := by
    rcases eq : feed p with (v|b)|j
    · exact .inl (by simpa [layout,eq] using cover _ hi _ hp h _ eq)
    · exact .inr (by simp [layout,eq,data])
    exact .inr (by simp [layout,eq,data])
  have low := Low.whole C (data u) layout _ used (Nat.le_refl _) hc
    (by simpa using len : (vs.map (Sum.inl (β := Bool))).length ≤ k) hk
  refine ⟨fun _ => rfl,_,⟨_,_,gc,gk,low⟩,?_⟩
  intro x _
  apply congrArg (C.evaluate BitOp.eval)
  funext p
  rcases eq : feed p with j|j <;> simp [layout,eq,inputs,data]

/-- Apply any bound on the number of gates fixed in each good row.
    The circuit can fail completely on all other rows. -/
theorem transfer {E : A × R → Prop} (positive : 0 < a) (ratio : 2*a ≤ b)
    (price : b*s ≤ a*k) (dist : PatternBound xs u (d+1) factor)
    (tail : den * (b^(d+1)*factor) ≤ δ * (2*(b-a))^(d+1))
    (budget : ∀ x, num*rs.length < den*hits rs (fun r => E (x,r)) →
      hits C.computedGates (fixed C feed u coins x) ≤ s)
    (often : (num+δ)*(pairs xs rs).length < den*hits (pairs xs rs) E)
    (hc : C.computedGates.length ≤ cost.cLoc) (hk : d+k ≤ cost.kLoc)
    (gc : C.computedGates.length ≤ cost.cTot) (gk : d+k ≤ cost.kTot) :
    InformationalSimplicity (pairs xs rs) Prod.fst xs (data u) cost (fun _ => True)
      (trace C feed (inputs u coins)) := by
  have populated := Nat.lt_of_lt_of_le
    (Nat.pos_of_mul_pos_left (Nat.lt_of_le_of_lt (Nat.zero_le _) often))
    (show hits (pairs xs rs) E ≤ (pairs xs rs).length from List.countP_le_length)
  apply whole populated _ hc hk gc gk
  refine count positive ratio price dist ?_ budget
  have h := many_rows often
  have power : 0 < (2*(b-a))^(d+1) := Nat.pow_pos (by omega)
  have m := Nat.lt_of_le_of_lt (Nat.mul_le_mul_right xs.length tail)
    (by rw [Nat.mul_comm δ, Nat.mul_assoc]
        exact Nat.mul_lt_mul_of_pos_left h power)
  rw [Nat.mul_assoc,Nat.mul_assoc, Nat.mul_left_comm _ den] at m
  exact Nat.lt_of_mul_lt_mul_left m

/-- The check can express approximate agreement. The lower bound
    only concerns the gate count of a circuit producing such a report. -/
theorem of_check [Nonempty R] {E : A × R → Prop} {check : A → R → (J → Bool) → Prop}
    (hard : ∀ x, Task.Hard rs (fun y => ∃ g < L, (fun r => inputs u coins (x,r))
      ⟶[BitOp.eval,fun _ => True,g] y) (check x) num den)
    (dist : PatternBound xs u (d+1) factor)
    (positive : 0 < a) (ratio : 2*a ≤ b)
    (tail : den * (b^(d+1)*factor) ≤ δ * (2*(b-a))^(d+1))
    (pin : J → C.Gate)
    (checked : ∀ w, E w → check w.1 w.2 (trace C feed (inputs u coins) w ∘ pin))
    (often : (num+δ)*(pairs xs rs).length < den*hits (pairs xs rs) E)
    (room : C.computedGates.length ≤ L+s)
    (price : b*s ≤ a*k)
    (hc : C.computedGates.length ≤ cost.cLoc) (hk : d+k ≤ cost.kLoc)
    (gc : C.computedGates.length ≤ cost.cTot) (gk : d+k ≤ cost.kTot) :
    InformationalSimplicity (pairs xs rs) Prod.fst xs (data u) cost (fun _ => True)
      (trace C feed (inputs u coins)) := by
  apply transfer positive ratio price dist tail _ often hc hk gc gk
  intro x h
  exact few x (hard x) pin
    (Nat.lt_of_lt_of_le h (Nat.mul_le_mul_left _ (hits.mono rs (fun r => checked (x,r))))) room

/-- Pointwise in the task input, require ordinary gate hardness against
    an independent challenge. The comparison keeps the entire trace. -/
theorem of_hardness [Nonempty R] {E : A × R → Prop} {T : A × R → J → Bool}
    (hard : ∀ x, ComputationalHardness rs (fun r => inputs u coins (x,r))
      (fun r => T (x,r)) L num den)
    (dist : PatternBound xs u (d+1) factor)
    (positive : 0 < a) (ratio : 2*a ≤ b)
    (tail : den * (b^(d+1)*factor) ≤ δ * (2*(b-a))^(d+1))
    (match' : Matches E (trace C feed (inputs u coins)) T (fun _ => True) (fun _ => True))
    (often : (num+δ)*(pairs xs rs).length < den*hits (pairs xs rs) E)
    (room : C.computedGates.length ≤ L+s)
    (price : b*s ≤ a*k)
    (hc : C.computedGates.length ≤ cost.cLoc) (hk : d+k ≤ cost.kLoc)
    (gc : C.computedGates.length ≤ cost.cTot) (gk : d+k ≤ cost.kTot) :
    InformationalSimplicity (pairs xs rs) Prod.fst xs (data u) cost (fun _ => True)
      (trace C feed (inputs u coins)) := by
  obtain ⟨pin,agree⟩ := pins (C := C) (feed := feed) (X := inputs u coins) match'
  exact of_check (check := fun x r y => y = T (x,r)) (L := L)
    (fun x y sol => by
      obtain ⟨g,lt,run⟩ := sol
      exact (hard x).task_bound lt y run)
    dist positive ratio tail pin agree often room price hc hk gc gk

end Verity.Transfer.FixedGates
