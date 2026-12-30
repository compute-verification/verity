module

public import security.Proofs.Examples.Transfer.InputScaling

/-! A fixed 2m-gate strategy for the same task and positive products.
    It changes at most one reported product. The changed position
    can depend on the private input even with fixed output wires. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.OneCold
open Verity Program InputComplexity Classical FullHash
variable {m k : Nat} {rs : List (R m)}

def negated (r : R m) (i : Fin m) := nand (r (i,false)) (r (i,true))

namespace Hidden

def bits (w : W m) (i : Fin m) := nand (negated w.2 i) (u w.1 i)

def value (w : W m) (p : Cell m 2) : Bool :=
  if p.2 = 0 then negated w.2 p.1 else bits w p.1

/-- In the second NAND, replace one copy of the first gate by the
    task bit. Both private outputs are already computed gates. -/
theorem circuit : (@X m) ⟶[BitOp.eval,fun _ => True,2*m] Complexity.joint bits value := by
  let a (i : Fin m) : Port m := .inr (i,false)
  let b (i : Fin m) : Port m := .inr (i,true)
  let c (i : Fin m) : Port m := .inl (.inl i)
  let read (p : Cell m 2) : Fin m ⊕ (Fin m ⊕ Port m) :=
    if p.2 = 0 then .inr (.inl p.1) else .inl p.1
  have both := Complexity.compose_direct BitOp.eval _ (parallel X a b)
    (parallel _ Sum.inl (Sum.inr ∘ c))
  have len : width (Fin m) = m := List.length_finRange
  rw [len] at both
  rw [Nat.two_mul]
  obtain ⟨C,size,f,r,ok⟩ := select both (Sum.elim Sum.inl read)
  refine ⟨C,size,f,r,?_⟩
  intro w _
  rw [ok w trivial]
  funext p
  rcases p with i|p
  · rfl
  · by_cases h : p.2 = 0 <;> simp [read,h,Complexity.joint,value] <;> rfl

theorem outside (w : W m) {i : Fin m} (ne : i ≠ w.1) :
    bits w i = product w i := by simp [bits,negated,u,nand,ne,product]

theorem locate (w : W m) : Q w.1 (value w) ↔ negated w.2 w.1 = true := by
  constructor
  · exact fun h => (h _).mpr rfl 0
  intro yes i
  constructor
  · intro both
    have a : negated w.2 i = true := both 0
    have b : bits w i = true := both 1
    by_cases eq : i = w.1
    · exact eq
    simp [bits,a,eq,nand,u] at b
  · rintro rfl j
    simp [value,yes,bits,nand,u]

theorem conflict (w : W m) (win : Q w.1 (value w)) :
    bits w w.1 ≠ product w w.1 := by
  have off : (!product w w.1) = true := (locate w).mp win
  simpa [bits,u,nand] using off

theorem rate (coins : Uniform rs) :
    4*hits (pairs (List.finRange m) rs) (fun w => Q w.1 (value w)) =
      3*(pairs (List.finRange m) rs).length := by
  have row (x) : 4*hits rs (fun r => Q x (value (x,r))) = 3*rs.length := by
    have h := four coins x true true
    have total (l : List (R m)) : hits l (fun r => Q x (value (x,r))) +
        hits l (fun r => r (x,false) = true ∧ r (x,true) = true) = l.length := by
      induction l with
      | nil => rfl
      | cons r l ih =>
        have rule (y : R m) : Q x (value (x,y)) ↔ negated y x = true := locate (x,y)
        cases e : r (x,false) <;> cases f : r (x,true) <;>
          simp [hits,rule,negated,nand,e,f] at ih ⊢ <;> omega
    have := total rs
    omega
  rw [count_rows,pairs_length]
  generalize List.finRange m = l
  induction l with
  | nil => simp
  | cons x l ih =>
    simp only [List.map_cons,List.sum_cons,List.length_cons,Nat.mul_add,Nat.succ_mul l.length]
    rw [row x,ih,Nat.add_comm]

/-- A complete checker can choose positions as a function of both
    random tapes and of the correct answers. It suffices that fixing
    at most k bits to their correct values guarantees acceptance. -/
theorem sparse {S : Type} (coins : Uniform rs)
    (check : R m → S → (Fin m → Bool) → Prop)
    (small : ∀ r z, ∃ l : List (Fin m), l.length ≤ k ∧
      ∀ y, (∀ i ∈ l, y i = (r (i,false) && r (i,true))) → check r z y)
    (z : S) :
    3 * (pairs (List.finRange m) rs).length ≤
      4 * hits (pairs (List.finRange m) rs)
        (fun w => check w.2 z (bits w) ∧ Q w.1 (value w)) + 4*(k*rs.length) := by
  let lost (w : W m) := ¬check w.2 z (bits w)
  have bound : hits (pairs (List.finRange m) rs) lost ≤ k*rs.length := by
    rw [swap,Nat.mul_comm]
    have b := bound_rows rs (List.finRange m) (fun p => lost p.swap) (fun _ => True)
      1 k (by
        intro r _
        rw [ite_true,Nat.one_mul,hits,List.countP_eq_length_filter]
        obtain ⟨l,len,enough⟩ := small r z
        refine Nat.le_trans (List.Nodup.length_le_of_subset ((List.nodup_finRange m).filter _) ?_) len
        intro x hx
        have no : lost (x,r) := by simpa [lost] using (List.mem_filter.mp hx).2
        exact byContradiction (fun miss => no (enough _ (fun i hi => outside (x,r)
          (fun e => miss ((show i = x from e) ▸ hi))))))
    simpa [hits] using b
  rw [← rate coins,← Nat.mul_add]
  apply Nat.mul_le_mul_left
  refine Nat.le_trans ?_ (Nat.add_le_add_left bound _)
  exact hits.split _ (fun w h => if e : check w.2 z (bits w) then .inl ⟨e,h⟩ else .inr e)

end Hidden
end Verity.Transfer.OneCold
