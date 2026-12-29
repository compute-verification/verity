module

public import security.Proofs.Examples.Transfer.InputScaling

/-! Two possible task positions per extra gate. The second bit
    in each private row selects which of the pair was found. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Verity.Transfer.OneCold
open Verity Program InputComplexity Classical FullHash
variable {m s g : Nat} {rs : List (R m)}

theorem first_count (le : s ≤ m) : hits (List.finRange m) (fun i => i.val < s) = s := by
  let small := (List.finRange m).filter (fun i => @decide (i.val < s) (Classical.propDecidable _))
  have nd : small.Nodup := (List.nodup_finRange _).filter _
  have uniq : ((List.finRange s).map (Fin.castLE le)).Nodup :=
    List.pairwise_map.mpr ((List.nodup_finRange s).imp (fun ne e =>
      ne (Fin.ext (congrArg (@Fin.val m) e))))
  have same (i) : i ∈ small ↔ i ∈ (List.finRange s).map (Fin.castLE le) := by
    simp [small]
    constructor
    · exact fun h => ⟨⟨i.val,h⟩,rfl⟩
    · rintro ⟨j,rfl⟩; exact j.isLt
  rw [hits,List.countP_eq_length_filter]
  change small.length = _
  have len := Nat.le_antisymm (nd.length_le_of_subset (fun i => (same i).mp))
    (uniq.length_le_of_subset (fun i => (same i).mpr))
  simpa using len

private def left (le : 2*s ≤ m) (i : Fin s) : Fin m := ⟨i.val,by omega⟩
private def right (le : 2*s ≤ m) (i : Fin s) : Fin m := ⟨s+i.val,by omega⟩

private def pair (i : Fin m) (h : i.val < 2*s) : Fin s :=
  ⟨if i.val < s then i.val else i.val-s,by split <;> omega⟩

private def partner (le : 2*s ≤ m) (i : Fin m) (h : i.val < 2*s) : Fin m :=
  if i.val < s then right le (pair i h) else left le (pair i h)

private def mark (le : 2*s ≤ m) (x : Fin m) (i : Fin s) :=
  nand (u x (left le i)) (u x (right le i))

def paired (le : 2*s ≤ m) (w : W m) (p : Cell m 2) : Bool :=
  if h : p.1.val < 2*s then
    if p.2 = 0 then mark le w.1 (pair p.1 h) else u w.1 (partner le p.1 h)
  else false

private theorem detects (le : 2*s ≤ m) (x i : Fin m) (h : i.val < 2*s) :
    (mark le x (pair i h) = true ∧ u x (partner le i h) = true) ↔ i = x := by
  by_cases lt : i.val < s <;>
    simp [partner,mark,pair,left,right,nand,u,lt,Fin.ext_iff] <;> omega

theorem paired_correct (le : 2*s ≤ m) (w : W m) :
    Q w.1 (paired le w) ↔ w.1.val < 2*s := by
  constructor
  · intro h
    have a := (h w.1).mpr rfl 0
    apply byContradiction
    intro outside
    simp [paired,outside] at a
  intro inside i
  by_cases h : i.val < 2*s
  · rw [← detects le _ _ h]
    constructor
    · intro yes
      exact ⟨by simpa [paired,h] using yes 0,by simpa [paired,h] using yes 1⟩
    intro both j
    simp [paired,h,both.1,both.2]
  have ne : i ≠ w.1 := fun e => h (e.symm ▸ inside)
  simp [paired,h,ne]

/-- Retain the primary input ports from the circuit answering the
    verifier. Attach paired markers without re-evaluating any gate. -/
theorem add_pairs {I : Type} [Listed I] {Y : W m → I → Bool}
    (base : X ⟶[BitOp.eval,fun _ => True,g] Y)
    (port : Port m → I) (wired : ∀ w p, Y w (port p) = X w p)
    (out : Fin m → I) (le : 2*s ≤ m) :
    X ⟶[BitOp.eval,fun _ => True,g+s]
      Complexity.joint (fun w => Y w ∘ out) (paired le) := by
  let inp (i) := port (.inl (.inl i))
  let read (p : Cell m 2) : Fin s ⊕ I :=
    if h : p.1.val < 2*s then
      if p.2 = 0 then .inl (pair p.1 h) else .inr (inp (partner le p.1 h))
    else .inr (port (.inl (.inr false)))
  have all := Complexity.compose_direct BitOp.eval _ base
    (parallel Y (inp ∘ left le) (inp ∘ right le))
  have n : width (Fin s) = s := List.length_finRange
  rw [n] at all
  obtain ⟨C,size,f,r,ok⟩ := select all (Sum.elim (Sum.inr ∘ out) read)
  refine ⟨C,size,f,r,?_⟩
  intro w _
  rw [ok w trivial]
  funext p
  rcases p with i|p
  · rfl
  by_cases h : p.1.val < 2*s <;> by_cases b : p.2 = 0 <;>
    simp [appendNand,Complexity.joint,read,h,b,inp,wired,paired,mark,X,FixedGates.inputs,
      FixedGates.data]

theorem attainable (le : 2*s ≤ m) :
    (@X m) ⟶[BitOp.eval,fun _ => True,2*m+s] Complexity.joint product (paired le) := by
  let a (i : Fin m) : Port m := .inr (i,false)
  let b (i : Fin m) : Port m := .inr (i,true)
  have first := Complexity.compose_direct BitOp.eval _ (parallel X a b)
    (parallel _ Sum.inl Sum.inl)
  have len : width (Fin m) = m := List.length_finRange
  rw [len,← Nat.two_mul] at first
  have joint := add_pairs first (Sum.inr ∘ Sum.inr) (fun _ _ => rfl) Sum.inl le
  have eq : (fun w => appendNand (appendNand X a b) Sum.inl Sum.inl w ∘ Sum.inl) =
      product := by
    funext w i
    simp [appendNand,X,FixedGates.inputs,nand,product,a,b]
  rwa [eq] at joint

theorem attained (le : 2*s ≤ m) (rs : List (R m)) :
    hits (pairs (List.finRange m) rs) (fun w => Q w.1 (paired le w)) = (2*s) * rs.length := by
  simp only [paired_correct]
  rw [swap,count_rows]
  simp only [Prod.swap,first_count le,List.map_const',List.sum_replicate_nat]
  rw [Nat.mul_comm]

end Verity.Transfer.OneCold
