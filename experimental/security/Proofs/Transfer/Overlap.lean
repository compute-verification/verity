module

public import security.Proofs.Transfer.ProbedGroups
public import security.Proofs.Transfer.Sources

/-! The output task can make mistakes too. Count how many of its
    output gates could be shared with a table whose bits change
    under local changes to the challenge. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program Classical
variable {V J R Y : Type} {C : CircuitDescription BitOp} {coins : List (V → Bool)}
    {E : (V → Bool) → Prop} {d u maxDegree e f k r n : Nat}

private theorem separated (gates : List C.Gate) (once : gates.Nodup)
    (paid : gates ⊆ C.computedGates) (read : Y → C.Gate)
    (ys good : List Y) (nd : ys.Nodup) (full : ∀ y, y ∈ ys)
    (ng : good.Nodup) (sub : good ⊆ ys)
    (apart : ∀ y ∈ good, read y ∉ gates) :
    gates.length + (used C read).length + good.length ≤ C.computedGates.length + ys.length := by
  let spare := C.computedGates.filter fun p => decide (p ∉ gates)
  let lost := ys.filter fun y => decide (y ∉ good)
  have all : used C read ⊆ spare ++ lost.map read := by
    intro p hp
    obtain ⟨live,has⟩ := List.mem_filter.mp hp
    obtain ⟨y,rfl⟩ := of_decide_eq_true has
    by_cases g : y ∈ good
    · exact List.mem_append_left _ (List.mem_filter.mpr ⟨live,decide_eq_true (apart _ g)⟩)
    · exact List.mem_append_right _ (List.mem_map_of_mem
        (show y ∈ lost from List.mem_filter.mpr ⟨full _,decide_eq_true g⟩))
  have uniq : C.computedGates.Nodup := (List.nodup_finRange _).filter _
  have de : (used C read).Nodup := uniq.filter _
  have count := de.length_le_of_subset all
  rw [List.length_append,List.length_map] at count
  have s : spare.length + gates.length ≤ C.computedGates.length :=
    cut_size _ _ uniq once paid
  have l : lost.length + good.length ≤ ys.length := cut_size _ _ nd ng sub
  omega

private theorem meet {P A B : (V → Bool) → Prop}
    (often : hits coins E < r * hits coins (fun z => E z ∧ P z))
    (a : (r*(r+1))*hits coins (fun z => E z ∧ A z) ≤ hits coins E)
    (b : (r+1)*hits coins (fun z => E z ∧ B z) ≤ hits coins E) :
    ∃ z, E z ∧ P z ∧ ¬A z ∧ ¬B z := by
  apply byContradiction
  intro no
  have le := hits.split coins (a := fun z => E z ∧ P z)
      (b := fun z => E z ∧ A z) (c := fun z => E z ∧ B z) (by
    intro z hz
    by_cases h : A z
    · exact .inl ⟨hz.1,h⟩
    · exact .inr ⟨hz.1,byContradiction fun t => no ⟨z,hz.1,hz.2,h,t⟩⟩)
  have mul := Nat.mul_le_mul_left r le
  rw [Nat.mul_add] at mul
  have lt := Nat.mul_lt_mul_of_pos_left (Nat.lt_of_lt_of_le often mul)
    (Nat.succ_pos r)
  apply Nat.not_le_of_gt lt
  rw [Nat.mul_add,Nat.succ_mul _ (hits coins E),Nat.add_comm (r * hits coins E),
    ← Nat.mul_assoc,Nat.mul_comm (r+1) r,Nat.mul_left_comm (r+1) r]
  exact Nat.add_le_add a (Nat.mul_le_mul_left _ b)

/-- Count on the same family E, even if different answers are wrong
    on each draw. The first table has n rows of distinct computed gates
    and at most e incorrect rows. The second answer differs from a fixed
    vector in at most f places. If each table bit can be changed by
    steering k coins, sharing between the two has a quantitative limit. -/
theorem overlap (T : (V → Bool) → J × R → Bool) (locality : Locality T u maxDegree)
    (change : ∀ i a b, Forceable k (fun z => T z (i,a) ≠ b))
    (vs : List V) (full : ∀ v, v ∈ vs) (fair : Uniform coins)
    (large : ((2^k-1)*r)^(d+1)*coins.length < (2^k*(r-1))^(d+1)*hits coins E)
    (τ : (V → Bool) → C.Gate → Bool)
    (rows : List J) (nd : rows.Nodup) (enough : n ≤ rows.length)
    (slots : List R) (unique : slots.Nodup)
    (pin : J × R → C.Gate)
    (inj : ∀ p ∈ pairs rows slots, ∀ q ∈ pairs rows slots, pin p = pin q → p = q)
    (paid : (pairs rows slots).map pin ⊆ C.computedGates)
    (bad : (V → Bool) → J → Bool)
    (few : ∀ z, E z → rows.countP (bad z) ≤ e)
    (agree : ∀ z i, bad z i ≠ true → ∀ a, τ z (pin (i,a)) = T z (i,a))
    (ys : List Y) (un : ys.Nodup) (all : ∀ y, y ∈ ys)
    (Q : Y → Bool) (read : Y → C.Gate)
    (close : ∀ z, E z → ys.countP (fun y => decide (τ z (read y) ≠ Q y)) ≤ f) :
    n*slots.length + (used C read).length ≤ C.computedGates.length +
      (u*d*maxDegree + (r*(r+1))*e)*slots.length + (r+1)*f := by
  obtain ⟨_,G,group,scope,incident,width,degree,covers,reads⟩ := locality
  obtain ⟨s,F,len,sub,_,pos,probe⟩ := LocalTest.frequent vs full fair group u large
  obtain ⟨good,hg,inRows,count,rate⟩ :=
    reliable rows nd bad (e := e) (fun z hz => few z (sub z hz)) (r*(r+1)) pos
  obtain ⟨l,nl,inGood,bound,away⟩ := Parents.remove_incident good hg s incident degree
  let fail := fun z y => decide (τ z (read y) ≠ Q y)
  obtain ⟨privateIds,nu,inside,num,ok⟩ :=
    reliable ys un fail (e := f) (fun z hz => close z (sub z hz)) (r+1) pos
  let gates := (pairs l slots).map pin
  have share : gates ⊆ (pairs rows slots).map pin := by
    intro p hp
    obtain ⟨i,hi,rfl⟩ := List.mem_map.mp hp
    exact List.mem_map_of_mem (pairs_mem.mpr
      ⟨inRows (inGood (pairs_mem.mp hi).1),(pairs_mem.mp hi).2⟩)
  have uniq : gates.Nodup := by
    have mem (p) (h : p ∈ pairs l slots) : p ∈ pairs rows slots :=
      pairs_mem.mpr ⟨inRows (inGood (pairs_mem.mp h).1),(pairs_mem.mp h).2⟩
    exact List.pairwise_map.mpr ((pairs_unique nl unique).imp_of_mem
      (fun h j ne eq => ne (inj _ (mem _ h) _ (mem _ j) eq)))
  have cost := separated gates uniq (fun _ h => paid (share h)) read
    ys privateIds un all nu inside (by
      intro y hy hit
      obtain ⟨⟨i,a⟩,hi,eq⟩ := List.mem_map.mp hit
      have mem := (pairs_mem.mp hi).1
      let P z := T z (i,a) ≠ Q y
      have test : LocalTest group (scope i) k P := by
        refine ⟨?_,change i a (Q y)⟩
        intro z w same
        unfold P
        rw [reads i a z w same]
        exact id
      have rich := probe (scope i) (width i)
        (fun v h cut => away i mem v cut (covers i v h)) P test
      obtain ⟨z,_,ne,clean,right⟩ := meet (A := fun z => bad z i = true)
        (B := fun z => fail z y = true) rich (rate _ (inGood mem)) (ok _ hy)
      have equal : τ z (read y) = Q y := by simpa [fail] using right
      exact ne ((agree z i clean a).symm.trans ((congrArg (τ z) eq).trans equal)))
  simp only [gates,List.length_map,pairs_length] at cost
  have le : n ≤ l.length + (u*d*maxDegree + (r*(r+1))*e) := by
    have := Nat.mul_le_mul_right maxDegree len
    omega
  have add := Nat.mul_le_mul_right slots.length le
  rw [Nat.add_mul] at add
  omega

end Verity.Transfer
