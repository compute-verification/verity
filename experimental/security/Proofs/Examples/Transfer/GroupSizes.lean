module

public import security.Proofs.Examples.Transfer.SameInputs

/-! Feasible layouts for all the pairwise NANDs. Each rectangle uses
    one block. Reusing an operand within the rectangle costs one import
    regardless of the number of products using it. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.SameInputs
open Verity Program FullHash EdgeExample
open Outer (Addr)
variable {t m : Nat}

abbrev Rectangle (m : Nat) := List (Fin m) × List (Fin m)
def work (r : Rectangle m) := r.1.length * r.2.length
def bits (r : Rectangle m) := r.1.length + r.2.length

private theorem repeat_sum {A B : Type} (xs : List A) (ys : List B) (f : B → Nat) :
    ((pairs xs ys).map (fun p => f p.2)).sum = xs.length * (ys.map f).sum := by
  induction xs with
  | nil => simp [pairs]
  | cons x xs ih =>
    rw [show pairs (x::xs) ys = ys.map (Prod.mk x) ++ pairs xs ys from rfl,
      List.map_append,List.map_map,List.sum_append,ih,List.length_cons,Nat.succ_mul,Nat.add_comm]
    rfl

theorem rectangles {c k : Nat} (pos : 0 < t) (hc : 1 ≤ c) (hk : 2 ≤ k)
    (tiles : List (Rectangle m))
    (cover : ∀ i j : Fin m, ∃ r ∈ tiles, i ∈ r.1 ∧ j ∈ r.2)
    (small : ∀ r ∈ tiles, work r ≤ c ∧ bits r ≤ k) (wide : 0 < m) :
    Low c k (id : (Vertex t m → Bool) → Vertex t m → Bool)
      (PairTask.values left right) (t*(tiles.map work).sum) (t*(tiles.map bits).sum) := by
  have : Nonempty (Vertex t m) := ⟨⟨0,pos⟩,false,⟨0,wide⟩⟩
  let groups := pairs (List.finRange t) tiles
  let cells (r : Rectangle m) := pairs r.1 r.2
  let O (p : Fin t × Rectangle m) := Fin (cells p.2).length
  let out (p : Fin t × Rectangle m) (i : O p) : Addr t m := (p.1,(cells p.2).get i)
  have all : ∀ o : Addr t m, ∃ p ∈ groups, ∃ i, out p i = o := by
    rintro ⟨u,i,j⟩
    obtain ⟨r,mem,h,g⟩ := cover i j
    obtain ⟨v,e⟩ := List.get_of_mem (show (i,j) ∈ cells r from pairs_mem.mpr ⟨h,g⟩)
    exact ⟨(u,r),pairs_mem.mpr ⟨List.mem_finRange _,mem⟩,v,congrArg (Prod.mk u) e⟩
  have run := Low.collect id (PairTask.values left right) groups O out
    (fun p => work p.2) (fun p => bits p.2) all hc hk
  rw [repeat_sum,repeat_sum,List.length_finRange] at run
  suffices Low c k (id : (Vertex t m → Bool) → Vertex t m → Bool)
      (Complexity.joint id (PairTask.values left right))
      (t*(tiles.map work).sum) (t*(tiles.map bits).sum) from this.select Sum.inr
  apply run
  rintro ⟨u,r⟩ h U pass
  let ps : List (Vertex t m ⊕ Addr t m) := r.1.map (fun i => .inl (u,false,i)) ++
    r.2.map (fun j => .inl (u,true,j))
  let arg (i : O (u,r)) (b : Fin 2) : (Vertex t m ⊕ Addr t m) ⊕ O (u,r) :=
    .inl (.inl (if b = 0 then left (out (u,r) i) else right (out (u,r) i)))
  have n : (cells r).length = work r := pairs_length ..
  have l : ps.length = bits r := by simp [ps,bits]
  have fits := small r (pairs_mem.mp h).2
  have one := oneBlock U (fun w => PairTask.values left right w ∘ out (u,r))
    ps (fun i => i) (fun _ _ e => e) arg
    (by
      intro i b
      have mem := pairs_mem.mp (show (((cells r).get i).1,((cells r).get i).2) ∈ pairs r.1 r.2 from List.get_mem ..)
      by_cases z : b = 0
      · simpa [arg,ps,z,left,out] using mem.1
      simpa [arg,ps,z,right,out] using mem.2)
    (by
      intro w i
      simp [arg,Complexity.joint,pass,PairTask.values])
  change Low (cells r).length ps.length _ _ (cells r).length ps.length at one
  rw [n,l] at one
  exact one.relax fits.1 fits.2

def three : List (Rectangle 3) :=
  [([0],[0,1]), ([1],[0,1]), ([2],[0,1]), ([0,1],[2]), ([2],[2])]
def four : List (Rectangle 3) :=
  [([0,1],[0,1]), ([0,1],[2]), ([2],[0,1,2])]
def five : List (Rectangle 3) := [([0,1],[0,1,2]), ([2],[0,1,2])]
def six : List (Rectangle 3) := [([0,1,2],[0,1,2])]

theorem looser (pos : 0 < t) :
    Low 4 3 (id : Data t → Data t) (PairTask.values left right) (9*t) (14*t) ∧
    Low 4 4 (id : Data t → Data t) (PairTask.values left right) (9*t) (11*t) ∧
    Low 6 5 (id : Data t → Data t) (PairTask.values left right) (9*t) (9*t) ∧
    Low 9 6 (id : Data t → Data t) (PairTask.values left right) (9*t) (6*t) := by
  rw [Nat.mul_comm 9 t,Nat.mul_comm 14 t,Nat.mul_comm 11 t,Nat.mul_comm 6 t]
  exact ⟨rectangles pos (by decide) (by decide) three (by decide) (by decide) (by decide),
    rectangles pos (by decide) (by decide) four (by decide) (by decide) (by decide),
    rectangles pos (by decide) (by decide) five (by decide) (by decide) (by decide),
    rectangles pos (by decide) (by decide) six (by decide) (by decide) (by decide)⟩

/-- This comparison budget suffices for perfect private success at
    width three. At width two the transfer rules out frequent success. -/
theorem width_matters {xs : List (Data 65536)} (u : Uniform xs) :
    Task.Hard xs (Within id · (budget 65536 373531)) Q 1 (2^64) ∧
    ¬Task.Hard xs (Within id · { budget 65536 373531 with kLoc := 3 }) Q 1 (2^64) := by
  refine ⟨private_hard u (by decide) (by decide) example_budget,?_⟩
  intro hard
  have h := hard _ ⟨_,_,by decide,by decide,(looser (t := 65536) (by decide)).1⟩
  have pos := List.length_pos_of_mem (u.full (fun _ => false))
  simp [hits,Q] at h
  omega

end Verity.Transfer.SameInputs
