module

public import security.Proofs.Transfer.TwoBits
public import security.Proofs.Transfer.DenseProducts

/-! Producing many pairwise NANDs with two incoming bits per block.
    The communication bound holds even with unlimited total computation.
    All the operands may be reused by the checked computation. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.PairTask
open Verity Program InputComplexity Classical
variable {V J W : Type} {ws : List (V → Bool)} {s : List V}
  {F : (V → Bool) → Prop} {d maxDegree : Nat}

def values (left right : J → V) (w : V → Bool) (i : J) := !(w (left i) && w (right i))

variable (left right : J → V) (apart : ∀ i, left i ≠ right i)
  (distinct : ∀ i j, (left j = left i ∨ left j = right i) →
    (right j = left i ∨ right j = right i) → j = i)

include distinct apart in
theorem imports {c k g K : Nat} {Y : (V → Bool) → J → Bool}
    (l : List J) (nd : l.Nodup) (live : ∀ i ∈ l, left i ∉ s ∧ right i ∉ s)
    (fixed : ∀ v ∈ s, ∀ w z, F w → F z → w v = z v)
    (rich : Rich (fun w (i : {i // i ∉ s}) => w i.val) 4 F)
    (few : k ≤ 2) (cheap : Low c k id Y g K)
    (ok : ∀ w, F w → Y w = values left right w) : 2*l.length ≤ K := by
  have pair (i) (hi : i ∈ l) (r : V → Bool) : ∃ w, F w ∧ w (left i) = r (left i) ∧
      w (right i) = r (right i) := by
    obtain ⟨w,h,p⟩ := rich.realize (u := id) [left i,right i]
      (by simp [(live _ hi).1,(live _ hi).2]) (by simp) r
    exact ⟨w,h,p _ (by simp),p _ (by simp)⟩
  apply cheap.two_imports (E := F) (T := values left right) few l nd
  · intro i _
    exact ⟨i,fun x y hx hy eq => by simpa only [ok _ hx,ok _ hy] using eq⟩
  · intro i hi p carries
    obtain ⟨x,hx,a,b⟩ := pair i hi (fun _ => true)
    have no (z) (hz : F z) (same : z p = x p) (flip : z (left i) = false ∨ z (right i) = false) :
        False := by
      have eq := carries z x hz hx same
      rcases flip with h|h <;> simp [values,h,a,b] at eq
    by_cases same : p = left i ∨ p = right i
    · obtain ⟨y,hy,c,d⟩ := pair i hi (fun v => decide (v = p))
      rcases same with rfl|rfl
      · exact no y hy (by simp [a,c]) (.inr (by simp [d,Ne.symm (apart i)]))
      exact no y hy (by simp [b,d]) (.inl (by simp [c,apart i]))
    obtain ⟨z,hz,u,v⟩ := rich.preserve (u := id) fixed [left i,right i]
      (by simp [(live i hi).1,(live i hi).2]) (by simp) p (by simpa using same) x hx
      (fun _ => false)
    exact no z hz u (.inl (v _ (by simp)))
  · intro i hi b
    obtain ⟨x,h,a,c⟩ := pair i hi (fun _ => !b)
    exact ⟨x,h,by simp [values,a,c]⟩
  intro i hi j hj ne a b
  let r (v : V) := (!a && decide (v = left i ∨ v = right i)) ||
    (!b && decide (v = left j ∨ v = right j))
  obtain ⟨w,h,m⟩ := rich.realize (u := id) [left i,right i,left j,right j]
    (by simp [(live _ hi).1,(live _ hi).2,(live _ hj).1,(live _ hj).2]) (by simp) r
  have no : ¬((left j = left i ∨ left j = right i) ∧
      (right j = left i ∨ right j = right i)) := fun h => ne (distinct _ _ h.1 h.2).symm
  have other : ¬((left i = left j ∨ left i = right j) ∧
      (right i = left j ∨ right i = right j)) := fun h => ne (distinct _ _ h.1 h.2)
  simp only [id_eq] at m
  refine ⟨w,h,?_⟩
  simp [values,m _ (by simp : left i ∈ [left i,right i,left j,right j]),
    m _ (by simp : right i ∈ [left i,right i,left j,right j]),
    m _ (by simp : left j ∈ [left i,right i,left j,right j]),
    m _ (by simp : right j ∈ [left i,right i,left j,right j]),r]
  cases a <;> cases b <;> simp_all <;> grind

include distinct apart in
/-- No upper bound on b.cTot or b.cLoc is required. -/
theorem hard {b : Cost} {num den : Nat}
    (incident : V → List J) (degree : ∀ v, (incident v).length ≤ maxDegree)
    (covers : ∀ j v, left j = v ∨ right j = v → j ∈ incident v)
    (ids : List J) (nd : ids.Nodup) (unif : Uniform ws)
    (tail : den * 15^(d+1) ≤ num * 16^(d+1))
    (localCap : b.kLoc ≤ 2) (total : b.kTot + 2*(4*d*maxDegree) < 2*ids.length) :
    Task.Hard ws (Comm id · b) (fun w y => y = values left right w) num den := by
  rintro Y ⟨g,K,_,le,cheap⟩
  apply Nat.le_of_not_gt
  intro high
  obtain ⟨s,F,len,sub,fixed,rich⟩ := rich_at (d := d) (k := 4) unif.patterns tail high
  obtain ⟨l,uniq,_,count,live⟩ := Parents.remove_incident ids nd s incident degree
  have stays (i) (h : i ∈ l) : left i ∉ s ∧ right i ∉ s :=
    ⟨fun m => live i h _ m (covers i _ (.inl rfl)),fun m => live i h _ m (covers i _ (.inr rfl))⟩
  have need := imports left right apart distinct l uniq stays fixed rich localCap cheap sub
  have := Nat.mul_le_mul_right maxDegree len
  omega

end Verity.Transfer.PairTask
