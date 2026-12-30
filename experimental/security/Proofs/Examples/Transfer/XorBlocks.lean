module

public import security.Proofs.Examples.Transfer.OneBlock
public import security.Proofs.Transfer.Sources
public import security.Proofs.Transfer.DenseProducts

/-! Compare a bank of XORs with the cost of producing its four NAND
    checkpoints per pair. The declared computation uses two incoming
    bits per block. On a sufficiently varied input family, each visible
    checkpoint requires its own computed wire. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program FullHash Classical

namespace XorBlocks
variable {V J : Type} (left right : J → V)

def values (w : V → Bool) (p : J × Fin 4) := xorBits (w (left p.1)) (w (right p.1)) p.2

private def arg (a b : V) (j : Fin 4) (i : Fin 2) : V ⊕ Fin 4 :=
  if j = 0 then .inl (if i = 0 then a else b)
  else if j = 1 then (if i = 0 then .inl a else .inr 0)
  else if j = 2 then (if i = 0 then .inl b else .inr 0)
  else if i = 0 then .inr 1 else .inr 2

private theorem block [Listed V] [Nonempty V] {W : Type} (X : W → V → Bool) (a b : V) :
    Low 4 2 X (Complexity.joint X (fun w => xorBits (X w a) (X w b))) 4 2 := by
  refine oneBlock X _ [a,b] id (fun _ _ e => e) (arg a b) ?_ ?_
  · intro i j
    have a : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 := by omega
    have b : j = 0 ∨ j = 1 := by omega
    rcases a with rfl|rfl|rfl|rfl <;> rcases b with rfl|rfl <;> simp [arg] <;> decide
  · intro w i
    have cases : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 := by omega
    rcases cases with rfl|rfl|rfl|rfl <;> rfl

/-- A single incoming pair suffices for all four values, including
    the XOR itself. Every use of a primary bit is accounted for. -/
theorem simple [Listed V] [Nonempty V] [Listed J] (js : List J) (all : ∀ j, j ∈ js) :
    Low 4 2 id (Complexity.joint id (values left right)) (js.length*4) (js.length*2) := by
  have run := Low.collect (c := 4) (k := 2) id (values left right) js (fun _ => Fin 4)
    (fun j i => (j,i)) (fun _ => 4) (fun _ => 2)
    (fun o => ⟨o.1,all _,o.2,rfl⟩) (by decide) (by decide)
  suffices Low 4 2 id (Complexity.joint id (values left right))
      (js.map (fun _ => 4)).sum (js.map (fun _ => 2)).sum by
    simpa [List.map_const',List.sum_replicate_nat] using this
  apply run
  intro j _ U pass
  have h := block U (.inl (left j)) (.inl (right j))
  simpa only [pass,id_eq,values,Function.comp_def] using h

variable {s : List V} {F : (V → Bool) → Prop} {xs : List (V → Bool)}
    (apart : ∀ i, left i ≠ right i)
    (disjoint : ∀ i j, i ≠ j → left j ≠ left i ∧ left j ≠ right i ∧
      right j ≠ left i ∧ right j ≠ right i)

/-- Each wire in the XOR implementation takes both values. -/
private theorem change : ∀ i : Fin 4, ∀ b, ∃ x y, xorBits x y i ≠ b := by decide
private theorem separate : ∀ i j : Fin 4, (∀ x y, xorBits x y i = xorBits x y j) → i = j :=
  by decide
private theorem direct : ∀ i : Fin 4, ∀ b : Bool, ∃ x y,
    xorBits x y i ≠ if b then x else y := by decide

variable (rich : Rich (fun w (v : {v // v ∉ s}) => w v.val) 4 F)
  (l : List J) (live : ∀ i ∈ l, left i ∉ s ∧ right i ∉ s)

include rich apart live in
private theorem pair (i) (hi : i ∈ l) (x y : Bool) :
    ∃ w, F w ∧ w (left i) = x ∧ w (right i) = y := by
  obtain ⟨w,h,pat⟩ := rich.realize (u := id) [left i,right i]
    (by simp [(live _ hi).1,(live _ hi).2]) (by simp) (fun v => if v = left i then x else y)
  exact ⟨w,h,by simpa using pat (left i) (by simp),
    by simpa [Ne.symm (apart i)] using pat (right i) (by simp)⟩

include rich apart live disjoint in
private theorem different (i j : J × Fin 4) (a : i.1 ∈ l) (b : j.1 ∈ l)
    (eq : ∀ w, F w → values left right w i = values left right w j) : i = j := by
  by_cases same : i.1 = j.1
  · refine Prod.ext same (separate _ _ ?_)
    intro x y
    obtain ⟨w,h,p,q⟩ := pair left right apart rich l live i.1 a x y
    simpa [values,← same,p,q] using eq w h
  obtain ⟨p,q,t,u⟩ := disjoint _ _ same
  obtain ⟨x,y,ne⟩ := change i.2 (xorBits false false j.2)
  let r (v : V) := if v = left i.1 then x else if v = right i.1 then y else false
  obtain ⟨w,h,m⟩ := rich.realize (u := id) [left i.1,right i.1,left j.1,right j.1]
    (by simp [(live _ a).1,(live _ a).2,(live _ b).1,(live _ b).2]) (by simp) r
  simp [r,p,q,t,u,Ne.symm (apart i.1)] at m
  exact False.elim (ne (by simpa [values,m] using eq w h))

include rich apart live in
private theorem fresh (fixed : ∀ v ∈ s, ∀ w z, F w → F z → w v = z v)
    (i : J × Fin 4) (hi : i.1 ∈ l) (v : V)
    (eq : ∀ w, F w → values left right w i = w v) : False := by
  by_cases same : v = left i.1 ∨ v = right i.1
  · obtain ⟨x,y,h⟩ := direct i.2 (decide (v = left i.1))
    obtain ⟨w,ok,p,q⟩ := pair left right apart rich l live i.1 hi x y
    apply h
    rcases same with rfl|rfl <;>
      simpa [Ne.symm (apart i.1),values,p,q] using eq w ok
  obtain ⟨w,ok,_,_⟩ := pair left right apart rich l live i.1 hi false false
  obtain ⟨x,y,ne⟩ := change i.2 (w v)
  obtain ⟨z,h,bits,pat⟩ := rich.preserve (u := id) fixed [left i.1,right i.1]
    (by simp [(live _ hi).1,(live _ hi).2]) (by simp) v (by simpa using same) _ ok
    (fun a => if a = left i.1 then x else y)
  simp [Ne.symm (apart i.1)] at pat
  exact ne (by simpa [values,pat] using (eq z h).trans bits)

include apart disjoint in
theorem sources {d num den : Nat}
    (ids : List J) (nd : ids.Nodup) (unif : Uniform xs)
    (tail : den * 15^(d+1) ≤ num * 16^(d+1)) :
    SourceBound xs id (values left right) (ids.length*4-16*d) num den := by
  intro E C feed pin match' few
  apply Nat.le_of_not_gt
  intro high
  obtain ⟨s,F,len,sub,fixed,rich⟩ := rich_at (d := d) (k := 4) unif.patterns tail high
  let meets (v : V) (i : J) := left i = v ∨ right i = v
  let incident (v : V) := if h : ∃ i, meets v i then [h.choose] else []
  have one (v) : (incident v).length ≤ 1 := by
    unfold incident
    split <;> simp
  have covers (i v) (h : meets v i) : i ∈ incident v := by
    have here : ∃ j, meets v j := ⟨_,h⟩
    unfold incident
    rw [dite_eq_left here,List.mem_singleton]
    apply byContradiction
    intro ne
    have both := here.choose_spec
    obtain ⟨a,b,c,f⟩ := disjoint _ _ ne
    unfold meets at h both
    grind
  obtain ⟨l,uniq,_,count,good⟩ := Parents.remove_incident ids nd s incident one
  have stays (i) (h : i ∈ l) : left i ∉ s ∧ right i ∉ s :=
    ⟨fun m => good i h _ m (covers i _ (.inl rfl)),fun m => good i h _ m (covers i _ (.inr rfl))⟩
  have all := count_sources (C := C) (feed := feed) (X := id) match' sub
    (pairs l (List.finRange 4)) (pairs_unique uniq (List.nodup_finRange 4))
    (fun i hi j hj => different left right apart disjoint rich l stays i j
      (pairs_mem.mp hi).1 (pairs_mem.mp hj).1)
    (fun i hi => fresh left right apart rich l stays fixed i (pairs_mem.mp hi).1)
  rw [pairs_length,List.length_finRange] at all
  omega

end XorBlocks
end Verity.Transfer
