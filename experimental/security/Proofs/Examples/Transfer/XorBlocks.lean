import security.Proofs.Examples.Transfer.OneBlock
import security.Proofs.Transfer.Sources
import security.Proofs.Transfer.DenseProducts

/-! Compare a bank of XORs with the cost of producing its four NAND
    checkpoints per pair. The declared computation uses two incoming
    bits per block. On a sufficiently varied input family, each visible
    checkpoint requires its own computed wire. -/
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program FullHash Classical

/-- Run one block per index and retain its outputs. Each block uses
    the original input ports, which may be shared across indices. -/
theorem Low.each {W I J O : Type} [Listed I] [Nonempty I] {c k : Nat}
    (X : W → I → Bool) (T : W → J × O → Bool) (js : List J) (all : ∀ j, j ∈ js)
    (hc : 1 ≤ c) (hk : 2 ≤ k)
    (step : ∀ j (U : W → I ⊕ J × O → Bool), (∀ w i, U w (.inl i) = X w i) →
      Low c k U (Complexity.joint U (fun w o => T w (j,o))) c k) :
    Low c k X (Complexity.joint X T) (js.length*c) (js.length*k) := by
  let Y (l : List J) (w : W) := Complexity.joint X
    (fun w (p : J × O) => if p.1 ∈ l then T w p else X w Classical.ofNonempty) w
  have run (l : List J) : Low c k X (Y l) (l.length*c) (l.length*k) := by
    induction l with
    | nil =>
      let pick : I ⊕ J × O → Fin 0 ⊕ I :=
        Sum.elim Sum.inr (fun _ => .inr Classical.ofNonempty)
      have pass := FullHash.select (make (n := 0) Fin.elim0 Fin.elim0 X Listed.items Listed.all) pick
      have eq : (fun w => layer Fin.elim0 Fin.elim0 X w ∘ pick) = Y [] := by
        funext w i
        cases i <;> simp [Y,layer,pick,Complexity.joint]
      rw [eq] at pass
      simpa using Low.of_gates hc hk pass
    | cons j l ih =>
      let pick : I ⊕ J × O → (I ⊕ J × O) ⊕ O := Sum.elim
        (fun p => .inl (.inl p)) (fun p => if p.1 = j then .inr p.2 else .inl (.inr p))
      have done := (ih.seq (step j (Y l) (fun _ _ => rfl))).select pick
      have eq : (fun w => Complexity.joint (Y l) (fun w o => T w (j,o)) w ∘ pick) = Y (j::l) := by
        funext w i
        rcases i with i | ⟨a,b⟩
        · rfl
        by_cases h : a = j <;> simp [Y,Complexity.joint,pick,h]
      rw [eq] at done
      simpa only [List.length_cons,Nat.succ_mul] using done
  have eq : Y js = Complexity.joint X T := by
    funext w i
    cases i <;> simp [Y,Complexity.joint,all]
  rw [← eq]
  exact run _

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
  apply Low.each id _ js all (by decide) (by decide)
  intro j U pass
  have h := block U (.inl (left j)) (.inl (right j))
  simpa only [pass,id_eq,values] using h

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
  let js := pairs l (List.finRange 4)
  have ok (w) (hw : F w) (i) :
      values left right w i = trace C feed id w (pin i) :=
    (congrFun (match' _ (sub _ hw)) i).symm
  have distinct : (js.map pin).Nodup := List.pairwise_map.mpr
    ((pairs_unique uniq (List.nodup_finRange 4)).imp_of_mem (fun hi hj ne eq =>
      ne (different left right apart disjoint rich l stays _ _ (pairs_mem.mp hi).1
        (pairs_mem.mp hj).1 (fun w hw => by rw [ok w hw,ok w hw,eq]))))
  have paid : js.map pin ⊆ used C pin := by
    intro p hp
    obtain ⟨i,mem,rfl⟩ := List.mem_map.mp hp
    refine List.mem_filter.mpr ⟨List.mem_filter.mpr ⟨List.mem_finRange _,?_⟩,
      decide_eq_true ⟨i,rfl⟩⟩
    apply Bool.eq_true_of_ne_false
    intro raw
    exact fresh left right apart rich l stays fixed i (pairs_mem.mp mem).1 (feed (pin i))
      (fun w hw => (ok w hw i).trans (C.evaluate_input _ _ _ raw))
  have all := distinct.length_le_of_subset paid
  rw [List.length_map,pairs_length,List.length_finRange] at all
  omega

end XorBlocks
end Verity.Transfer
