module

public import security.Proofs.Transfer.AllInputs
public import security.Proofs.Transfer.Robust
public import security.Proofs.Examples.Transfer.EdgeProducts

/-! The same local tests for reports of products and their complements.
    m is the number of positions to inspect together. k bounds the
    number of masked operands whose bits must be prescribed. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.EdgeProducts
open Verity Program Classical

variable {V J : Type} {n maxDegree d e k m rate num den factor : Nat}
  {xs : List (Bits n)} {rs : List (V → Bool)}

def mismatch (target report : Draw V n → J → Bool) (w : Draw V n) (j : J) :=
  decide (report w j ≠ target w j)

/-- First discard unreliable reports, then edges touching exceptional
    operands. Every remaining local test has a correct witness, even if
    no draw gets all reports right. -/
theorem local_tests (port : V → Fin n ⊕ Bool) (left right : J → V)
    (incident : V → List J) (degree : ∀ v, (incident v).length ≤ maxDegree)
    (covers : ∀ j v, left j = v ∨ right j = v → j ∈ incident v)
    (ids : List J) (nd : ids.Nodup) (coins : PatternBound rs id (k*(d+1)) factor)
    (pos : 0 < m) (rpos : 1 < rate)
    (tail : den * (((2^k-1)*rate)^(d+1)*factor) ≤ num * (2^k*(rate-1))^(d+1))
    (target report : Draw V n → J → Bool)
    (large : num * (pairs xs rs).length < den * hits (pairs xs rs)
      (fun w => ids.countP (mismatch target report w) ≤ e)) :
    let u := fun w : Draw V n => mask port w.1 w.2
    ∃ (bad : List V) (l : List J) (F : Draw V n → Prop), l.Nodup ∧
      ids.length ≤ l.length + (k*d*maxDegree + m*rate*e) ∧
      (∀ i ∈ l, left i ∉ bad ∧ right i ∉ bad) ∧
      (∀ i ∈ l, ∀ a, ∃ v, v ∉ bad ∧ ∀ w z, F w → F z → u w v = u z v → X w a = X z a) ∧
      ∀ vs : List V, vs.length ≤ k → (∀ v ∈ vs, v ∉ bad) →
      ∀ js : List J, js.length = m → js ⊆ l → ∀ r : V → Bool,
      ∃ w, F w ∧ (∀ v ∈ vs, u w v = r v) ∧ ∀ i ∈ js, report w i = target w i := by
  intro u
  obtain ⟨x,high⟩ := large_fiber
    (Nat.pow_pos (Nat.mul_pos (Nat.pow_pos (by decide)) (by omega))) tail large
  have bound : PatternBound (rs.map (Prod.mk x)) u (k*(d+1)) factor :=
    coins.map _ (fun i a b h => by simpa [u,mask] using h)
  rw [Nat.mul_assoc] at high
  let M := mismatch target report
  let E w := ids.countP (M w) ≤ e ∧ w.1 = x
  obtain ⟨bad,keep,F,len,distinct,_,kept,sub,fixed,rich⟩ :=
    clean_patterns (u := u) (k := k) (d := d) (E := E) (rate := rate)
      bound ids nd M (e := e) (fun _ h => h.1) pos high
  obtain ⟨l,uniq,stay,count,live⟩ := Parents.remove_incident keep distinct bad incident degree
  have good (i) (hi : i ∈ l) : left i ∉ bad ∧ right i ∉ bad :=
    ⟨fun h => live i hi _ h (covers i _ (.inl rfl)),fun h => live i hi _ h (covers i _ (.inr rfl))⟩
  refine ⟨bad,l,F,uniq,?_,good,?_,?_⟩
  · have := Nat.mul_le_mul_right maxDegree len
    omega
  · rintro i hi (p|v)
    · exact ⟨_,(good i hi).1,fun w z hw hz _ => by simp [X,(sub w hw).2,(sub z hz).2]⟩
    have same (w z) (hw : F w) (hz : F z) (h : u w v = u z v) :
        X w (.inr v) = X z (.inr v) := by
      simp [u,mask,(sub w hw).2,(sub z hz).2] at h
      exact h
    by_cases gone : v ∈ bad
    · exact ⟨_,(good i hi).1,fun w z hw hz _ => same w z hw hz (fixed _ gone w z hw hz)⟩
    · exact ⟨v,gone,same⟩
  intro vs bound free js size selected r
  obtain ⟨w,hw,values,ok⟩ := rich vs bound free js size (fun _ h => stay (selected h)) r
  exact ⟨w,hw,values,fun i hi => byContradiction fun h => ok i hi (decide_eq_true h)⟩


open Parents InputComplexity FullHash

/-- A positive fraction of pairs ensures both experiments are populated. -/
theorem inputs_of_large {E : Draw V n → Prop} {c k : Nat}
    (large : num * (pairs xs rs).length < den * hits (pairs xs rs) E)
    (hc : 1 ≤ c) (hk : 2 ≤ k) :
    DistributionalComm (pairs xs rs) Prod.fst xs raw ⟨c,k,0,0⟩ (fun _ => True) X := by
  have h := Nat.pos_of_mul_pos_left (Nat.lt_of_le_of_lt (Nat.zero_le _) large)
  have pos := Nat.lt_of_lt_of_le h
    (show hits (pairs xs rs) E ≤ (pairs xs rs).length from List.countP_le_length)
  rw [pairs_length] at pos
  exact inputs (Nat.pos_of_mul_pos_right pos) (Nat.pos_of_mul_pos_left pos) hc hk

/-- The report itself passes the NAND probes on one family. No family
    on which all its coordinates agree with T is needed. -/
theorem report_probes (port : V → Fin n ⊕ Bool) (left right : J → V)
    (apart : ∀ i, left i ≠ right i)
    (distinct : ∀ i j, (left j = left i ∨ left j = right i) →
      (right j = left i ∨ right j = right i) → j = i)
    (incident : V → List J) (degree : ∀ v, (incident v).length ≤ maxDegree)
    (covers : ∀ j v, left j = v ∨ right j = v → j ∈ incident v)
    (ids : List J) (nd : ids.Nodup) (coins : PatternBound rs id (5*(d+1)) factor) (rpos : 1 < rate)
    (tail : den * ((31*rate)^(d+1)*factor) ≤ num * (32*(rate-1))^(d+1))
    (report : Draw V n → J → Bool)
    (large : num * (pairs xs rs).length < den * hits (pairs xs rs)
      (fun w => ids.countP (mismatch (T port left right) report w) ≤ e)) :
    ∃ (l : List J) (F : Draw V n → Prop), l.Nodup ∧
      ids.length ≤ l.length + (5*d*maxDegree + 4*rate*e) ∧
      Probes X (fun w (i : {i // i ∈ l}) => report w i.val) F := by
  obtain ⟨s,l,F,uniq,count,good,raw,rich⟩ := local_tests (d := d) (e := e)
    (k := 5) (m := 4) (rate := rate) port left right incident degree covers ids nd coins
      (by decide) rpos tail (T port left right) report large
  let L (i : {i // i ∈ l}) : {v // v ∉ s} := ⟨left i.val,(good _ i.property).1⟩
  let R (i : {i // i ∈ l}) : {v // v ∉ s} := ⟨right i.val,(good _ i.property).2⟩
  refine ⟨l,F,uniq,count,?_⟩
  apply local_product_probes (fun w (v : {v // v ∉ s}) => mask port w.1 w.2 v.val) L R
  · exact fun i e => apart i.val (congrArg Subtype.val e)
  · intro i j a b
    exact Subtype.ext (distinct i.val j.val
      (a.imp (congrArg Subtype.val) (congrArg Subtype.val))
      (b.imp (congrArg Subtype.val) (congrArg Subtype.val)))
  · intro i a
    obtain ⟨v,free,h⟩ := raw _ i.property a
    exact ⟨⟨v,free⟩,h⟩
  intro a b c h f js size r
  let want := fun v => if hv : v ∈ s then false else r ⟨v,hv⟩
  let vs := [a,b,c,h,f]
  have live (v) (hv : v ∈ vs.map Subtype.val) : v ∉ s := by
    obtain ⟨i,_,rfl⟩ := List.mem_map.mp hv
    exact i.property
  have sub : js.map Subtype.val ⊆ l := by
    intro j hj
    obtain ⟨i,_,rfl⟩ := List.mem_map.mp hj
    exact i.property
  obtain ⟨w,ok,bits,values⟩ := rich (vs.map Subtype.val) (by simp [vs]) live
    (js.map Subtype.val) (by simpa using size) sub want
  have eq (i) (hi : i ∈ vs) : mask port w.1 w.2 i.val = r i := by
    have y := bits _ (List.mem_map_of_mem hi)
    simpa [want,i.property] using y
  exact ⟨w,ok,eq a (by simp [vs]),eq b (by simp [vs]),eq c (by simp [vs]),
    eq h (by simp [vs]),eq f (by simp [vs]),fun i hi => values _ (List.mem_map_of_mem hi)⟩

/-- Private outputs can be recovered without assuming the reported
    coordinates are correct on the draw under comparison. -/
theorem approximate_transfer {C : CircuitDescription BitOp} {feed : C.Gate → Ports V n}
    {q s : Nat} {b : Cost} (port : V → Fin n ⊕ Bool) (left right : J → V)
    (apart : ∀ i, left i ≠ right i)
    (distinct : ∀ i j, (left j = left i ∨ left j = right i) →
      (right j = left i ∨ right j = right i) → j = i)
    (incident : V → List J) (degree : ∀ v, (incident v).length ≤ maxDegree)
    (covers : ∀ j v, left j = v ∨ right j = v → j ∈ incident v)
    (ids : List J) (nd : ids.Nodup) (coins : PatternBound rs id (5*(d+1)) factor) (rpos : 1 < rate)
    (tail : den * ((31*rate)^(d+1)*factor) ≤ num * (32*(rate-1))^(d+1))
    (pin : J → C.Gate) (report : Draw V n → J → Bool)
    (wired : ∀ w, trace C feed X w ∘ pin = report w)
    (large : num * (pairs xs rs).length < den * hits (pairs xs rs)
      (fun w => ids.countP (mismatch (T port left right) report w) ≤ e))
    (room : C.computedGates.length ≤ 2*(ids.length-(5*d*maxDegree+4*rate*e))+s)
    (hc : 1 ≤ b.cLoc) (hk : 2 ≤ b.kLoc)
    (work : 6*s+2*q ≤ b.cTot) (bits : 2*(6*s+2*q) ≤ b.kTot) (read : Fin q → C.Gate) :
    DistributionalComm (pairs xs rs) Prod.fst xs raw b (fun _ => True)
      (fun w => trace C feed X w ∘ read) := by
  obtain ⟨l,F,uniq,count,tests⟩ := report_probes port left right apart distinct incident degree
    covers ids nd coins rpos tail report large
  let pick (i : {i // i ∈ l}) := pin i.val
  have : Nonempty (Ports V n) := ⟨.inl (.inr false)⟩
  exact tests.all_inputs (C := C) (feed := feed) (pin := pick) (s := s)
    (fun w _ => funext fun i => congrFun (wired w) i.val)
    l.attach (attach_nd uniq) (by rw [List.length_attach]; omega)
    (inputs_of_large large hc hk) hc hk (by omega) (by omega) read

end Verity.Transfer.EdgeProducts
