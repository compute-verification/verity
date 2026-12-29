import security.Proofs.Transfer.Layer
import security.Proofs.Transfer.Robust
import security.Proofs.Examples.Transfer.EdgeProducts

/-! A report of negated binary products may contain different errors
on every draw. Each local test uses at most four masked operands.
The comparison circuit can recover any q private wires on all draws. -/
set_option autoImplicit false
namespace Verity.Transfer.EdgeProducts
open Verity Program InputComplexity FullHash Classical

variable {V J : Type} {n Δ d e a rate q s num den : Nat}
  {C : CircuitDescription BitOp} {feed : C.Gate → Ports V n}
  {xs : List (Bits n)} {rs : List (V → Bool)} {b : Cost}
  (port : V → Fin n ⊕ Bool) (left right : J → V)

def wrong (report : Draw V n → J → Bool) (w : Draw V n) (i : J) :=
  decide (report w i ≠ !(T port left right w i))

variable (apart : ∀ i, left i ≠ right i)
  (distinct : ∀ i j, (left j = left i ∨ left j = right i) →
    (right j = left i ∨ right j = right i) → j = i)
  (incident : V → List J) (degree : ∀ v, (incident v).length ≤ Δ)
  (covers : ∀ j v, left j = v ∨ right j = v → j ∈ incident v)
  (js : List J) (nd : js.Nodup)
  (coins : Uniform rs)
  (enough : d+1 ≤ rate*a)
  (tail : den * (2^a * 31^(d+1)) ≤ num * 32^(d+1))
  (pin : J → C.Gate) (report : Draw V n → J → Bool)
  (wired : ∀ w, trace C feed X w ∘ pin = report w)
  (large : num * (pairs xs rs).length < den * hits (pairs xs rs)
    (fun w => js.countP (wrong port left right report w) ≤ e))
include apart distinct degree covers nd coins enough tail wired large

/-- A gate lower bound and the structural fact needed for transfer.
    Each discarded operand touches at most Δ products and could itself
    supply at most one of the distinct reported functions. Erroneous
    products cost a separate 2*rate*e positions regardless of Δ. -/
theorem negative_layer :
    ∃ layer : List C.Gate, js.length - (4*d*(Δ+1)+2*rate*e) ≤ layer.length ∧ layer.Nodup ∧
      (∀ p ∈ layer, C.computed p = true) ∧
      ∀ p ∈ layer, ∀ u ∈ layer, ∃ w, trace C feed X w p = false ∧ trace C feed X w u = false := by
  obtain ⟨x,high⟩ := large_fiber (Nat.pow_pos (by decide : 0 < 32)) tail large
  obtain ⟨flip,law,change⟩ := flips port x coins
  let u (w : Draw V n) := mask port w.1 w.2
  let ws := rs.map (Prod.mk x)
  let M := wrong port left right report
  let E w := js.countP (M w) ≤ e ∧ w.1 = x
  have pos : 0 < hits ws E := Nat.pos_of_mul_pos_left (Nat.lt_of_le_of_lt (Nat.zero_le _) high)
  obtain ⟨bad,len,rich⟩ := frequent_patterns (ws := ws) (u := u) (k := 4) (E := E)
    flip law change enough high
  obtain ⟨keep,distinct',_,kept,ok⟩ := reliable js nd M (fun _ h => h.1) (2*rate) pos
  obtain ⟨l,uniq,stay,count,live⟩ := Parents.remove_incident keep distinct' bad incident degree
  have good (i) (hi : i ∈ l) : left i ∉ bad ∧ right i ∉ bad :=
    ⟨fun h => live i hi _ h (covers i _ (.inl rfl)),fun h => live i hi _ h (covers i _ (.inr rfl))⟩
  have val (w) (i) (ok : M w i ≠ true) :
      trace C feed X w (pin i) = !(u w (left i) && u w (right i)) := by
    exact (congrFun (wired w) i).trans (byContradiction (fun h => ok (decide_eq_true h)))
  have pair (i) (hi : i ∈ l) (j) (hj : j ∈ l) (r : V → Bool) :
      ∃ w, w.1 = x ∧ trace C feed X w (pin i) = !(r (left i) && r (right i)) ∧
        trace C feed X w (pin j) = !(r (left j) && r (right j)) := by
    have often := rich [left i,right i,left j,right j] (by simp)
      (by simp [(good i hi).1,(good i hi).2,(good j hj).1,(good j hj).2]) r
    obtain ⟨w,hw,a,b⟩ := clean_test M [i,j] (by simp) (by decide : 0 < 2)
      (by simp [ok i (stay hi),ok j (stay hj)]) _ often
    refine ⟨w,hw.2,?_,?_⟩
    · rw [val w i (b _ (by simp)),a _ (by simp),a _ (by simp)]
    · rw [val w j (b _ (by simp)),a _ (by simp),a _ (by simp)]
  have different (i) (hi : i ∈ l) (j) (hj : j ∈ l)
      (eq : ∀ w, trace C feed X w (pin i) = trace C feed X w (pin j)) : i = j := by
    obtain ⟨w,_,a,b⟩ := pair i hi j hj (fun v => decide (v = left i ∨ v = right i))
    have h := a.symm.trans ((eq w).trans b)
    simp at h
    exact (distinct i j (or_iff_not_imp_left.mpr h.1) (or_iff_not_imp_left.mpr h.2)).symm
  have zeros (i) (hi : i ∈ l) (j) (hj : j ∈ l) :
      ∃ w, trace C feed X w (pin i) = false ∧ trace C feed X w (pin j) = false := by
    obtain ⟨w,_,h⟩ := pair i hi j hj (fun _ => true)
    exact ⟨w,h⟩
  have possible (i) (hi : i ∈ l) (a : Ports V n)
      (eq : ∀ w, trace C feed X w (pin i) = X w a) : a ∈ bad.map Sum.inr := by
    cases a with
    | inl j =>
      obtain ⟨w,hw,h,_⟩ := pair i hi i hi (fun _ => true)
      obtain ⟨z,hz,k,_⟩ := pair i hi i hi (fun _ => false)
      have diff : X w (.inl j) = X z (.inl j) := by simp [X,hw,hz]
      rw [← eq,← eq,h,k] at diff
      contradiction
    | inr v =>
      apply List.mem_map_of_mem
      apply byContradiction
      intro hv
      let r (t : V) := if t = v then raw x (port v) else false
      have often := rich [v,left i,right i] (by simp)
        (by simp [hv,(good i hi).1,(good i hi).2]) r
      obtain ⟨w,hw,h,correct⟩ := clean_test M [i,i] (by simp) (by decide : 0 < 2)
        (by simp [ok i (stay hi)]) _ often
      have off := h v (by simp)
      simp [u,mask,hw.2,r] at off
      have zero : (r (left i) && r (right i)) = false := by
        by_cases a : left i = v
        · have ne : right i ≠ v := fun h => apart i (a.trans h.symm)
          simp [r,ne]
        · simp [r,a]
      have f := (val w i (correct _ (by simp))).symm.trans (eq w)
      rw [h _ (by simp),h _ (by simp),zero] at f
      change true = w.2 v at f
      rw [← f] at off
      cases e : raw x (port v) <;> simp [e] at off
  obtain ⟨layer,sz,nd',rest⟩ := layer_of_outputs (C := C) (feed := feed) (X := X)
    l uniq pin _ different zeros possible
  rw [List.length_map] at sz
  have := Nat.mul_le_mul_right Δ len
  refine ⟨layer,?_,nd',rest⟩
  rw [Nat.mul_succ]
  omega


/-- All private outputs on all inputs, with no matching assumption in
    the conclusion. It suffices that the report is often close. -/
theorem negative_transfer (data : 0 < xs.length)
    (room : C.computedGates.length ≤ (js.length-(4*d*(Δ+1)+2*rate*e))+s)
    (hc : 1 ≤ b.cLoc) (hk : 2 ≤ b.kLoc)
    (work : 3*s+q ≤ b.cTot) (bits : 2*(3*s+q) ≤ b.kTot) (read : Fin q → C.Gate) :
    InformationalSimplicity (pairs xs rs) Prod.fst xs raw b (fun _ => True)
      (fun w => trace C feed X w ∘ read) := by
  obtain ⟨layer,sz,uniq,gates,zeros⟩ := negative_layer port left right apart distinct incident
    degree covers js nd coins enough tail pin report wired large
  have pos := List.length_pos_of_mem (coins.full (fun _ => false))
  have : Nonempty (Ports V n) := ⟨.inl (.inr false)⟩
  exact layer_transfer (C := C) (s := s) layer uniq gates zeros (by omega)
    (inputs data pos hc hk) hc hk (by omega) (by omega) read

end Verity.Transfer.EdgeProducts
