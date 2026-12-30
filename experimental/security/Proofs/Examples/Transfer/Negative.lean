module

public import security.Proofs.Transfer.Layer
public import security.Proofs.Examples.Transfer.RobustProducts

/-! A report of negated binary products may contain different errors
on every draw. Each local test uses at most four masked operands.
The comparison circuit can recover any q private wires on all draws. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.EdgeProducts
open Verity Program InputComplexity FullHash Classical

variable {V J : Type} {n maxDegree d e rate q s num den factor : Nat}
  {C : CircuitDescription BitOp} {feed : C.Gate → Ports V n}
  {xs : List (Bits n)} {rs : List (V → Bool)} {b : Cost}
  (port : V → Fin n ⊕ Bool) (left right : J → V)

def wrong (report : Draw V n → J → Bool) (w : Draw V n) (i : J) :=
  mismatch (fun a j => !(T port left right a j)) report w i

variable (apart : ∀ i, left i ≠ right i)
  (distinct : ∀ i j, (left j = left i ∨ left j = right i) →
    (right j = left i ∨ right j = right i) → j = i)
  (incident : V → List J) (degree : ∀ v, (incident v).length ≤ maxDegree)
  (covers : ∀ j v, left j = v ∨ right j = v → j ∈ incident v)
  (js : List J) (nd : js.Nodup)
  (coins : PatternBound rs id (4*(d+1)) factor)
  (enough : 1 < rate)
  (tail : den * ((15*rate)^(d+1)*factor) ≤ num * (16*(rate-1))^(d+1))
  (pin : J → C.Gate) (report : Draw V n → J → Bool)
  (wired : ∀ w, trace C feed X w ∘ pin = report w)
  (large : num * (pairs xs rs).length < den * hits (pairs xs rs)
    (fun w => js.countP (wrong port left right report w) ≤ e))
include apart distinct degree covers nd coins enough tail wired large

/-- A gate lower bound and the structural fact needed for transfer.
    Each discarded operand touches at most maxDegree products. Erroneous
    products cost a separate 2*rate*e positions regardless of maxDegree. -/
theorem negative_layer :
    ∃ layer : List C.Gate, js.length - (4*d*maxDegree+2*rate*e) ≤ layer.length ∧ layer.Nodup ∧
      (∀ p ∈ layer, C.computed p = true) ∧
      ∀ p ∈ layer, ∀ u ∈ layer, ∃ w, trace C feed X w p = false ∧ trace C feed X w u = false := by
  obtain ⟨bad,l,F,uniq,count,good,raw,rich⟩ :=
    local_tests (d := d) (k := 4) (m := 2) (rate := rate) (e := e) port left right
      incident degree covers js nd coins (by decide) enough tail _ report large
  let u (w : Draw V n) := mask port w.1 w.2
  have val (w) (i) (ok : report w i = !(T port left right w i)) :
      trace C feed X w (pin i) = !(mask port w.1 w.2 (left i) && mask port w.1 w.2 (right i)) :=
    (congrFun (wired w) i).trans ok
  have pair (i) (hi : i ∈ l) (j) (hj : j ∈ l) (r : V → Bool) :
      ∃ w, F w ∧ trace C feed X w (pin i) = !(r (left i) && r (right i)) ∧
        trace C feed X w (pin j) = !(r (left j) && r (right j)) := by
    obtain ⟨w,hw,a,b⟩ := rich [left i,right i,left j,right j] (by simp)
      (by simp [(good i hi).1,(good i hi).2,(good j hj).1,(good j hj).2])
      [i,j] (by simp) (by simp [hi,hj]) r
    refine ⟨w,hw,?_,?_⟩
    · simp only at a
      rw [val w i (b _ (by simp)),a (left i) (by simp),a (right i) (by simp)]
    · simp only at a
      rw [val w j (b _ (by simp)),a (left j) (by simp),a (right j) (by simp)]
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
      (eq : ∀ w, trace C feed X w (pin i) = X w a) : False := by
    obtain ⟨v,free,same⟩ := raw i hi a
    have probe (r : V → Bool) :
        ∃ w, F w ∧ u w v = r v ∧ X w a = !(r (left i) && r (right i)) := by
      obtain ⟨w,hw,h,correct⟩ := rich [v,left i,right i] (by simp)
        (by simp [free,(good i hi).1,(good i hi).2]) [i,i] (by simp) (by simp [hi]) r
      refine ⟨w,hw,h v (by simp),?_⟩
      simp only at h
      rw [← eq,val w i (correct _ (by simp)),h (left i) (by simp),h (right i) (by simp)]
    obtain ⟨w,hw,x,p⟩ := probe (fun _ => true)
    obtain ⟨z,hz,y,q⟩ := probe (fun t => decide (t = v))
    have f := p.symm.trans ((same w z hw hz (x.trans (y.trans (by simp)).symm)).trans q)
    simp at f
    exact False.elim (apart i (f.1.trans f.2.symm))
  exact ⟨l.map pin,by rw [List.length_map]; omega,
    layer_of_outputs (C := C) (feed := feed) (X := X) l uniq pin different zeros possible⟩

/-- All private outputs on all inputs, with no matching assumption in
    the conclusion. It suffices that the report is often close. -/
theorem negative_transfer
    (room : C.computedGates.length ≤ (js.length-(4*d*maxDegree+2*rate*e))+s)
    (hc : 1 ≤ b.cLoc) (hk : 2 ≤ b.kLoc)
    (work : 3*s+q ≤ b.cTot) (bits : 2*(3*s+q) ≤ b.kTot) (read : Fin q → C.Gate) :
    DistributionalComm (pairs xs rs) Prod.fst xs raw b (fun _ => True)
      (fun w => trace C feed X w ∘ read) := by
  obtain ⟨layer,sz,uniq,gates,zeros⟩ := negative_layer port left right apart distinct incident
    degree covers js nd coins enough tail pin report wired large
  have : Nonempty (Ports V n) := ⟨.inl (.inr false)⟩
  exact layer_transfer (C := C) (s := s) layer uniq gates zeros (by omega)
    (inputs_of_large large hc hk) hc hk (by omega) (by omega) read

end Verity.Transfer.EdgeProducts
