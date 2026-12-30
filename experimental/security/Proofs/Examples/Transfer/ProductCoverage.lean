module

public import security.Proofs.Examples.Transfer.HiddenProduct
public import security.Proofs.Protocols.Replacement

/-! How much security is lost by checking a subset of the products?
    For the private task in OneCold, the chance of omitting a particular
    coordinate controls the answer, up to a factor 4/3 and the
    full-report term. The private readout may see the sample. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.OneCold
open Verity Program InputComplexity Classical SPOT
variable {m k s a : Nat} {rs : List (R m)}
  {C : CircuitDescription BitOp} {samples : List (List (Fin m))}

def correctOn (w : W m) (js : List (Fin m)) (report : Fin m → Bool) :=
  ∀ i ∈ js, report i = product w i

/-- When the hidden index is the only erroneous product, success
    is exactly conditional on omitting it. -/
theorem Hidden.sampled (coins : Uniform rs)
    (same : ∀ i, hits samples (fun js => i ∉ js) = a) :
    4 * hits (pairs (pairs (List.finRange m) rs) samples)
      (fun p => correctOn p.1 p.2 (bits p.1) ∧ Q p.1.1 (value p.1)) =
        3 * (pairs (List.finRange m) rs).length * a := by
  have eq (w : W m) (js : List (Fin m)) :
      (correctOn w js (bits w) ∧ Q w.1 (value w)) ↔
      (Q w.1 (value w) ∧ w.1 ∉ js) :=
    ⟨fun h => ⟨h.2, fun mem => conflict w h.2 (h.1 _ mem)⟩,
     fun h => ⟨fun i hi => outside w (fun e => h.2 (e ▸ hi)),h.1⟩⟩
  simp only [eq]
  rw [count_rows,← rate coins, Nat.mul_assoc]
  apply congrArg (4 * ·)
  generalize pairs (List.finRange m) rs = ws
  induction ws with
  | nil => simp [hits]
  | cons w ws ih =>
    simp only [List.map_cons,List.sum_cons,hits,List.countP_cons,decide_eq_true_eq] at ih ⊢
    rw [ih]
    by_cases h : Q w.1 (value w)
    · have n := same w.1
      simp only [hits] at n
      simp only [h,true_and,ite_true,Nat.add_mul,Nat.one_mul,Nat.add_comm]
      congr 1
      refine Eq.trans ?_ n
      exact List.countP_congr (fun _ _ => by rw [Bool.eq_iff_iff]; simp)
    simp [h]

/-- For any fixed report, split the successes according to whether
    the report is entirely correct. Choose one error before sampling. -/
theorem sampled_product (coins : Uniform rs) (cap : C.computedGates.length ≤ 2*m+s)
    (feed : C.Gate → Port m) (pin : Fin m → C.Gate)
    (read : List (Fin m) → Cell m 2 → C.Gate)
    (coverage : ∀ i, hits samples (fun js => i ∉ js) ≤ a) :
    Task.Joint (pairs (pairs (List.finRange m) rs) samples) (fun p => p.1.1)
      (fun p => correctOn p.1 p.2 (trace C feed X p.1 ∘ pin))
      (fun p => trace C feed X p.1 ∘ read p.2) Q
      ((2*s+243)*samples.length + m*a) (m*samples.length) := by
  let ws := pairs (List.finRange m) rs
  let good (w : W m) := trace C feed X w ∘ pin = product w
  let pass (w : W m) (js) := correctOn w js (trace C feed X w ∘ pin)
  let task (w : W m) (js) := Q w.1 (trace C feed X w ∘ read js)
  let full (p : W m × List (Fin m)) := good p.1 ∧ task p.1 p.2
  let wrong (p : W m × List (Fin m)) := ¬good p.1 ∧ pass p.1 p.2
  have part : hits (pairs ws samples) (fun p => pass p.1 p.2 ∧ task p.1 p.2) ≤
      hits (pairs ws samples) full + hits (pairs ws samples) wrong :=
    hits.split _ (fun p h => if g : good p.1 then .inl ⟨g,h.2⟩ else .inr ⟨g,h.1⟩)
  have exactBound : m * hits (pairs ws samples) full ≤
      samples.length * ((2*s+243)*ws.length) := by
    rw [swap]
    have h := bound_rows samples ws (fun p => full p.swap) (fun _ => True)
      m ((2*s+243)*ws.length) (by
        intro js _
        rw [ite_true]
        exact scaling coins cap feed pin (read js))
    simpa [hits] using h
  have other : hits (pairs ws samples) wrong ≤ ws.length * a := by
    have h := bound_rows ws samples wrong (fun _ => True) 1 a (by
      intro w _
      rw [ite_true,Nat.one_mul]
      by_cases ok : good w
      · simp [hits,wrong,ok]
      obtain ⟨i,ne⟩ := Classical.not_forall.mp (mt funext ok)
      exact Nat.le_trans (hits.mono _ (fun js h mem => ne (h.2 i mem))) (coverage i))
    simpa [hits] using h
  unfold Task.Joint Security.Sound
  refine Nat.le_trans (Nat.mul_le_mul_left _ part) ?_
  rw [Nat.mul_add (m*_),Nat.mul_comm m, Nat.mul_assoc samples.length, Nat.mul_assoc samples.length]
  rw [pairs_length ws samples,Nat.add_mul]
  apply Nat.add_le_add
  · exact Nat.le_trans (Nat.mul_le_mul_left _ exactBound) (Nat.le_of_eq (by ac_rfl))
  · exact Nat.le_trans (Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _ other)) (Nat.le_of_eq (by ac_rfl))

private theorem others (i : Fin m) :
    (List.finRange m).countP (fun j => decide (j ≠ i)) = m-1 := by
  have h := List.length_eq_countP_add_countP (fun j => decide (j = i)) (l := List.finRange m)
  have one : (List.finRange m).countP (fun j => decide (j = i)) = 1 := by
    have eq : (List.finRange m).count i = 1 := by rw [(List.nodup_finRange m).count]; simp
    rw [List.count_eq_countP] at eq
    refine Eq.trans ?_ eq
    exact List.countP_congr (fun _ _ => by rw [Bool.eq_iff_iff]; simp)
  rw [List.length_finRange,one] at h
  rw [show m-1 = (List.finRange m).countP (fun a => decide (¬decide (a = i) = true)) by omega]
  exact List.countP_congr (fun _ _ => by rw [Bool.eq_iff_iff]; simp)

theorem replacement (i : Fin m) :
    hits (draws (List.finRange m) k) (fun js => i ∉ js) = (m-1)^k := by
  rw [hits.count _ (fun js => js.all (fun j => decide (j ≠ i))) (by
    intro js; simp [List.all_eq_true]; grind),draws_count,others]

theorem without_replacement (i : Fin m) :
    hits (subsets k (List.finRange m)) (fun js => i ∉ js) = SPOT.choose (m-1) k := by
  rw [hits.count _ (fun js => js.all (fun j => decide (j ≠ i))) (by
    intro js; simp [List.all_eq_true]; grind),subsets_count,others]

end Verity.Transfer.OneCold
