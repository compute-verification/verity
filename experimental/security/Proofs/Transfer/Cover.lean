module

public import security.Proofs.Transfer.Bound

/-! Use a family of overlapping comparisons. Each draw of interest
    must belong to at least h cases. Bound each case on the original
    experiment, even if the comparison needs a different circuit in
    each case. Multiplicity allows nonuniform weights. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program InputComplexity Classical

variable {W L A Y D H Z : Type} {ws : List W} {hs : List H} {xs : List A}
  {data : A → D → Bool} {Q : A → (Y → Bool) → Prop} {task : W → A}
  {α δ den h num err scale : Nat} {b : Cost}

theorem hits_of_witness {i : L} {labels : List L} {event : L → Prop}
    (mem : i ∈ labels) (ok : event i) : 1 ≤ hits labels event :=
  List.countP_pos_iff.mpr ⟨i,mem,decide_eq_true ok⟩

/-- Double-count pairs of a successful draw and a case covering it. -/
theorem count_by_cover (labels : List L) (event : W → Prop) (part : L → W → Prop)
    (covers : ∀ w, event w → h ≤ hits labels (fun i => part i w))
    (each : ∀ i ∈ labels, den * hits ws (part i) ≤ num) :
    (h*den) * hits ws event ≤ labels.length*num := by
  let both (p : W × L) := part p.2 p.1
  have lower : h * hits ws event ≤ hits (pairs ws labels) both := by
    clear each
    rw [count_rows]
    induction ws with
    | nil => simp [hits]
    | cons w l ih =>
      simp only [hits,List.countP_cons,List.map_cons,List.sum_cons,Nat.mul_add,decide_eq_true_eq] at ih ⊢
      by_cases ok : event w
      · have le := covers w ok
        change h ≤ hits labels (fun i => both (w,i)) at le
        simp only [hits] at le
        simp [ok]
        omega
      · simp [ok]
        omega
  have upper := bound_rows labels ws (fun p => both p.swap) (fun _ => True) den
    num (fun i mem => by rw [ite_true]; exact each i mem)
  rw [← swap ws labels both] at upper
  rw [Nat.mul_comm h den,Nat.mul_assoc]
  exact Nat.le_trans (Nat.mul_le_mul_left den lower) (by simpa [hits] using upper)

theorem bound_by_cover (labels : List L) (event : W → Prop) (part : L → W → Prop)
    (covers : ∀ w, event w → h ≤ hits labels (fun i => part i w))
    (each : ∀ i ∈ labels, den * hits ws (part i) ≤ num * ws.length) :
    (h*den) * hits ws event ≤ (labels.length*num) * ws.length := by
  rw [Nat.mul_assoc labels.length]
  exact count_by_cover labels event part covers each

/-- This bound applies to a task, after a transfer theorem has proved
    a comparison for each sufficiently large case. A comparator for
    one case need not recognize membership in that case. -/
theorem on_cover {out : W → Y → Bool} {M : W → Prop}
    (labels : List L) (part : L → W → Prop)
    (covers : ∀ w, M w → h ≤ hits labels (fun i => part i w))
    (ban : Task.Hard xs (Within data · b) Q δ den)
    (simple : ∀ i ∈ labels, α * ws.length < den * hits ws (part i) →
      InformationalSimplicity ws task xs data b (part i) out) :
    (h*den) * hits ws (fun w => M w ∧ Q (task w) (out w)) ≤
      labels.length * max α δ * ws.length := by
  apply bound_by_cover labels _ (fun i w => part i w ∧ Q (task w) (out w))
  · intro w ok
    exact Nat.le_trans (covers w ok.1) (hits.mono _ (fun i hi => ⟨hi,ok.2⟩))
  · exact fun i hi => on_matches ban (simple i hi)

/-- Count the acceptance error once, outside the cover. The actual
    readout may depend on the visible challenges, including a sample. -/
theorem joint_by_cover {accept : W → H → Prop} {view : W → H → Z}
    {out : Z → W → Y → Bool} {M : Z → W → Prop}
    (independent : IndependentView hs view)
    (error : AcceptedOutside ws hs accept view M err scale)
    (labels : List L) (part : Z → L → W → Prop)
    (covers : ∀ z w, M z w → h ≤ hits labels (fun i => part z i w))
    (ban : Task.Hard xs (Within data · b) Q δ den)
    (simple : ∀ z, ∀ i ∈ labels, α * ws.length < den * hits ws (part z i) →
      InformationalSimplicity ws task xs data b (part z i) (out z)) :
    Task.Joint (pairs ws hs) (fun p => task p.1) (fun p => accept p.1 p.2)
      (fun p => out (view p.1 p.2) p.1)
      Q (labels.length * max α δ * scale + err*(h*den)) (h*den*scale) :=
  lift_bound (win := fun z w => Q (task w) (out z w)) independent error
    (fun z => on_cover labels (part z) (covers z) ban (simple z))

end Verity.Transfer
