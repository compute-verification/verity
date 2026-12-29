module

public import security.Proofs.Protocols.Replacement
public import security.Proofs.Transfer.Cover

/-! From two-stage coverage to a bound on accepted harmful error sets.
    A separate comparison handles the tolerable sets. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Verity Security Classical

variable {A R B W : Type} {n : B → Nat} {sampler : SPOT.SamplingDesign A R n}
  {first : List A} {second : List R} {harmful : (B → Bool) → Prop} {ε : ErrorRate}
  {ws : List W} {err scale : Nat}

/-- Which parents are incorrect is fixed before either draw. Incorrect
    children may depend on stage one. The exceptional event may depend on
    both draws, and is measured over the entire experiment. -/
theorem sampled {accept : W → A × R → Prop}
    (coverage : Coverage sampler first second harmful ε)
    (M : W → B → Bool) (bad : W → A → (b : B) → Fin (n b) → Prop)
    (forced : ∀ w, ∀ a ∈ first, ∀ b ∈ sampler.stageOne a,
      M w b = true → ∃ k, bad w a b k)
    (exception : W → A × R → Prop)
    (checked : ∀ w z, accept w z → ¬exception w z →
      Selected sampler z (fun b k => ¬bad w z.1 b k))
    (error : scale * hits (pairs ws (pairs first second)) (fun p => exception p.1 p.2)
      ≤ err * (pairs ws (pairs first second)).length) :
    AcceptedOutside ws (pairs first second) accept (fun _ => id)
      (fun _ w => ¬harmful (M w)) (ε.numerator*scale + err*ε.denominator)
      (ε.denominator*scale) := by
  let zs := pairs first second
  let safe (p : W × A × R) := accept p.1 p.2 ∧ ¬exception p.1 p.2 ∧ harmful (M p.1)
  have test (w : W) :
      ε.denominator * hits zs (fun z => safe (w,z)) ≤ ε.numerator * zs.length := by
    by_cases h : harmful (M w)
    · have ct : hits zs (fun z => safe (w,z)) ≤ ε.allowance zs.length :=
        Nat.le_trans (hits.mono _ (fun z ok => checked w z ok.1 ok.2.1))
          (coverage.2.2 _ h (bad w) (forced w))
      rw [Nat.mul_comm,Nat.mul_comm ε.numerator]
      exact Nat.le_trans (Nat.mul_le_mul_right _ ct) (Nat.div_mul_le_self _ _)
    · simp [safe,h,hits]
  have main := bound_rows ws zs safe (fun _ => True) ε.denominator
    (ε.numerator*zs.length) (fun w _ => by rw [ite_true]; exact test w)
  have upper : ε.denominator * hits (pairs ws zs) safe ≤ ε.numerator * (pairs ws zs).length := by
    simpa [hits,Nat.mul_left_comm] using main
  apply add_errors _ upper error
  apply hits.split
  intro p h
  exact if e : exception p.1 p.2 then .inr e else .inl ⟨h.1,e,not_not.mp h.2⟩

open SPOT InputComplexity

variable {Z H J Y D P : Type} {xs : List P} {hs : List H} {data : P → D → Bool}
  {b : Cost} {Q : P → (Y → Bool) → Prop} {task : W → P}
  {α δ den k ℓ : Nat}

/-- If at least ℓ of N coordinates are correct, exactly k of them can
    be chosen in at least choose ℓ k ways. A transfer for any fixed
    k coordinates suffices. The k-subsets here are a counting argument,
    independent of which positions the verifier actually samples. -/
theorem joint_from_survivors {accept : W → H → Prop} {view : W → H → Z}
    {out : Z → W → Y → Bool} {M : Z → W → Prop}
    (independent : IndependentView hs view)
    (error : AcceptedOutside ws hs accept view M err scale)
    (ids : List J) (nd : ids.Nodup) (good : Z → W → J → Bool)
    (enough : ∀ z w, M z w → ℓ ≤ ids.countP (good z w))
    (ban : Task.Hard xs (Within data · b) Q δ den)
    (simple : ∀ z, ∀ js : List J, js.Nodup → js.length = k → js ⊆ ids →
      let E := fun w => ∀ j ∈ js, good z w j = true
      α * ws.length < den * hits ws E →
      InformationalSimplicity ws task xs data b E (out z)) :
    Task.Joint (pairs ws hs) (fun p => task p.1) (fun p => accept p.1 p.2)
      (fun p => out (view p.1 p.2) p.1)
      Q (choose ids.length k * max α δ * scale + err*(choose ℓ k*den))
        (choose ℓ k*den*scale) := by
  let part (z : Z) (js : List J) (w : W) := ∀ j ∈ js, good z w j = true
  have covers (z : Z) (w : W) (ok : M z w) : choose ℓ k ≤
      hits (subsets k ids) (fun js => part z js w) := by
    rw [hits.count _ (fun js => js.all (good z w)) (fun js => by simp [part,List.all_eq_true]),
      subsets_count]
    exact choose_mono (enough z w ok) k
  have h := joint_by_cover (out := out) (task := task) (α := α) independent error
    (subsets k ids) part covers ban (fun z js mem =>
      let info := subsets_spec nd mem
      simple z js info.1 info.2.1 info.2.2)
  rwa [subsets_length] at h


/-- Acceptance with more than e incorrect positions is rare, regardless
    of whether task hardness applies to all inputs or only on agreement. -/
theorem audit_from_coverage {e h : Nat} {ids : List B} {zs : List (List B)}
    (coverage : Coverage (allChildren (fun _ : B => 1)) zs [()]
      (fun M => e < ids.countP M) ⟨1,2^h⟩)
    (wrong : W → B → Bool) :
    AcceptedOutside ws (pairs zs [()])
      (fun w z => ∀ j ∈ z.1, wrong w j ≠ true) (fun _ => id)
      (fun _ w => ¬e < ids.countP (wrong w)) 1 (2^h) := by
  let bad (w : W) (_ : List B) (j : B) (_ : Fin 1) := wrong w j = true
  let accept (w : W) (z : List B × Unit) := ∀ j ∈ z.1, wrong w j ≠ true
  have outside := sampled (ws := ws) (accept := accept) (scale := 1) (err := 0)
    coverage wrong bad (fun _ _ _ _ _ h => ⟨0,h⟩) (fun _ _ => False)
    (fun w z ok _ => selected_all.mpr (fun j hj _ => ok j hj)) (by simp [hits])
  simpa [accept] using outside

theorem audit_error {e r h : Nat} (ids : List B)
    (pos : 0 < ids.length) (enough : ids.length ≤ r*(e+1)) (security : 0 < h)
    (wrong : W → B → Bool) :
    AcceptedOutside ws (pairs (draws ids (r*h)) [()])
      (fun w z => ∀ j ∈ z.1, wrong w j ≠ true) (fun _ => id)
      (fun _ w => ¬e < ids.countP (wrong w)) 1 (2^h) :=
  audit_from_coverage (coverage_repeated (fun _ => 1) ids pos e r h enough security) wrong

/-- Sample r*h positions of a fixed report, with replacement. Every
    selected position is checked exactly. Either acceptance is rare
    or the entire private output is simple enough to apply task hardness.
    The prover may choose its private readout after seeing the sample. -/
theorem audit {e r h : Nat} (ids : List B)
    (pos : 0 < ids.length) (enough : ids.length ≤ r*(e+1)) (security : 0 < h)
    (wrong : W → B → Bool) (out : List B × Unit → W → Y → Bool)
    (ban : Task.Hard xs (Within data · b) Q 1 (2^h))
    (transfer : ws.length < 2^h * hits ws (fun w => ids.countP (wrong w) ≤ e) →
      ∀ z, InformationalSimplicity ws task xs data b (fun _ => True) (out z)) :
    let runs := pairs ws (pairs (draws ids (r*h)) [()])
    2^h * hits runs (fun p => ∀ j ∈ p.2.1, wrong p.1 j ≠ true) ≤ 2 * runs.length ∨
    2^h * hits runs (fun p => Q (task p.1) (out p.2 p.1)) ≤ runs.length := by
  have outside := audit_error (ws := ws) ids pos enough security wrong
  have main := either_rare (task := task) (out := out) (α := 1) outside ban (by
    intro high
    rw [Nat.one_mul] at high
    exact transfer (Nat.lt_of_lt_of_le high
      (Nat.mul_le_mul_left _ (hits.mono _ (fun _ h => Nat.le_of_not_gt h)))))
  intro runs
  rcases main with pass|win
  · left
    simp only [Nat.one_mul] at pass
    rw [Nat.mul_assoc,← Nat.two_mul,Nat.mul_comm 2,Nat.mul_assoc] at pass
    exact Nat.le_of_mul_le_mul_left pass (Nat.pow_pos (by decide))
  · right
    rwa [Nat.one_mul] at win

/-- Fixed report, independent audit. The private answer may use the
    audit tape. If both errors are at most 2^(-a), add them once. -/
theorem joint_after_audit {a : Nat} {check : W → H → Prop} {E : W → Prop}
    (error : AcceptedOutside ws hs check (fun _ => id) (fun _ => E) 1 (2^a))
    (win : H → W → Prop)
    (bound : ∀ z, 2^a * hits ws (fun w => E w ∧ win z w) ≤ ws.length) :
    2^a * hits (pairs ws hs) (fun p => check p.1 p.2 ∧ win p.2 p.1) ≤
      2 * (pairs ws hs).length := by
  have res := lift_bound (win := win) (num := 1) (den := 2^a)
    ⟨id,fun _ _ => rfl⟩ error (by simpa using bound)
  simp only [Nat.one_mul,← Nat.two_mul,Nat.mul_assoc] at res
  apply Nat.le_of_mul_le_mul_left _ (Nat.pow_pos (a := 2) (n := a) (by decide))
  rw [Nat.mul_left_comm (2^a) 2]
  exact res

end Verity.Transfer
