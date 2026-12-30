module

public import evidence.Proofs.Training.Bounds

/-! Count the event that one learner hits a target at a given price.
    Each argument may discard different exceptional trials. No challenge
    independence or multiplication of success probabilities is required. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Learning
open Accounting
variable {Op : Nat → Type} {eval : ∀ {k}, Op k → Bits k → Bool}
  {d g b N A δw δi : Nat} {y : Trial d → Bits d}
  {one E F : Trial d → Prop}

private theorem add_misses {W : Type} {ok covered success : W → Prop} {δ B : Nat}
    {runs : List W} (miss : hits runs (fun w => ok w ∧ ¬covered w) ≤ δ)
    (bound : hits runs (fun w => covered w ∧ success w) ≤ B) :
    hits runs (fun w => ok w ∧ success w) ≤ δ+B := by
  apply Nat.le_trans (hits.split runs ?_) (Nat.add_le_add miss bound)
  intro w h
  by_cases a : covered w
  · exact .inr ⟨a,h.2⟩
  · exact .inl ⟨h.1,a⟩

/-- The same actual answer y in both arguments. E and F need not coincide.
    For a per-run budget, take one to include meeting the price cap. -/
theorem joint_success (work : reconstructible eval E y g b)
    (link : commonRecord F (fun w => predict (y w)) N A)
    (missWork : hits (trials d) (fun w => one w ∧ ¬E w) ≤ δw)
    (missLink : hits (trials d) (fun w => one w ∧ ¬F w) ≤ δi) :
    hits (trials d) (fun w => one w ∧ learned w.2 (predict (y w))) ≤
      min (δw + 2^64 * (2^d * 2^((d+g+b)/2))) (δi + N*A*2^d) :=
  Nat.le_min.mpr ⟨add_misses missWork work.bound,add_misses missLink link.bound⟩

/-- The prohibited class is specified without reference to the verdict.
    A refusal only needs to be charged when the price and target are met. -/
theorem exclude_cheap (cost : Trial d → Nat) (budget allowed required refusals : Nat)
    (work : reconstructible eval E y g b)
    (link : commonRecord F (fun w => predict (y w)) N A)
    (missWork : hits (trials d) (fun w => (one w ∧ cost w ≤ budget) ∧ ¬E w) ≤ δw)
    (missLink : hits (trials d) (fun w => (one w ∧ cost w ≤ budget) ∧ ¬F w) ≤ δi)
    (refused : hits (trials d) (fun w => ¬one w ∧ cost w ≤ budget ∧
      target allowed w.2 (predict (y w))) ≤ refusals)
    (margin : 4*allowed < 2^d)
    (gap : min (δw + 2^64 * (2^d * 2^((d+g+b)/2))) (δi + N*A*2^d) +
      refusals < required) :
    ¬prohibited (trials d) (fun w f => cost w ≤ budget ∧ target allowed w.2 f)
      required True (fun w => predict (y w)) := by
  rintro ⟨_,enough⟩
  have limit := joint_success work link missWork missLink
  apply Nat.not_le_of_gt gap
  apply Nat.le_trans enough
  apply Nat.le_trans (hits.split _ ?_) (Nat.add_le_add limit refused)
  intro w ok
  by_cases pass : one w
  · exact .inl ⟨⟨pass,ok.1⟩,strict margin ok.2⟩
  · exact .inr ⟨pass,ok⟩

private theorem needed {success : Trial d → Prop}
    (limit : hits (trials d) success ≤ 2^64 * (2^d * 2^((d+g+b)/2)))
    (frequent : (trials d).length < 2 * hits (trials d) success) : d ≤ g+b := by
  have upper := Nat.lt_of_lt_of_le frequent (Nat.mul_le_mul_left 2 limit)
  rw [trial_size,Nat.mul_left_comm 2, Nat.mul_left_comm 2 (2^d), ← Nat.pow_succ'] at upper
  apply Classical.byContradiction
  intro h
  exact Nat.not_le_of_gt upper (Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _
    (Nat.pow_le_pow_right (by decide) (by omega))))

/-- One necessary condition uses only the work argument. -/
theorem reconstructible.necessary (work : reconstructible eval E y g b)
    (frequent : (trials d).length <
      2 * hits (trials d) (fun w => E w ∧ learned w.2 (predict (y w)))) :
    d ≤ g+b := needed work.bound frequent

/-- A choice among comparison circuits is stronger than a value read
    by one fixed circuit. Each branch can choose its own grouping of
    the outputs and its own free preprocessing of the two halves. -/
theorem branches {s : Nat} (choice : Trial d → Bits s)
    (each : ∀ i, reconstructible eval (fun w => E w ∧ choice w = i) y g b) :
    hits (trials d) (fun w => E w ∧ learned w.2 (predict (y w))) ≤
      2^64 * (2^d * 2^((d+g+(b+2*s))/2)) := by
  let count := 2^64 * (2^d * 2^((d+g+b)/2))
  have total (l : List (Bits s)) : (l.map (fun _ => count)).sum = l.length * count := by
    induction l with
    | nil => simp
    | cons i l ih => simp [ih,Nat.add_mul,Nat.add_comm]
  have lim := hits.union (trials d) (vectors s)
    (fun i w => (E w ∧ choice w = i) ∧ learned w.2 (predict (y w)))
    (fun _ => count) (fun i _ => (each i).bound)
  rw [total,size] at lim
  unfold count at lim
  rw [Nat.mul_left_comm (2^s),Nat.mul_left_comm (2^s),← Nat.pow_add,
    show s + (d+g+b)/2 = (d+g+(b+2*s))/2 by omega] at lim
  exact Nat.le_trans (hits.mono _ (fun w ok =>
    ⟨choice w,complete _,⟨ok.1,rfl⟩,ok.2⟩)) lim

theorem branches_necessary {s : Nat} (choice : Trial d → Bits s)
    (each : ∀ i, reconstructible eval (fun w => E w ∧ choice w = i) y g b)
    (frequent : (trials d).length <
      2 * hits (trials d) (fun w => E w ∧ learned w.2 (predict (y w)))) :
    d ≤ g+(b+2*s) := needed (branches choice each) frequent

/-- The other condition also covers nonlinear decoders and arbitrary
    record alphabets. It uses the joint ambiguity of the two services. -/
theorem commonRecord.necessary {f : Trial d → Bits d → Bool} (h : commonRecord F f N A)
    (frequent : (trials d).length <
      2 * hits (trials d) (fun w => F w ∧ learned w.2 (f w))) :
    2^(64+d) < 2*(N*A) := by
  have upper := Nat.lt_of_lt_of_le frequent (Nat.mul_le_mul_left 2 h.bound)
  rw [trial_size,← Nat.mul_assoc, ← Nat.pow_add, ← Nat.mul_assoc] at upper
  exact Nat.lt_of_mul_lt_mul_right upper

/-- The two arguments can have different failure sets. Keep refusals and
    all other trials in the denominator. -/
theorem majority (work : reconstructible eval E y g b)
    (link : commonRecord F (fun w => predict (y w)) N A)
    (missWork : hits (trials d) (fun w => one w ∧ ¬E w) ≤ δw)
    (missLink : hits (trials d) (fun w => one w ∧ ¬F w) ≤ δi)
    (frequent : (trials d).length + 2 * max δw δi <
      2 * hits (trials d) (fun w => one w ∧ learned w.2 (predict (y w)))) :
    d ≤ g+b ∧ 2^(64+d) < 2*(N*A) := by
  have enough (G : Trial d → Prop) (δ : Nat) (le : δ ≤ max δw δi)
      (miss : hits (trials d) (fun w => one w ∧ ¬G w) ≤ δ) :
      (trials d).length < 2 * hits (trials d) (fun w => G w ∧ learned w.2 (predict (y w))) := by
    have h := add_misses (success := fun w => learned w.2 (predict (y w))) miss (Nat.le_refl _)
    have lim := Nat.lt_of_lt_of_le frequent (Nat.mul_le_mul_left 2 h)
    rw [Nat.mul_add,Nat.add_comm (trials d).length] at lim
    exact Nat.lt_of_add_lt_add_left (Nat.lt_of_le_of_lt
      (Nat.add_le_add_right (Nat.mul_le_mul_left 2 le) _) lim)
  exact ⟨work.necessary (enough E δw (Nat.le_max_left ..) missWork),
    link.necessary (enough F δi (Nat.le_max_right ..) missLink)⟩

end Verity.Learning
