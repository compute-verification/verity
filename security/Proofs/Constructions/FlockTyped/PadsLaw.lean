import Proofs.Constructions.FlockTyped.ZerocheckPhase
import Proofs.Constructions.FlockTyped.RingSwitchMasked
import constructions.FlockTyped.Pads

/-! The pads' laws: every slot has its own pad; the reading of a covered response, at the pads, is the response; so the
zerocheck's, lincheck's and ring switch's checks on it, at the pads, are the checks in the clear; and the product row and
an equation routed through a sent number hold exactly where the plain equations do. -/
set_option autoImplicit false
namespace Constructions.FlockTyped

/-- **Every slot has its own pad.** -/
theorem Slot.index_injective {S : Constraints} : Function.Injective (Slot.index (S := S)) := by
  intro s s' e
  have e := congrArg Fin.val e
  cases s <;> cases s' <;> simp [Slot.index, Fin.ext_iff] at e ⊢ <;> omega

section over
variable {Digest E A B C : Type} {S : Constraints}

theorem laneOver_over (f₁ : Slot S → A → B) (g₁ : A → B) (f₂ : Slot S → B → C) (g₂ : B → C) (j : Nat) (s : Said A) :
    laneOver f₂ g₂ j (laneOver f₁ g₁ j s) = laneOver (fun t => f₂ t ∘ f₁ t) (g₂ ∘ g₁) j s := by
  by_cases h : j < firstLanes S.m <;> simp [laneOver, h, Wide.map]

theorem Fold.map_map (g₁ : A → B) (g₂ : B → C) (f : Fold Digest A) : (f.map g₁).map g₂ = f.map (g₂ ∘ g₁) := by
  simp [Fold.map, Wide.map, Function.comp_def]

/-- Two passes slot by slot are one. -/
theorem RepetitionResponse.over_over (f₁ : Slot S → A → B) (g₁ : A → B) (f₂ : Slot S → B → C) (g₂ : B → C)
    (m : RepetitionResponse Digest E A S) :
    (m.over f₁ g₁).over f₂ g₂ = m.over (fun t => f₂ t ∘ f₁ t) (g₂ ∘ g₁) := by
  obtain ⟨⟨_, _, _, _, _⟩, ⟨_, _⟩, _, ⟨_, _, folds, _, _⟩⟩ := m
  simp only [RepetitionResponse.over, OpeningResponse.over, laneOver_over, Function.comp_def]
  congr 2
  · cases folds with
    | nil => rfl
    | cons f₀ rest =>
      simp only [List.map_map, List.mapIdx_mapIdx]
      congr 1
      · simp only [Fold.map, Wide.map, List.map_map]
        congr 1
        exact List.mapIdx_eq_mapIdx_iff.mpr fun j _ => laneOver_over _ _ _ _ (j + 1) _
      · exact List.map_congr_left fun f _ => (Fold.map_map _ _ f).trans rfl
  · simp [Wide.map]
  · simp

/-- A pass that leaves every number is none. -/
theorem RepetitionResponse.over_id (m : RepetitionResponse Digest E A S) : m.over (fun _ x => x) id = m := by
  obtain ⟨⟨_, _, _, _, _⟩, ⟨_, _⟩, _, ⟨_, _, folds, _, _⟩⟩ := m
  simp only [RepetitionResponse.over, OpeningResponse.over]
  congr 2
  · simp [laneOver, Wide.map]
  · cases folds with
    | nil => rfl
    | cons f₀ rest =>
      have lane : ∀ j (s : Said A), laneOver (S := S) (fun _ x => x) id j s = s := fun j s => by
        by_cases h : j < firstLanes S.m <;> simp [laneOver, h, Wide.map]
      have fold : ∀ f : Fold Digest A, f.map id = f := fun f => by simp [Fold.map, Wide.map]
      have same : ∀ l : List (Said A), l.mapIdx (fun _ s => s) = l := fun l => List.ext_getElem (by simp) (by simp)
      have folds : List.map (Fold.map id) rest = rest := by
        conv_rhs => rw [← List.map_id rest]
        exact List.map_congr_left fun f _ => fold f
      simp only [lane, same, folds, fold]
  · simp [Wide.map]
  · simp

end over

section field
variable {Digest F : Type} [Field F] [CharP F 2] {S : Constraints}

/-- **The reading of a covered response, at the pads, is the response**, number by number. -/
theorem eval_read_cover (h : Fin (padCount S) → F) (m : RepetitionResponse Digest F F S) :
    (read (cover h m)).eval h = m := by
  unfold RepetitionResponse.eval read cover
  rw [RepetitionResponse.over_over, RepetitionResponse.over_over]
  convert RepetitionResponse.over_id m using 2
  · funext t x
    simp only [Function.comp_apply, eval_received, add_assoc, CharTwo.add_self_eq_zero, add_zero]
  · funext x
    simp [eval_sum, Affine.clear]

omit [CharP F 2] in
/-- The reading leaves the ring switch's slices as they are. -/
theorem read_ringSwitch (h : Fin (padCount S) → F) (m : RepetitionResponse Digest F F S) :
    (read (cover h m)).ringSwitch = m.ringSwitch := rfl

omit [CharP F 2] in
/-- The zerocheck's product, read: a and b received at their pads. -/
theorem read_product (skip : SkipDomain F) (pinned : Fin 7 → F) (m : RepetitionResponse Digest F F S)
    (c : ZerocheckCoins F S) :
    (checkZerocheck skip pinned S (read m).zerocheck c).2.a = Affine.received m.zerocheck.a (Slot.a : Slot S).index ∧
      (checkZerocheck skip pinned S (read m).zerocheck c).2.b = Affine.received m.zerocheck.b (Slot.b : Slot S).index :=
  ⟨rfl, rfl⟩

/-- **The zerocheck's check on the read cover**, at the pads, is its check on the response in the clear. -/
theorem read_checkZerocheck (skip : SkipDomain F) (pinned : Fin 7 → F) (h : Fin (padCount S) → F)
    (m : RepetitionResponse Digest F F S) (c : ZerocheckCoins F S) :
    let r := checkZerocheck skip pinned S (read (cover h m)).zerocheck c
    let r' := checkZerocheck skip pinned S m.zerocheck c
    r.1.z = r'.1.z ∧ r.1.ρ = r'.1.ρ ∧ r.1.outer = r'.1.outer ∧ r.1.a.eval h = r'.1.a ∧ r.1.b.eval h = r'.1.b ∧
      r.1.c.eval h = r'.1.c ∧ r.2.claim.eval h = r'.2.claim ∧ r.2.a.eval h = r'.2.a ∧ r.2.b.eval h = r'.2.b := by
  have e := masked_checkZerocheck skip pinned S (read (cover h m)).zerocheck c h
  have z : (⟨fun s => ((read (cover h m)).zerocheck.rowAB s).eval h, fun s => ((read (cover h m)).zerocheck.rowC s).eval h,
      fun i => (((read (cover h m)).zerocheck.rounds i).1.eval h, ((read (cover h m)).zerocheck.rounds i).2.eval h),
      (read (cover h m)).zerocheck.a.eval h, (read (cover h m)).zerocheck.b.eval h⟩ : ZerocheckResponse F S) =
      m.zerocheck := congrArg RepetitionResponse.zerocheck (eval_read_cover h m)
  rw [z] at e
  exact e

/-- **The lincheck's check on the read cover**, at the pads, is its check on the response in the clear, from the
    evaluations at the pads. -/
theorem read_checkLincheck (lagrange : F → Fin 64 → F) (ev : Evaluations F (Affine F (padCount S)) S)
    (h : Fin (padCount S) → F) (m : RepetitionResponse Digest F F S) (c : LincheckCoins F S) :
    let r := checkLincheck lagrange S ev (read (cover h m)).lincheck c
    let r' := checkLincheck lagrange S ⟨ev.z, ev.ρ, ev.outer, ev.a.eval h, ev.b.eval h, ev.c.eval h⟩ m.lincheck c
    r.1.value.eval h = r'.1.value ∧ r.1.skip = r'.1.skip ∧ r.1.point = r'.1.point ∧
      r.2.map (fun e => (e.1.eval h, e.2.eval h)) = r'.2 := by
  have e := masked_checkLincheck lagrange S ev (read (cover h m)).lincheck c h
  have l : (⟨fun i => (((read (cover h m)).lincheck.rounds i).1.eval h, ((read (cover h m)).lincheck.rounds i).2.eval h),
      fun s => ((read (cover h m)).lincheck.row s).eval h⟩ : LincheckResponse F S) = m.lincheck :=
    congrArg RepetitionResponse.lincheck (eval_read_cover h m)
  rw [l] at e
  exact e

omit [CharP F 2] in
/-- **The ring switch's check on the read cover**, at the pads, is its check in the clear. -/
theorem read_checkRingSwitch (p : Packing F) (cs : Fin S.claims → Claim F (Affine F (padCount S)) S)
    (h : Fin (padCount S) → F) (m : RepetitionResponse Digest F F S) (c : RingSwitchCoins F S) :
    let r := checkRingSwitch p S cs (read (cover h m)).ringSwitch c
    let r' := checkRingSwitch p S (fun i => (⟨(cs i).value.eval h, (cs i).skip, (cs i).point⟩ : Claim F F S))
      m.ringSwitch c
    r.1.total.eval h = r'.1.total ∧ r.1.basis = r'.1.basis ∧ r.2.map (fun e => (e.1.eval h, e.2.eval h)) = r'.2 :=
  masked_checkRingSwitch p S cs m.ringSwitch c h

omit [CharP F 2] in
/-- **The closed pads are closed**: h_ab = h_a·h_b and w = x·y. -/
theorem closePads_closed (h : Fin (padCount S) → F) :
    closePads S h (Slot.product : Slot S).index =
        closePads S h (Slot.a : Slot S).index * closePads S h (Slot.b : Slot S).index ∧
      closePads S h (Slot.w : Slot S).index =
        closePads S h (Slot.x : Slot S).index * closePads S h (Slot.y : Slot S).index := by
  have ne : ∀ s : Slot S, s ≠ .product → s ≠ .w → closePads S h s.index = h s.index := fun s p w => by
    simp only [closePads, Slot.index_injective.ne p, Slot.index_injective.ne w, ite_false]
  rw [ne .a (by simp) (by simp), ne .b (by simp) (by simp), ne .x (by simp) (by simp), ne .y (by simp) (by simp)]
  refine ⟨by simp [closePads], ?_⟩
  simp [closePads, Slot.index_injective.ne (show (Slot.w : Slot S) ≠ .product by simp)]

end field

/-! ## The product row and an equation routed through a sent number -/
section rows
variable {F : Type} [Field F] {k : ℕ}

/-- **The product row holds at closed pads exactly where the plain product does**: a and b received at pads ja and jb,
    and the pad at jab their product. -/
theorem row_holds (jab ja jb : Fin k) (a' b' : F) (claim : Affine F k) (h : Fin k → F) (closed : h jab = h ja * h jb) :
    let e := Product.row jab ⟨claim, .received a' ja, .received b' jb⟩
    e.1.eval h = e.2.eval h ↔ claim.eval h = (Affine.received a' ja).eval h * (Affine.received b' jb).eval h := by
  suffices s : (Product.row jab ⟨claim, .received a' ja, .received b' jb⟩).2.eval h =
      (Affine.received a' ja).eval h * (Affine.received b' jb).eval h by
    simp only [s]; rfl
  simp only [Product.row, eval_sum, Affine.received, add_mul, Finset.sum_add_distrib, ite_mul, one_mul,
    zero_mul, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ite_true, closed]
  ring

/-- **An equation routed through y holds** exactly where the equation holds and y is its common value, at any reading
    `v` of the numbers. -/
theorem through_holds {A B : Type} (v : A → B) (y : A) (e : Equation A) :
    (v (through y e).1.1 = v (through y e).1.2 ∧ v (through y e).2.1 = v (through y e).2.2) ↔
      (v e.1 = v e.2 ∧ v y = v e.2) := by
  simp only [through]
  constructor
  · rintro ⟨a, b⟩; exact ⟨b.trans a.symm, a.symm⟩
  · rintro ⟨a, b⟩; exact ⟨b.symm, a.trans b.symm⟩

end rows

end Constructions.FlockTyped
