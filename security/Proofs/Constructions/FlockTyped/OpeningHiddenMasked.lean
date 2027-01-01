module

public import Proofs.Constructions.FlockTyped.MaskedLaw
public import constructions.FlockTyped.OpeningHiddenProver

/-! Masked Flock's opening check behind the pads (`masked_checkHidden`): run on forms in the pads, its hand-over
equations, at the pads, are those of the same check run on the numbers the forms stand for, and its last equation and
bit, which read no form, are the same. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped

variable {F : Type} [Field F] [Extension F] {k : ℕ} {Digest : Type}

/-- A number of K held as two forms, at the pads h. -/
def Wide.eval (a : Wide (Affine F k)) (h : Fin k → F) : Wide F := ⟨a.c0.eval h, a.c1.eval h⟩

def Said.eval (m : Said (Affine F k)) (h : Fin k → F) : Said F := (m.1.eval h, m.2.eval h)

/-- The masked response at the pads: its padded numbers' values. -/
def HiddenResponse.eval (r : HiddenResponse Digest F (Affine F k)) (h : Fin k → F) : HiddenResponse Digest F F :=
  ⟨r.value.eval h, r.first.eval h, r.lanes.map (Said.eval · h),
    ⟨r.handOver.e0.eval h, r.handOver.e1.eval h, r.handOver.blinded, r.handOver.padding⟩, r.after, r.folds, r.last, r.word⟩

variable (h : Fin k → F)

omit [Extension F] in
theorem weval_add (a b : Wide (Affine F k)) : (a + b).eval h = a.eval h + b.eval h := by
  show (⟨(a.c0 + b.c0).eval h, (a.c1 + b.c1).eval h⟩ : Wide F) = _
  rw [eval_add, eval_add]; rfl

theorem weval_times (a : Wide (Affine F k)) (r : Wide F) : (a * r).eval h = a.eval h * r := by
  show (⟨(a.c0 * r.c0 + a.c1 * r.c1 * (Extension.x : F)).eval h,
    ((a.c0 + a.c1) * (r.c0 + r.c1) + a.c0 * r.c0).eval h⟩ : Wide F) = _
  simp only [eval_add, eval_mul]; rfl

omit [Extension F] in
theorem weval_smul (a : Wide (Affine F k)) (s : F) : (a * s).eval h = a.eval h * s := by
  show (⟨(a.c0 * s).eval h, (a.c1 * s).eval h⟩ : Wide F) = _
  rw [eval_mul, eval_mul]; rfl

omit [Extension F] in
theorem weval_lift (a : Wide F) : (Wide.lift a : Wide (Affine F k)).eval h = Wide.lift a := by
  show (⟨((0 : Affine F k) + a.c0).eval h, ((0 : Affine F k) + a.c1).eval h⟩ : Wide F) = _
  rw [eval_hadd, eval_hadd, eval_zero]; rfl

theorem weval_lane (claim : Wide (Affine F k)) (m : Said (Affine F k)) (r : Wide F) :
    (lane claim m r).eval h = lane (claim.eval h) (m.eval h) r := by
  simp only [lane, update, weval_add, weval_times]; rfl

theorem weval_lanes : ∀ (s : Wide (Affine F k) × Said (Affine F k)) (ms : List (Said (Affine F k))) (rs : List (Wide F)),
    ((lanes s ms rs).1.eval h, (lanes s ms rs).2.eval h) = lanes (s.1.eval h, s.2.eval h) (ms.map (Said.eval · h)) rs
  | s, m :: ms, r :: rs => by
    simp only [lanes, List.map_cons, id]
    rw [weval_lanes (lane s.1 s.2 r, m) ms rs, weval_lane]
  | s, [], _ => by simp [lanes]
  | s, _ :: _, [] => by simp [lanes]

theorem eval_laneClaim (T : Affine F k) (r : HiddenResponse Digest F (Affine F k)) (c : OpeningCoins F) :
    (laneClaim T r c).eval h = laneClaim (T.eval h) (r.eval h) c := by
  have hb : ((begin T r.value r.first c.point c.batch).claim.1.eval h,
      (begin T r.value r.first c.point c.batch).claim.2.eval h) =
      (begin (T.eval h) (r.value.eval h) (r.first.eval h) c.point c.batch).claim := by
    simp only [begin, weval_add, weval_smul]
    show ((⟨T.eval h, (0 : Affine F k).eval h⟩ : Wide F) + (⟨r.value.eval h, (0 : Affine F k).eval h⟩ : Wide F) * c.batch,
      r.first.eval h) = _
    rw [eval_zero]; rfl
  have hl := weval_lanes h (begin T r.value r.first c.point c.batch).claim r.lanes c.lanes0.dropLast
  rw [hb] at hl
  simp only [laneClaim, id, weval_lane]
  rw [show (lanes (begin T r.value r.first c.point c.batch).claim r.lanes c.lanes0.dropLast).2.eval h =
    ((lanes (begin T r.value r.first c.point c.batch).claim r.lanes c.lanes0.dropLast).1.eval h,
      (lanes (begin T r.value r.first c.point c.batch).claim r.lanes c.lanes0.dropLast).2.eval h).2 from rfl,
    show (lanes (begin T r.value r.first c.point c.batch).claim r.lanes c.lanes0.dropLast).1.eval h =
    ((lanes (begin T r.value r.first c.point c.batch).claim r.lanes c.lanes0.dropLast).1.eval h,
      (lanes (begin T r.value r.first c.point c.batch).claim r.lanes c.lanes0.dropLast).2.eval h).1 from rfl, hl]
  rfl

variable [DecidableEq F] [DecidableEq Digest] (ω : ℕ → F) (pack : Word → F) (low : F → ℕ) (c : F)
  (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : ℕ)

/-- **The masked opening check behind the pads.** Run on forms in the pads, its hand-over equations, at the pads, are
    those of the same check run on the numbers they stand for; its last equation and its bit are the same. -/
theorem masked_checkHidden (S : Constraints) (rep : ℕ) (cap : List Digest) (b : Batched F (Affine F k) S)
    (r : HiddenResponse Digest F (Affine F k)) (kc : HiddenCoins F) (o : Openings Digest) :
    let v := checkHidden ω pack low c node leaf saltBits S rep cap b r kc o
    let v' := checkHidden ω pack low c node leaf saltBits S rep cap ⟨b.total.eval h, b.basis⟩ (r.eval h) kc o
    v.1.map (fun e => (e.1.eval h, e.2.eval h)) = v'.1 ∧ v.2 = v'.2 := by
  refine ⟨?_, ?_⟩
  · simp only [checkHidden, checkHiddenOn, checkHiddenWith, handOver, List.map_cons, List.map_nil]
    have hc := eval_laneClaim h b.total r kc.opening
    have e : ((laneClaim b.total r kc.opening + r.handOver.e0 * kc.pair.1 + r.handOver.e1 * kc.pair.2).eval h) =
        laneClaim (b.total.eval h) (r.eval h) kc.opening + (r.eval h).handOver.e0 * kc.pair.1 +
          (r.eval h).handOver.e1 * kc.pair.2 := by
      rw [weval_add, weval_add, weval_times, weval_times, hc]; rfl
    have l := weval_lift h (k := k) r.handOver.blinded
    rw [show ((laneClaim b.total r kc.opening + r.handOver.e0 * kc.pair.1 + r.handOver.e1 * kc.pair.2).c0).eval h =
      ((laneClaim b.total r kc.opening + r.handOver.e0 * kc.pair.1 + r.handOver.e1 * kc.pair.2).eval h).c0 from rfl,
      show ((laneClaim b.total r kc.opening + r.handOver.e0 * kc.pair.1 + r.handOver.e1 * kc.pair.2).c1).eval h =
      ((laneClaim b.total r kc.opening + r.handOver.e0 * kc.pair.1 + r.handOver.e1 * kc.pair.2).eval h).c1 from rfl,
      show (Wide.lift r.handOver.blinded : Wide (Affine F k)).c0.eval h =
        ((Wide.lift r.handOver.blinded : Wide (Affine F k)).eval h).c0 from rfl,
      show (Wide.lift r.handOver.blinded : Wide (Affine F k)).c1.eval h =
        ((Wide.lift r.handOver.blinded : Wide (Affine F k)).eval h).c1 from rfl, e, l]
    rfl
  · simp only [checkHidden, checkHiddenOn, checkHiddenWith, HiddenResponse.eval, List.length_map]
    rfl

end Constructions.FlockTyped
