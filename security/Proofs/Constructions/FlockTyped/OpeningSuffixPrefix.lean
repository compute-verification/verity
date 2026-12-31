module

public import Proofs.Constructions.FlockTyped.OpeningSuffixState
public import Proofs.Constructions.FlockTyped.MaskedCap

/-! What is fixed before the first lane challenge of a later level. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

variable {F Digest : Type} {S : Constraints} (coin : Codec F) (bits : ℕ)
  (digest : Codec Digest) (width : ℕ)

/-- Completing the first query batch fixes the hand-over and the entire
first fold. This does not fix any of the later openings. -/
theorem hidden_first_fixed (a b : HiddenCoins F) (u v : HiddenResponse Digest F F)
    (su : u.Shaped S.m) (sv : v.Shaped S.m)
    (point : a.opening.point = b.opening.point) (batch : a.opening.batch = b.opening.batch)
    (pair : a.pair = b.pair) (first : a.opening.folds.head? = b.opening.folds.head?)
    (order : (hiddenOpeningPhase coin bits digest width S.m).Follows a b u v) :
    u.handOver.blinded = v.handOver.blinded ∧ u.handOver.padding = v.handOver.padding ∧
      u.after = v.after ∧ u.folds.head? = v.folds.head? := by
  have head : ∀ d, a.opening.folds.headD d = b.opening.folds.headD d := by
    intro d
    rw [List.headD_eq_head?_getD, List.headD_eq_head?_getD, first]
  have n := levelsAt_ge S.m
  have iu : 0 < u.folds.length := by rw [su.2.1]; omega
  have iv : 0 < v.folds.length := by rw [sv.2.1]; omega
  have hu := (su.2.2.1 0 iu).2
  have hv := (sv.2.2.1 0 iv).2
  simp only [hiddenOpeningPhase, Phase.Follows, closePhase, samplePhase, point, batch, pair, head, true_and, true_implies, and_true] at order
  simp only [
    List.headD_eq_head?_getD, List.head?_eq_getElem?, List.getElem?_eq_getElem iu,
    List.getElem?_eq_getElem iv, Option.getD_some] at order
  obtain ⟨_, _, _, _, ⟨cap, sample, send⟩, _⟩ := order
  simp only [Prod.mk.injEq] at cap
  refine ⟨cap.2.1, cap.2.2.1, cap.2.2.2.1, ?_⟩
  rw [List.head?_eq_getElem?, List.head?_eq_getElem?, List.getElem?_eq_getElem iu, List.getElem?_eq_getElem iv]
  have samples : u.folds[0].samples = v.folds[0].samples := by
    refine List.ext_getElem (hu.trans hv.symm) fun j ju jv => ?_
    have eq := sample ⟨j, by omega⟩
    simpa only [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem ju, List.getElem?_eq_getElem jv,
      Option.getD_some] using eq
  have ext (f g : Fold Digest F) (h : f.rounds = g.rounds ∧ f.cap = g.cap ∧ f.samples = g.samples ∧ f.batch = g.batch) : f = g := by
    cases f; cases g; exact (Fold.mk.injEq ..).mpr h
  exact congrArg some (ext _ _ ⟨cap.1, cap.2.2.2.2, samples, send⟩)

theorem hidden_fold_fits (a : HiddenCoins F) (fit : a.opening.FitAt (hiddenSchedule S.m) S)
    (l : ℕ) (pos : 0 < l) (h : l < a.opening.folds.length) :
    FoldFits S.m l a.opening.folds[l] := by
  have e := fit.2.2.1 l h
  have bound := h
  rw [fit.2.1, hiddenSchedule_length] at bound
  cases l with
  | zero => omega
  | succ j =>
    rw [hiddenSchedule_succ S.m j (by omega), hiddenSchedule_succ S.m (j + 1) (by omega)] at e
    exact e

/-- Equal challenge prefixes force equal completed folds, even if the
prover chooses different continuations. -/
theorem hidden_folds_fixed (a b : HiddenCoins F) (u v : HiddenResponse Digest F F)
    (fa : a.opening.FitAt (hiddenSchedule S.m) S) (fb : b.opening.FitAt (hiddenSchedule S.m) S)
    (su : u.Shaped S.m) (sv : v.Shaped S.m)
    (point : a.opening.point = b.opening.point) (batch : a.opening.batch = b.opening.batch)
    (pair : a.pair = b.pair)
    (order : (hiddenOpeningPhase coin bits digest width S.m).Follows a b u v)
    (l : ℕ) (pos : 0 < l) (prior : a.opening.folds.take l = b.opening.folds.take l) :
    u.handOver.blinded = v.handOver.blinded ∧ u.handOver.padding = v.handOver.padding ∧
      u.after = v.after ∧ u.folds.take l = v.folds.take l := by
  have first : a.opening.folds.head? = b.opening.folds.head? := by
    simpa [List.head?_take, pos.ne'] using congrArg List.head? prior
  obtain ⟨blind, pads, after, heads⟩ :=
    hidden_first_fixed coin bits digest width a b u v su sv point batch pair first order
  refine ⟨blind, pads, after, List.ext_getElem (by simp [su.2.1, sv.2.1]) ?_⟩
  intro j ju jv
  simp only [List.length_take, lt_min_iff] at ju jv
  rw [List.getElem_take, List.getElem_take]
  by_cases zero : j = 0
  · subst j
    simpa [List.head?_eq_getElem?, List.getElem?_eq_getElem ju.2, List.getElem?_eq_getElem jv.2] using heads
  have valid := ju.2
  rw [su.2.1] at valid
  have ia : j < a.opening.folds.length := by rw [fa.2.1, hiddenSchedule_length]; exact valid
  have ib : j < b.opening.folds.length := by rw [fb.2.1, hiddenSchedule_length]; exact valid
  have previous : a.opening.folds.take j = b.opening.folds.take j := by
    simpa only [List.take_take, Nat.min_eq_left ju.1.le, Nat.min_eq_right ju.1.le] using
      congrArg (List.take j) prior
  have same : a.opening.folds[j] = b.opening.folds[j] := by
    simpa only [List.getElem?_take_of_lt ju.1, List.getElem?_eq_getElem ia,
      List.getElem?_eq_getElem ib, Option.some.injEq] using congrArg (fun xs => xs[j]?) prior
  have h := hidden_fold_at coin bits digest width (S := S) a b u v point batch pair order j
    (by omega) valid previous ia ib ju.2 jv.2
  rw [← same] at h
  have hu := su.2.2.1 j ju.2
  have hv := sv.2.2.1 j jv.2
  exact Phase.follows_self _ ((foldPhase_fits coin bits digest width _ _ _).mpr
    (hidden_fold_fits a fa j (by omega) ia))
    ((foldPhase_shaped coin bits digest width _ _ _).mpr ⟨hu.1 (by omega), hu.2⟩)
    ((foldPhase_shaped coin bits digest width _ _ _).mpr ⟨hv.1 (by omega), hv.2⟩) h

/-- The masked verifier reads only completed folds and previously
opened rows. Salts, paths and all later messages are free to change. -/
theorem hidden_prefix_fixed [Field F] [Extension F]
    (packing : Packing F) (ω : ℕ → F) (low : F → ℕ) (padding : F) (rep : ℕ)
    (basis : Batched F F S) (a b : HiddenCoins F) (u v : HiddenResponse Digest F F)
    (o p : Openings Digest)
    (fa : a.opening.FitAt (hiddenSchedule S.m) S) (fb : b.opening.FitAt (hiddenSchedule S.m) S)
    (su : u.Shaped S.m) (sv : v.Shaped S.m)
    (point : a.opening.point = b.opening.point) (batch : a.opening.batch = b.opening.batch)
    (pair : a.pair = b.pair)
    (order : (hiddenOpeningPhase coin bits digest width S.m).Follows a b u v)
    (l : ℕ) (pos : 0 < l) (prior : a.opening.folds.take l = b.opening.folds.take l)
    (rows : ∀ j < l, (o.getD j ⟨[], [], []⟩).rows = (p.getD j ⟨[], [], []⟩).rows) :
    let W := fun k => weightAt ω low S basis k l (fun j => (hiddenSchedule S.m).getD j noLevel)
    W a.opening = W b.opening ∧
      hiddenBefore packing ω low padding S rep u a o l = hiddenBefore packing ω low padding S rep v b p l := by
  refine ⟨weightAt_congr ω low _ S basis _ _ point batch l prior, ?_⟩
  obtain ⟨blind, pads, after, folds⟩ :=
    hidden_folds_fixed coin bits digest width a b u v fa fb su sv point batch pair order l pos prior
  have first : a.opening.folds.head? = b.opening.folds.head? := by
    simpa [List.head?_take, pos.ne'] using congrArg List.head? prior
  have head : ∀ d, a.opening.folds.headD d = b.opening.folds.headD d := by
    intro d
    rw [List.headD_eq_head?_getD, List.headD_eq_head?_getD, first]
  have row : (o.headD ⟨[], [], []⟩).rows = (p.headD ⟨[], [], []⟩).rows := by
    have h := rows 0 pos
    cases o <;> cases p <;> exact h
  simp only [hiddenBefore, blind, pads, after, head, pair, row]
  refine beforeLevel_congr packing low _ _ _ _ _ _ _ _ _ ?_ point batch prior ?_
  · have take (xs : List (Fold Digest F)) (f : Fold Digest F → Fold Digest F) :
        (xs.modifyHead f).take l = (xs.take l).modifyHead f := by
      cases l <;> cases xs <;> rfl
    simp only [take, folds]
  · intro j hj
    rw [cutRows_getD, cutRows_getD]
    split
    · simp only [rows 0 pos]
    · exact rows j hj

end Constructions.FlockTyped
