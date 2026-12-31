module

public import Proofs.Constructions.FlockTyped.OpeningSuffixLanes
public import Proofs.Constructions.FlockTyped.OpeningHiddenTrack
public import Proofs.Constructions.FlockTyped.OpeningCarried

/-! Every opening message precedes the last queries. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

/-- Varying the final queries can change authentication paths, but
the masked opening response itself has already been sent. -/
theorem hidden_follows_eq {F Digest : Type} (coin : Codec F) (bits : ℕ)
    (digest : Codec Digest) (width : ℕ) (S : Constraints)
    (a b : HiddenCoins F) (u v : HiddenResponse Digest F F)
    (fit : a.opening.FitAt (hiddenSchedule S.m) S)
    (su : u.Shaped S.m) (sv : v.Shaped S.m)
    (point : a.opening.point = b.opening.point) (batch : a.opening.batch = b.opening.batch)
    (pair : a.pair = b.pair) (folds : a.opening.folds = b.opening.folds)
    (rounds : a.opening.rounds = b.opening.rounds)
    (order : (hiddenOpeningPhase coin bits digest width S.m).Follows a b u v) : u = v := by
  refine Phase.follows_self _ ((hiddenOpeningPhase_fits coin bits digest width S a).mpr fit)
    ((hiddenOpeningPhase_shaped coin bits digest width S.m u).mpr su)
    ((hiddenOpeningPhase_shaped coin bits digest width S.m v).mpr sv) ?_
  simp only [hiddenOpeningPhase, lastPhase, Phase.Follows, point, batch, pair, folds, rounds,
    true_implies, and_true, implies_true] at order ⊢
  exact order

variable {F Digest : Type} [Field F] [Extension F]
  (packing : Packing F) (ω : ℕ → F) (low : F → ℕ) (padding : F)
  (S : Constraints) (rep : ℕ)

/-- The verifier state after the hand-over and the first l levels. -/
def hiddenBefore (r : HiddenResponse Digest F F) (k : HiddenCoins F) (o : Openings Digest)
    (l : ℕ) : Carried F F :=
  let sch := hiddenSchedule S.m
  let first := sch.getD 0 noLevel
  let q := (k.opening.folds.headD ⟨[], [], ⟨[], [], 0⟩⟩).query
  let extra := blindSum ω packing.pack padding first rep k.pair r.handOver.padding
    (positions low first q.queries) q.alpha (o.headD ⟨[], [], []⟩).rows
  let initial := (r.handOver.blinded + extra * q.batch, r.after)
  let msg : OpeningResponse Digest F :=
    ⟨r.value, r.first, r.folds.modifyHead fun f => { f with rounds := [] }, r.last, r.word⟩
  beforeLevel packing low sch initial msg k.opening (cutRows (2 ^ first.lanes) o) l

/-- All verifier data before the final query block agree when the earlier
rows do. No equality of openings or authentication paths is needed. -/
theorem hidden_terminal_fixed (coin : Codec F) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
    (b : Batched F F S) (a d : HiddenCoins F) (u v : HiddenResponse Digest F F)
    (o p : Openings Digest) (fit : a.opening.FitAt (hiddenSchedule S.m) S)
    (su : u.Shaped S.m) (sv : v.Shaped S.m)
    (point : a.opening.point = d.opening.point) (batch : a.opening.batch = d.opening.batch)
    (pair : a.pair = d.pair) (folds : a.opening.folds = d.opening.folds)
    (rounds : a.opening.rounds = d.opening.rounds)
    (order : (hiddenOpeningPhase coin bits digest width S.m).Follows a d u v)
    (rows : ∀ j < levelsAt S.m - 1,
      (o.getD j ⟨[], [], []⟩).rows = (p.getD j ⟨[], [], []⟩).rows) :
    let sch := hiddenSchedule S.m
    let R := sch.length - 1
    let W := fun k => weightAt ω low S b k R (fun l => sch.getD l noLevel)
    let A := fun r (k : HiddenCoins F) z =>
      (lanes (hiddenBefore packing ω low padding S rep r k z R).claim r.last k.opening.rounds).1
    u = v ∧ W a.opening = W d.opening ∧ A u a o = A v d p := by
  intro sch R W A
  have eq := hidden_follows_eq coin bits digest width S a d u v fit su sv point batch pair folds rounds order
  subst v
  refine ⟨rfl, weightAt_congr ω low _ S b _ _ point batch R (by rw [folds]), ?_⟩
  have len : R = levelsAt S.m - 1 := by simp [R, sch, hiddenSchedule_length]
  have head : (o.headD ⟨[], [], []⟩).rows = (p.headD ⟨[], [], []⟩).rows := by
    have h := rows 0 (by have := levelsAt_ge S.m; omega)
    cases o <;> cases p <;> exact h
  have state : hiddenBefore packing ω low padding S rep u a o R =
      hiddenBefore packing ω low padding S rep u d p R := by
    simp only [hiddenBefore, folds, pair, head]
    refine beforeLevel_congr packing low _ _ _ _ _ _ _ _ _ rfl point batch (by rw [folds]) ?_
    intro j hj
    have same := rows j (by omega)
    rw [cutRows_getD, cutRows_getD]
    split
    · simp only [rows 0 (by have := levelsAt_ge S.m; omega)]
    · exact same
  simp only [A, state, rounds]

end Constructions.FlockTyped
