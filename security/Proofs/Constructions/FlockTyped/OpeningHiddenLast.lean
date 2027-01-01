module

public import Proofs.Constructions.FlockTyped.OpeningLastLevel
public import Proofs.Constructions.FlockTyped.OpeningHiddenLaw

/-! The masked opening ends with the ordinary last equation. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped

/-- For arbitrary messages, the final check puts the last word on the
claim computed at the masked schedule. No honesty, hiding, or binding
hypothesis is used here. -/
theorem hidden_last {F Digest : Type} [Field F] [CharP F 2] [Extension F] [DecidableEq F]
    [DecidableEq Digest] (packing : Packing F) (ω : ℕ → F) (low : F → ℕ) (padding : F)
    (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : ℕ)
    (S : Constraints) (rep : ℕ) (cap : List Digest) (b : Batched F F S)
    (r : HiddenResponse Digest F F) (k : HiddenCoins F) (o : Openings Digest)
    (h1 : 22 ≤ S.m) (h2 : S.m ≤ 35) (fit : k.opening.FitAt (hiddenSchedule S.m) S)
    (bit : (checkHidden ω packing.pack low padding node leaf saltBits S rep cap b r k o).2.2 = true)
    (hold : Hold (checkHidden ω packing.pack low padding node leaf saltBits S rep cap b r k o).2.1) :
    let sch := hiddenSchedule S.m
    let first := sch.getD 0 noLevel
    let q := (k.opening.folds.headD ⟨[], [], ⟨[], [], 0⟩⟩).query
    let extra := blindSum ω packing.pack padding first rep k.pair r.handOver.padding
      (positions low first q.queries) q.alpha (o.headD ⟨[], [], []⟩).rows
    let initial := (r.handOver.blinded + extra * q.batch, r.after)
    let msg : OpeningResponse Digest F :=
      ⟨r.value, r.first, r.folds.modifyHead fun f => { f with rounds := [] }, r.last, r.word⟩
    let R := sch.length - 1
    let lv := sch.getD R noLevel
    let W := weightAt ω low S b k.opening R (fun l => sch.getD l noLevel)
    let last := k.opening.query
    finalClaim packing low sch initial msg k.opening (cutRows (2 ^ first.lanes) o) =
      (⟨2 ^ lv.cols, unsplit fun i => r.word.getD i 0, fun y =>
        (W.rounds false k.opening.rounds).1.weight y +
          consistency ω lv (positions low lv last.queries) last.alpha (2 * y) * last.batch⟩ : Front F).inner := by
  intro sch first q extra initial msg R lv W last
  simp only [checkHidden, checkHiddenOn, checkHiddenWith, Bool.and_eq_true] at bit
  exact checkFrom_last packing ω low S sch cap b initial msg k.opening (cutRows (2 ^ first.lanes) o)
    h1 h2 (hiddenSchedule_length S.m)
    (fun l hl => ⟨(hiddenSchedule_shape S.m l hl).1, (hiddenSchedule_shape S.m l hl).2.1⟩)
    fit bit.1.1.1.1.1.1 hold

end Constructions.FlockTyped
