module

public import Proofs.Constructions.FlockTyped.OpeningHandover

/-! The state entering level one, across all continuations of the first cap. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

variable {F Digest ι : Type} [Field F] [CharP F 2] [Extension F]
  (packing : Packing F) (ω : ℕ → F) (low : F → ℕ) (padding : F) (S : Constraints) (rep : ℕ)

omit [CharP F 2] [Extension F] in
theorem hidden_first_fit (k : HiddenCoins F) (fit : k.opening.FitAt (hiddenSchedule S.m) S) :
    let fc := foldCoinsAt k.opening 0
    k.opening.folds.head? = some fc ∧ fc.rounds.length = lanesAt S.m 0 ∧ fc.samples.length = 2 ∧
      (∀ zb ∈ fc.samples, zb.1.length = (levelAt S.m 1).cols + 4) ∧
      fc.query.queries.length = hiddenQueries S.m ∧
      fc.query.alpha.length = Nat.log2 (hiddenQueries S.m - 1) + 1 := by
  obtain ⟨⟨pt, batch, folds, rounds, query⟩, pair⟩ := k
  cases folds with
  | nil =>
    have len := fit.2.1
    have := levelsAt_ge S.m
    simp only [List.length_nil, hiddenSchedule_length] at len
    omega
  | cons f fs => exact ⟨rfl, ((hiddenFit_iff S pt batch f fs rounds query).mp fit).2.1⟩

/-- The same two answer functions work throughout a block. The only
later input to this claim is the list of rows at the requested positions. -/
theorem handover_order (ref : ι) (coin : Codec F) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
    (h1 : 22 ≤ S.m) (h2 : S.m ≤ 35)
    (c : ι → HiddenCoins F) (r : ι → HiddenResponse Digest F F) (o : ι → Openings Digest)
    (fit : ∀ x, (c x).opening.FitAt (hiddenSchedule S.m) S)
    (shape : ∀ x, (r x).Shaped S.m)
    (same : ∀ x y, sameCapPrefix 0 (c x) (c y))
    (order : ∀ x y, (hiddenOpeningPhase coin bits digest width S.m).Follows (c x) (c y) (r x) (r y)) :
    let lv := hiddenLevel0 S.m
    let n := lv.cols + 1
    let fc := fun x => foldCoinsAt (c x).opening 0
    ∃ (Y₀ : (Fin n → F) → F) (Y₁ : (Fin n → F) → F → (Fin n → F) → F), ∀ x,
      let q := (fc x).query
      let pos := positions low lv q.queries
      let rows := ((o x).getD 0 ⟨[], [], []⟩).rows
      (hiddenBefore packing ω low padding S rep (r x) (c x) (o x) 1).claim.1 =
        sampledClaim (r ref).handOver.blinded Y₀ Y₁ (fc x).samples +
          blindSum ω packing.pack padding lv rep (c ref).pair (r ref).handOver.padding pos q.alpha rows * q.batch +
          Wide.lift (A := F) (enforced packing.pack (fc ref).rounds q.alpha (rows.map (·.take (2 ^ lv.lanes)))) *
            q.batch := by
  intro lv n fc
  have len (x) : 0 < (r x).folds.length := by
    rw [(shape x).2.1]
    have := levelsAt_ge S.m
    omega
  let f := fun x => (r x).folds[0]'(len x)
  have msg (x) : (r x).folds.head? = some (f x) := by
    rw [List.head?_eq_getElem?, List.getElem?_eq_getElem (len x)]
  have draw (x) := (hidden_first_fit S (c x) (fit x)).1
  have dim : n = (levelAt S.m 1).cols + 4 := (hidden_columns S.m h1 h2).1
  have samples (x) : ∃ (z w : Fin n → F) (β γ : F),
      (fc x).samples = [(List.ofFn z, β), (List.ofFn w, γ)] := by
    rw [dim]
    obtain ⟨_, _, z, w, β, γ, _, _, _, eq⟩ :=
      foldFits_ofFn (lanesAt_pos S.m 0) (hidden_first_fit S (c x) (fit x)).2
    exact ⟨z, w, β, γ, by unfold fc; rw [eq]⟩
  choose z w β γ drawn using samples
  obtain ⟨Y₀, Y₁, step⟩ := hidden_level_order ref ω packing.pack low padding rep lv
    (fun x => (o x).getD 0 ⟨[], [], []⟩) coin bits digest width S.m n dim c r fc f z w β γ
    msg draw (fun x => ((shape x).2.2.1 0 (len x)).2) drawn (fun x y => (same x y).1)
    (fun x y => (same x y).2.1) (fun x y => (same x y).2.2.2.2) (fun x y => (same x y).2.2.1) order
  refine ⟨Y₀, Y₁, fun x => ?_⟩
  rw [hiddenBefore_one packing ω low padding S rep _ _ _ _ _ (shape x) (fit x) (msg x) (draw x)]
  exact (step x).2

end Constructions.FlockTyped
