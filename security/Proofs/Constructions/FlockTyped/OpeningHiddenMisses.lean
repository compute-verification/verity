module

public import Proofs.Constructions.FlockTyped.OpeningLanesFold
public import Proofs.Flock.Soundness.LigeritoPadDecode
import Proofs.Constructions.FlockTyped.Counts.Prefix
import Proofs.Constructions.FlockTyped.FrontCount
import Proofs.Flock.Soundness.PadCode
import security.Proofs.Finite

/-! Count the exceptional challenges in decoding the padded column. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Constructions.Common FlockSoundness FlockSoundness.Model CodingTheory CoreDefinitions

variable {W K ι : Type} [Fintype ι] [Field K] [Fintype K]

/-- The first multiplier is applied to a fixed word. The second sees
the result of that addition. Each step costs one line test. -/
theorem hits_extra_pair (code : Submodule K (ι → K)) (δ : ℝ) (φ : W → K) (xs : List W) (a : ℕ)
    (one : ∀ U : Fin 2 → ι → K, hits xs (fun e => IsMCA (AffineLineGenerator K) code (φ e) U δ) ≤ a)
    (extra : Fin 2 → ι → K) (base : ι → K) :
    hits (Transfer.pairs xs xs) (fun p => ¬ExtrasGood code δ 2 ![φ p.1, φ p.2] extra base) ≤ 2 * a * xs.length := by
  let bad := fun x => IsMCA (AffineLineGenerator K) code (φ x) ![base, extra 0] δ
  rw [← Nat.mul_one (hits _ _)]
  refine (prefix_bound xs xs _ bad _ a 1
    ((hits.mono _ fun _ h => h.1).trans (one ![base, extra 0])) ?_).trans (le_of_eq (by ring))
  intro x good
  rw [Nat.mul_one]
  refine (hits.mono _ ?_).trans (one ![(fun q => base q + φ x * extra 0 q), extra 1])
  intro y fails
  by_contra no
  apply fails
  rw [ExtrasGood, ExtrasGood, ExtrasGood]
  exact ⟨good, no, trivial⟩

/-- One test per internal node of the lane fold, then two for the
extra lanes, on the same padded code. -/
theorem hits_hidden_misses (code : Submodule K (ι → K)) (δ : ℝ) (φ : W → K) (xs : List W) (a : ℕ)
    (one : ∀ U : Fin 2 → ι → K, hits xs (fun e => IsMCA (AffineLineGenerator K) code (φ e) U δ) ≤ a)
    (n : ℕ) (pos : 0 < n) (rows : Fin (2 ^ n) → ι → K) (extra : Fin 2 → ι → K) :
    hits (Transfer.pairs (seqs xs n) (Transfer.pairs xs xs)) (fun (r, p) =>
      ¬ (MCAGood code δ n (r.map φ) rows ∧
        ExtrasGood code δ 2 ![φ p.1, φ p.2] extra (foldAllRows n (r.map φ) rows))) ≤
      (2 ^ n + 1) * a * xs.length ^ (n + 1) := by
  let bad := fun r : List W => ¬MCAGood code δ n (r.map φ) rows
  rw [← Nat.mul_one (hits _ _)]
  refine (prefix_bound _ _ _ bad _ (2 * a * xs.length) 1
    ((hits.mono _ fun _ h => h.1).trans (hits_not_mcaGood code δ φ xs a one n rows)) ?_).trans ?_
  · intro r ok
    rw [Nat.mul_one]
    exact (hits.mono _ fun _ h e => h ⟨not_not.mp ok, e⟩).trans
      (hits_extra_pair code δ φ xs a one extra (foldAllRows n (r.map φ) rows))
  · rw [length_pairs, length_seqs]
    obtain ⟨k, rfl⟩ := Nat.exists_eq_succ_of_ne_zero pos.ne'
    have split : 2 ^ (k + 1) + 1 = (2 ^ (k + 1) - 1) + 2 := by have := Nat.two_pow_pos (k + 1); omega
    rw [split]
    simp only [Nat.succ_sub_one, pow_succ]
    exact le_of_eq (by ring)

namespace Deployed
open _root_.Flock (F128)

/-- One candidate list covers all lane and pair challenges. Its length
is bounded even if the committed rows are arbitrary. -/
theorem hidden_list_bound (lv : Level) (hd : lv.d ≤ 40) (room : 2 ^ lv.cols + lv.tPad ≤ 2 ^ lv.d)
    (rep : ℕ) (word : ℕ → List Word) :
    (padList execArith (modelLevel lv) lv.tPad lv.lanes 2 rep (laneTable word)).card ≤
      (modelLevel lv).padListBound lv.tPad := by
  exact card_closeRows_le execArith execArith_correct lv.d (2 ^ lv.cols + lv.tPad) hd (by omega) room
    (by have := Nat.two_pow_pos lv.cols; omega) (s := 2 ^ lv.lanes + 2) (Nat.succ_pos _)
    (padRows lv.lanes 2 rep lv.d (laneTable word))

/-- The two exceptional events of hidden_decode, on the same uniform
lane and blinding challenges. No prover or padding coefficients enter
the count. -/
theorem hidden_misses (lv : Level) (hd : lv.d ≤ 64) (hk : 1 < 2 ^ lv.cols + lv.tPad)
    (hr : 0 < (modelLevel lv).padRadius lv.tPad) (pos : 0 < lv.lanes)
    (xs : List (Wide F128)) (nd : xs.Nodup) (word : ℕ → List Word) (rep : ℕ) :
    let l := modelLevel lv
    let code := codePad execArith execArith_correct l lv.tPad hd
    let δ := l.padRadius lv.tPad
    let rows := rowsK execArith lv.lanes lv.d (laneTable word)
    let extra := xrowsK execArith lv.lanes 2 rep lv.d (laneTable word)
    hits (Transfer.pairs (seqs xs lv.lanes) (Transfer.pairs xs xs)) (fun (r, p) =>
      ¬ (MCAGood code δ lv.lanes (r.map toK) rows ∧
        ExtrasGood code δ 2 ![toK p.1, toK p.2] extra (foldAllRows lv.lanes (r.map toK) rows))) ≤
      (2 ^ lv.lanes + 1) * ⌊l.padMcaA lv.tPad⌋₊ * xs.length ^ (lv.lanes + 1) := by
  intro l code δ rows extra
  refine hits_hidden_misses code δ toK xs _ ?_ lv.lanes pos rows extra
  intro U
  exact hits_extension toK toK_injective xs nd _ _
    (prCoin_pad_mca_le execArith execArith_correct l lv.tPad hd hk hr U)

end Deployed
end Constructions.FlockTyped
