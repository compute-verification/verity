module

public import Proofs.Constructions.FlockTyped.MaskedStartDraws
public import Proofs.Constructions.FlockTyped.OpeningHiddenStart
import Proofs.Constructions.FlockTyped.OpeningCoinBlocks
import security.Proofs.Finite

/-! Compare the first blinded fold with the fixed list of padded candidates. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Constructions.Common FlockSoundness FlockSoundness.Model
open _root_.Flock (F128)
open FlockSoundness.Refine (fOf)

variable {Digest : Type} {S : Constraints}

local notation "X" => Wide F128
local notation "L" => hiddenLevel0 S.m
local notation "Trial" => F128 × (Fin (Level.lanes L) → X) × X × X

/-- The first fold has an explanation but the original batch has none. -/
def StartError (padding : F128) (word : ℕ → List Word) (rep : ℕ) (rad : ℕ → ℕ)
    (h : Fin (padCount S) → F128) (b : Batched F128 F128 S)
    (k : HiddenCoins F128) (a : MaskedMessages Digest F128 F128 S) : Prop :=
  let r := (cover h a).opening
  let candidates := padList execArith (modelLevel L) (L).tPad (L).lanes 2 rep (laneTable word)
  (∀ M ∈ candidates, ¬ b.Holds packing.pack
    (unpackTable packing S (tableOf (padWit (fOf padding) M)))) ∧
  Hold (handOver (laneClaim b.total r k.opening) r.handOver k.pair) ∧
  r.handOver.padding.length = (L).tPad ∧
  HandoverMatches packing omega low padding S rep rad (fun _ => word) b r k

noncomputable def startCost (elements : List F128) (lv : Level) : ℕ :=
  let l := modelLevel lv
  let xs := FlockTyped.wides elements
  let trials := Transfer.pairs (draws xs lv.lanes) (Transfer.pairs xs xs)
  l.padListBound lv.tPad * trials.length + elements.length *
    (((2 ^ lv.lanes + 1) * ⌊l.padMcaA lv.tPad⌋₊ +
      l.padListBound lv.tPad * (2 * lv.lanes + 1)) * xs.length ^ (lv.lanes + 1))

/-- A single causal family suffices. In particular, the actual messages
after the blinding pair may depend on both challenges. -/
theorem start_bound (coin : Codec F128) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
    (hd : (L).d ≤ 40) (cols : (L).cols + 1 ≤ (L).d) (hy : (L).tPad ≤ 2 ^ (L).cols)
    (hk : 1 < 2 ^ (L).cols + (L).tPad) (hr : 0 < (modelLevel L).padRadius (L).tPad)
    (rad : ℕ → ℕ) (within : (rad 0 : ℝ) ≤ 2 ^ (L).d * (modelLevel L).padRadius (L).tPad)
    (count : (L).lanes = lanesAt S.m 0) (pos : 0 < (L).lanes)
    (h7 : 7 ≤ S.m) (dims : S.m - 7 = (L).lanes + (L).cols)
    (elements : List F128) (uniq : elements.Nodup) (b : Batched F128 F128 S)
    (padding : F128) (word : ℕ → List Word) (rep : ℕ) (h : Fin (padCount S) → F128)
    (c : Trial → HiddenCoins F128) (m : Trial → MaskedMessages Digest F128 F128 S)
    (len : ∀ t, (c t).opening.point.length = S.m - 7)
    (points : ∀ t u, (c t).opening.point = (c u).opening.point)
    (draw : ∀ t, (c t).opening.batch = t.1 ∧ (c t).opening.lanes0 = List.ofFn t.2.1 ∧
      (c t).pair = t.2.2 ∧ ∀ p, (c (t.1, t.2.1, p)).opening = (c t).opening)
    (shape : ∀ t, (m t).opening.Shaped S.m)
    (order : ∀ t u, (hiddenOpeningPhase coin bits digest width S.m).Follows
      (c t) (c u) (m t).opening (m u).opening) :
    hits (startDraws elements S) (fun t => StartError padding word rep rad h b (c t) (m t)) ≤
      startCost elements L := by
  by_cases ex : ∃ t, StartError padding word rep rad h b (c t) (m t)
  · obtain ⟨t, off, _⟩ := ex
    let ref : F128 → (Fin (L).lanes → X) → Trial := fun β x => (β, x, (0, 0))
    refine (hits.mono _ ?_).trans (hidden_start_bound coin bits digest width L hd cols hy hk hr
      (rad 0) within (FlockTyped.wides elements) (nodup_wides elements uniq) count pos h7 dims
      elements uniq b padding word rep h (fun β x => c (ref β x)) (fun β x => m (ref β x))
      (len _) (fun _ _ => (draw _).2.1) (fun _ _ => points _ _) (fun _ _ => (draw _).1)
      (fun _ _ => shape _) (fun _ _ _ => order _ _) off)
    rintro ⟨β, x, p⟩ ⟨_, held, plen, g, eq, near⟩
    let a := (β, x, p)
    have k : (c (ref β x)).opening = (c a).opening := (draw a).2.2.2 _
    have q : (c a).pair = p := (draw a).2.2.1
    have rs : (foldCoinsAt (c a).opening 0).rounds = List.ofFn x := by
      rw [← show (c a).opening.lanes0 = List.ofFn x from (draw a).2.1]
      unfold foldCoinsAt OpeningCoins.lanes0
      cases (c a).opening.folds <;> rfl
    refine ⟨m a, g, shape a, ?_, ?_, ?_, plen, ?_⟩
    · intro γ y
      rw [k, ← q]
      exact order a (ref γ y)
    · rw [k, ← q]
      exact held
    · rw [k, ← rs]
      exact eq
    · rw [← q, ← rs]
      exact near
  · rw [hits.zero _ fun t _ e => ex ⟨t, e⟩]
    exact Nat.zero_le _

end Constructions.FlockTyped.Deployed
