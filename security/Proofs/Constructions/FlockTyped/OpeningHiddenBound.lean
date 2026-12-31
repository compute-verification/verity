module

public import Proofs.Constructions.FlockTyped.OpeningHiddenCandidate
public import Proofs.Constructions.FlockTyped.OpeningHiddenMisses
import Proofs.Constructions.FlockTyped.MerkleBinding
import Proofs.Constructions.FlockTyped.OpeningLanesSum
import security.Proofs.Finite

/-! The masked first fold, against the whole list of padded candidates. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Constructions.Common FlockSoundness FlockSoundness.Model
open _root_.Flock (F128)
open FlockSoundness.Refine (fOf)

/-- A false initial claim cannot lead to a nearby table with the
claimed blinded sum except at a decoding exception or at a false
lane or blinding equation for one of the fixed candidates. The
prover may choose the padding and the nearby table after the pair. -/
theorem hidden_fold_bound {Digest : Type} {S : Constraints}
    (coin : Codec F128) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
    (lv : Level) (hd : lv.d ≤ 40) (cols : lv.cols + 1 ≤ lv.d) (hy : lv.tPad ≤ 2 ^ lv.cols)
    (hk : 1 < 2 ^ lv.cols + lv.tPad) (hr : 0 < (modelLevel lv).padRadius lv.tPad)
    (radius : ℕ) (within : (radius : ℝ) ≤ 2 ^ lv.d * (modelLevel lv).padRadius lv.tPad)
    (xs : List (Wide F128)) (nd : xs.Nodup) (count : lv.lanes = lanesAt S.m 0) (pos : 0 < lv.lanes)
    (W : Front F128) (size : W.size = 2 ^ lv.lanes * 2 ^ lv.cols) (padding : F128)
    (word : ℕ → List Word) (rep : ℕ) (h : Fin (padCount S) → F128) (T : F128)
    (c : (Fin lv.lanes → Wide F128) → HiddenCoins F128)
    (m : (Fin lv.lanes → Wide F128) → MaskedMessages Digest F128 F128 S)
    (coins : ∀ x, (c x).opening.lanes0 = List.ofFn x)
    (points : ∀ x y, (c x).opening.point = (c y).opening.point)
    (batch : ∀ x y, (c x).opening.batch = (c y).opening.batch)
    (shape : ∀ x, (m x).opening.Shaped S.m)
    (order : ∀ x y, (hiddenOpeningPhase coin bits digest width S.m).Follows
      (c x) (c y) (m x).opening (m y).opening) :
    let l := modelLevel lv
    let candidates := padList execArith l lv.tPad lv.lanes 2 rep (laneTable word)
    let trials := Transfer.pairs (draws xs lv.lanes) (Transfer.pairs xs xs)
    hits trials (fun (x, p) =>
      let k := (c x).opening
      let rs := List.ofFn x
      ∃ (a : MaskedMessages Digest F128 F128 S) (u : ℕ → F128),
        let r := (cover h a).opening
        a.opening.Shaped S.m ∧
        (hiddenOpeningPhase coin bits digest width S.m).Follows ⟨k, p⟩ (c x) a.opening (m x).opening ∧
        (∀ M ∈ candidates, (begin T r.value r.first k.point k.batch).claim.1 ≠
          (W.withTable (tableOf (padWit (fOf padding) M))).inner) ∧
        Hold (handOver (laneClaim T r k) r.handOver p) ∧
        r.handOver.blinded = ((W.rounds true rs).1.withTable u).inner ∧
        r.handOver.padding.length = lv.tPad ∧
        hits (List.range (2 ^ lv.d)) (fun j =>
          (word j).length ≠ 2 ^ lv.lanes + extraLanes ∨
          hiddenFold packing omega padding lv rep p r.handOver.padding rs word j ≠ encodeAt omega lv u j) ≤ radius) ≤
      ((2 ^ lv.lanes + 1) * ⌊l.padMcaA lv.tPad⌋₊ +
        l.padListBound lv.tPad * (2 * lv.lanes + 1)) * xs.length ^ (lv.lanes + 1) := by
  classical
  intro l candidates trials
  let code := codePad execArith execArith_correct l lv.tPad (show lv.d ≤ 64 by omega)
  let rows := rowsK execArith lv.lanes lv.d (laneTable word)
  let extra := xrowsK execArith lv.lanes 2 rep lv.d (laneTable word)
  let miss := fun (r : List (Wide F128)) (p : Wide F128 × Wide F128) =>
    ¬ (MCAGood code (l.padRadius lv.tPad) lv.lanes (r.map toK) rows ∧
      ExtrasGood code (l.padRadius lv.tPad) 2 ![toK p.1, toK p.2] extra (foldAllRows lv.lanes (r.map toK) rows))
  have misses := hidden_misses lv (by omega) hk hr pos xs nd word rep
  dsimp only at misses
  rw [seqs_draws, ← pairs_map, hits_map] at misses
  let event := fun (M : Fin (2 ^ lv.lanes + 2) → Fin (2 ^ lv.cols + lv.tPad) → FlockLevel3.GF128)
      (w : (Fin lv.lanes → Wide F128) × Wide F128 × Wide F128) =>
    let k := (c w.1).opening
    let f := W.withTable (tableOf (padWit (fOf padding) M))
    let g := halveAll (List.ofFn w.1) f
    ∃ a : MaskedMessages Digest F128 F128 S,
      let r := (cover h a).opening
      a.opening.Shaped S.m ∧
      (hiddenOpeningPhase coin bits digest width S.m).Follows ⟨k, w.2⟩ (c w.1) a.opening (m w.1).opening ∧
      (begin T r.value r.first k.point k.batch).claim.1 ≠ f.inner ∧
      Hold (handOver (laneClaim T r k) r.handOver w.2) ∧
      r.handOver.blinded = ({ g with word := fun y => g.word y + extraWord padding M 0 y * w.2.1 + extraWord padding M 1 y * w.2.2 } : Front F128).inner
  have each := hits.union trials candidates.toList event
    (fun _ => (2 * lv.lanes + 1) * xs.length ^ (lv.lanes + 1)) fun M _ =>
      hits_hidden_fold coin bits digest width xs nd lv.lanes count pos
        (W.withTable (tableOf (padWit (fOf padding) M))) (show 2 ^ lv.lanes ∣ W.size from ⟨_, size⟩)
        (extraWord padding M 0) (extraWord padding M 1) h T c m coins points batch shape order
  rw [sum_const, Finset.length_toList] at each
  refine (hits.split trials (b := fun w => miss (List.ofFn w.1) w.2)
    (c := fun w => ∃ M ∈ candidates.toList, event M w) ?_).trans ((Nat.add_le_add misses each).trans ?_)
  · rintro ⟨x, p⟩ ⟨a, u, sa, ord, off, held, eq, len, near⟩
    by_cases bad : miss (List.ofFn x) p
    · exact .inl bad
    obtain ⟨good, extras⟩ := not_not.mp bad
    obtain ⟨M, mem, decoded⟩ := hidden_decode lv hd cols padding _ len hy rep p (List.ofFn x) List.length_ofFn
      word radius within good extras u near
    exact .inr ⟨M, Finset.mem_toList.mpr mem, a, sa, ord, off M mem, held,
      eq.trans (padFold_inner W padding M (List.ofFn x) List.length_ofFn pos size p u decoded)⟩
  · have room : 2 ^ lv.cols + lv.tPad ≤ 2 ^ lv.d := by
      have hpow := Nat.pow_le_pow_right (n := 2) (by decide) cols
      rw [pow_succ] at hpow
      omega
    rw [Nat.add_mul _ (l.padListBound lv.tPad * _), Nat.mul_assoc (l.padListBound lv.tPad)]
    exact Nat.add_le_add (Nat.le_refl _) (Nat.mul_le_mul_right _ (hidden_list_bound lv hd room rep word))

end Constructions.FlockTyped.Deployed
