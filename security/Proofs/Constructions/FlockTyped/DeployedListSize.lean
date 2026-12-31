module

public import Proofs.Constructions.FlockTyped.DeployedLevels
public import Proofs.Flock.Soundness.ListSize

/-! The list size at the deployed parameters (`listSize`): a table whose codeword is near a level's word at the deployed
radius `radAt` has its message, in the model's field, close to the word's lanes read in it (`close_of_near`); distinct
tables give distinct messages (`msgOf_eq`), so the list is at most the close messages, which ArkLib's Johnson bound
counts at the model's list bound (`card_close_le`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Constructions.Common FlockSoundness FlockSoundness.Model
open _root_.Flock (F128)
open FlockSoundness.Refine (fOf fOf_injective)

/-- A table of the deployed field as the model's message at a level: lane ℓ, column c its entry c·2^lanes + ℓ. -/
noncomputable def msgOf (lv : Level) (g : ℕ → F128) : Model.Message FlockLevel3.GF128 lv.lanes (modelLevel lv).logCols :=
  fun ℓ c => fOf (g (c.val * 2 ^ lv.lanes + ℓ.val))

/-- A level's word as the model's table: lane ℓ at position q. -/
noncomputable def wordTable (lv : Level) (word : ℕ → List Word) : FlockSoundness.Model.Table FlockLevel3.GF128 lv.lanes (modelLevel lv).logLen :=
  fun ℓ q => laneTable word ℓ.val q.val

/-- At a position where the word is the table's codeword row, every lane of the word is the model's encoding of the
    table's message there. Checks on the parameters: the level's columns below 64. -/
theorem lanes_of_row (lv : Level) (hc : lv.cols < 64) (word : ℕ → List Word) (g : ℕ → F128) (q : Fin (2 ^ (modelLevel lv).logLen))
    (h : word q.val = codeRow omega packing.bit lv g q.val) (ℓ : Fin (2 ^ lv.lanes)) :
    wordTable lv word ℓ q = Model.encode execArith (modelLevel lv).logLen (msgOf lv g) ℓ q := by
  simp only [wordTable, laneTable, h, codeRow_getElem omega packing.bit lv g q.val ℓ.isLt, Option.getD_some,
    packing_facts.pack_bit]
  exact fOf_encAt lv hc _ _

/-- **Near at the deployed radius is close**: a table whose codeword row differs from the word at no more than
    `⌊2^d · radius⌋` positions has its message within the model level's radius of the word's lanes. Checks on the
    parameters: the level's columns below 64, and the model level's radius at least `radAt`'s count over 2^d. -/
theorem close_of_near (lv : Level) (hc : lv.cols < 64) (rad : ℕ)
    (within : (rad : ℝ) ≤ 2 ^ lv.d * (modelLevel lv).radius) (word : ℕ → List Word) (g : ℕ → F128)
    (near : Near packing omega lv rad word g) :
    Model.Close (modelLevel lv).radius (wordTable lv word) (Model.encode execArith (modelLevel lv).logLen (msgOf lv g)) := by
  classical
  let P : ℕ → Prop := fun p => word p ≠ codeRow omega packing.bit lv g p
  let N := 2 ^ (modelLevel lv).logLen
  have h1 : ((Finset.univ.filter fun q : Fin N => ¬ P q.val).card : ℝ) + hits (List.range N) P = N := by
    exact_mod_cast card_add_hits N P
  have h2 : (hits (List.range N) P : ℝ) ≤ rad := by exact_mod_cast (near : hits (List.range N) P ≤ rad)
  have w : (rad : ℝ) ≤ N * (modelLevel lv).radius := by push_cast [N]; exact within
  have sub : (Finset.univ.filter fun q : Fin N => ¬ P q.val) ⊆
      Finset.univ.filter fun q : Fin N =>
        ∀ ℓ, wordTable lv word ℓ q = Model.encode execArith (modelLevel lv).logLen (msgOf lv g) ℓ q := by
    intro q hq
    simp only [P, Finset.mem_filter, Finset.mem_univ, true_and, not_not] at hq ⊢
    exact lanes_of_row lv hc word g q hq
  have h4 : ((Finset.univ.filter fun q : Fin N => ¬ P q.val).card : ℝ) ≤
      (Finset.univ.filter fun q : Fin N =>
        ∀ ℓ, wordTable lv word ℓ q = Model.encode execArith (modelLevel lv).logLen (msgOf lv g) ℓ q).card := by
    exact_mod_cast Finset.card_le_card sub
  have h5 : (1 - (modelLevel lv).radius) * N ≤ ((Finset.univ.filter fun q : Fin N => ¬ P q.val).card : ℝ) := by
    nlinarith [w]
  unfold Model.Close
  push_cast [N] at h5
  refine h5.trans (h4.trans (le_of_eq ?_))
  exact_mod_cast congrArg Finset.card (Finset.filter_congr_decidable _ _ _).symm

/-- Two tables with one message at a level agree on the level's 2^(cols + lanes) entries. -/
theorem msgOf_eq (lv : Level) (g g' : ℕ → F128) (h : msgOf lv g = msgOf lv g') :
    ∀ i < 2 ^ (lv.cols + lv.lanes), g i = g' i := by
  intro i hi
  have hl : i % 2 ^ lv.lanes < 2 ^ lv.lanes := Nat.mod_lt _ (Nat.two_pow_pos _)
  have hcol : i / 2 ^ lv.lanes < 2 ^ lv.cols := by
    rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos _), ← pow_add]; exact hi
  have e := congrFun (congrFun h ⟨i % 2 ^ lv.lanes, hl⟩) (⟨i / 2 ^ lv.lanes, hcol⟩ : Fin (2 ^ (modelLevel lv).logCols))
  simp only [msgOf] at e
  rw [Nat.div_add_mod' i (2 ^ lv.lanes)] at e
  exact fOf_injective e

/-- **The list size at the deployed parameters**: at each level up to the last, the tables near any word within the
    deployed radius `radAt`, distinct on the level's entries, number at most the model's list bound `listAt`
    (`100·2^rate`), by ArkLib's Johnson bound for the level's interleaved Reed–Solomon code (`card_close_le`). Checks on
    the parameters: `h1`, `h2` (22 ≤ m ≤ 35). No assumption on the word or the tables. -/
theorem listSize (S : Constraints) (h1 : 22 ≤ S.m) (h2 : S.m ≤ 35) :
    ListSize packing omega S (radAt S) (listAt S) := by
  classical
  intro l hl word gs dist near
  set lv := levelOf S.m l with hlv
  have fits : (modelLevel lv).Fits := (levels_good S.m h1 h2 l hl).2
  have hc : lv.cols < 64 := by have := fits.1; simp only [modelLevel] at this; omega
  have card := card_close_le execArith execArith_correct (modelLevel lv) fits lv.lanes (wordTable lv word)
  have nodup : (gs.map (msgOf lv)).Nodup := by
    refine List.Pairwise.map _ (fun g g' hne heq => ?_) dist
    obtain ⟨i, hi, hne⟩ := hne
    exact hne (msgOf_eq lv g g' heq i hi)
  rw [← List.length_map (msgOf lv), ← List.toFinset_card_of_nodup nodup]
  refine le_trans (Finset.card_le_card fun M hM => ?_) card
  obtain ⟨g, hg, rfl⟩ := List.mem_map.1 (List.mem_toFinset.1 hM)
  simp only [Finset.mem_filter, Finset.mem_univ, true_and]
  exact close_of_near lv hc (radAt S l) (within_radAt S h1 h2 l hl) word g (near g hg)

end Constructions.FlockTyped.Deployed
