module

public import Proofs.Constructions.FlockTyped.Counts.Finite
public import Proofs.Constructions.FlockTyped.OpeningFoldSplit
public import Proofs.Constructions.FlockTyped.OpeningJoin
public import Proofs.Constructions.FlockTyped.OpeningHiddenAsk
public import Proofs.Constructions.FlockTyped.DeployedOpeningResidual
public import Proofs.Constructions.FlockTyped.DeployedPacking
public import Proofs.Flock.Soundness.LigeritoDecode
public import Proofs.Flock.Soundness.Instance

/-! Level l's lane coins fold its word (`LanesFold`), at the deployed field: on the coins no lane round of which is a
mutual-correlated-agreement miss of the level's code (`MCAGood`), every table whose codeword the folded rows match off
the radius is the fold of a table near the word (`folds_of_good`, by `decode_on`); and the coins with a miss are few,
a round's pair at a time (`hits_not_mcaGood`, from `prCoin_level_mca_le`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Constructions.Common FlockSoundness FlockSoundness.Model CodingTheory CoreDefinitions

/-! ## The coins with a miss -/

section count
variable {W K ι : Type} [Fintype ι] [Field K] [Fintype K]

/-- **The lane rounds' misses, counted.** Of the sequences of k coins from `elements`, read in K by φ, those on
    which some round of the fold of the rows R is a miss of the code number at most (2^k − 1)·a·|elements|^(k−1),
    where a bounds the coins at which any one pair of words is a miss. No assumption. -/
theorem hits_not_mcaGood (code : Submodule K (ι → K)) (δ : ℝ) (φ : W → K) (elements : List W) (a : ℕ)
    (pair : ∀ U : Fin 2 → ι → K, hits elements (fun e => IsMCA (AffineLineGenerator K) code (φ e) U δ) ≤ a) :
    ∀ (k : ℕ) (R : Fin (2 ^ k) → ι → K),
      hits (seqs elements k) (fun r => ¬ MCAGood code δ k (r.map φ) R) ≤
        (2 ^ k - 1) * a * elements.length ^ (k - 1)
  | 0, R => by
    rw [hits.zero _ fun r _ h => h (by simp [MCAGood])]
    exact Nat.zero_le _
  | k + 1, R => by
    classical
    let bad := fun e => ∃ ℓ, IsMCA (AffineLineGenerator K) code (φ e) (foldPair (splitRows R) ℓ) δ
    rw [seqs_succ, hits.flatMap]
    have each : ∀ e ∈ elements,
        hits ((seqs elements k).map (e :: ·)) (fun r => ¬ MCAGood code δ (k + 1) (r.map φ) R) ≤
          (if bad e then elements.length ^ k else 0) + (2 ^ k - 1) * a * elements.length ^ (k - 1) := by
      intro e _
      rw [hits_map]
      refine (hits.split _ (b := fun _ => bad e)
        (c := fun t => ¬ MCAGood code δ k (t.map φ) (foldRows (φ e) (splitRows R))) fun t h => ?_).trans
          (Nat.add_le_add ?_ (hits_not_mcaGood code δ φ elements a pair k _))
      · simp only [List.map_cons, MCAGood, not_and_or] at h
        rcases h with h | h
        · exact .inl (by simpa [bad] using h)
        · exact .inr h
      · by_cases h : bad e
        · simp only [h, ↓reduceIte, ← length_seqs elements k]
          exact List.countP_le_length
        · simp only [h, ↓reduceIte]
          exact (hits.zero _ fun _ _ hb => hb).le
    refine (sum_le _ each).trans ?_
    rw [List.sum_map_add, sum_const]
    have hbad : hits elements bad ≤ 2 ^ k * a := by
      have := hits.union elements (List.finRange (2 ^ k))
        (fun ℓ e => IsMCA (AffineLineGenerator K) code (φ e) (foldPair (splitRows R) ℓ) δ) (fun _ => a)
        fun ℓ _ => pair _
      rw [sum_const, List.length_finRange] at this
      exact (hits.mono _ fun e ⟨ℓ, h⟩ => ⟨ℓ, List.mem_finRange ℓ, h⟩).trans this
    rw [sum_two (fun e => bad e) _ (elements.length ^ k) 0 elements (fun e _ h => by simp [h]) fun e _ h => by simp [h],
      Nat.mul_zero, Nat.add_zero]
    have hb := Nat.mul_le_mul_right (elements.length ^ k) hbad
    rcases k with _ | k
    · simp only [pow_zero, Nat.sub_self, Nat.zero_mul, Nat.mul_zero, Nat.add_zero] at hb ⊢
      omega
    · have e1 : elements.length * ((2 ^ (k + 1) - 1) * a * elements.length ^ (k + 1 - 1)) =
          (2 ^ (k + 1) - 1) * a * elements.length ^ (k + 1) := by
        rw [Nat.add_sub_cancel, pow_succ]; ring
      have e2 : (2 ^ (k + 1 + 1) - 1) * a * elements.length ^ (k + 1 + 1 - 1) =
          2 ^ (k + 1) * a * elements.length ^ (k + 1) + (2 ^ (k + 1) - 1) * a * elements.length ^ (k + 1) := by
        have : 1 ≤ 2 ^ (k + 1) := Nat.one_le_two_pow
        rw [Nat.add_sub_cancel, ← Nat.add_mul, ← Nat.add_mul, pow_succ 2 (k + 1)]
        congr 2; omega
      rw [e1, e2]
      exact Nat.add_le_add_right hb _

end count

/-- Convert a probability bound over the deployed extension field to
a count on any injectively represented subset. -/
theorem hits_extension {W : Type} (φ : W → FlockLevel3.GF256) (inj : Function.Injective φ)
    (elements : List W) (nodup : elements.Nodup) (event : FlockLevel3.GF256 → Prop) (a : ℝ)
    (h : Game.prCoin event ≤ ENNReal.ofReal (a / Accounting.qK)) :
    hits elements (fun e => event (φ e)) ≤ ⌊a⌋₊ := by
  classical
  refine (hits_le_card φ inj elements nodup event).trans ?_
  rw [Game.prCoin_eq_card, FlockLevel3.card_K] at h
  set c := (Finset.univ.filter event).card
  have hq : (0 : ℝ) < Accounting.qK := by unfold Accounting.qK; positivity
  have hr := ENNReal.toReal_mono ENNReal.ofReal_ne_top h
  rw [ENNReal.toReal_div, ENNReal.toReal_natCast, ENNReal.toReal_natCast, Nat.cast_pow, Nat.cast_ofNat] at hr
  rcases le_or_gt 0 a with hm | hm
  · rw [ENNReal.toReal_ofReal (div_nonneg hm hq.le)] at hr
    refine Nat.le_floor ?_
    have : (2 : ℝ) ^ 256 = Accounting.qK := by unfold Accounting.qK; rfl
    rw [this] at hr
    exact (div_le_div_iff_of_pos_right hq).1 hr
  · rw [ENNReal.ofReal_of_nonpos (div_nonpos_of_nonpos_of_nonneg hm.le hq.le), ENNReal.toReal_zero] at hr
    have : (c : ℝ) ≤ 0 := by
      have h2 : (0 : ℝ) < 2 ^ 256 := by positivity
      by_contra hc
      exact absurd hr (not_le.2 (div_pos (lt_of_not_ge hc) h2))
    have : c = 0 := by exact_mod_cast le_antisymm this (Nat.cast_nonneg c)
    omega


/-- The positions of n off an event and the event's count over them make n. -/
theorem card_add_hits (n : ℕ) (P : ℕ → Prop) [DecidablePred P] :
    (Finset.univ.filter fun q : Fin n => ¬ P q.val).card + hits (List.range n) P = n := by
  classical
  have e : hits (List.range n) P = (Finset.univ.filter fun q : Fin n => P q.val).card := by
    rw [show List.range n = (List.finRange n).map Fin.val from List.ext_getElem (by simp) (by simp), hits_map]
    unfold hits
    rw [List.countP_eq_length_filter, ← List.toFinset_card_of_nodup ((List.nodup_finRange n).filter _)]
    congr 1
    ext q
    simp
  rw [e, add_comm, Finset.card_filter_add_card_filter_not, Finset.card_univ, Fintype.card_fin]

/-- **One pair's misses, counted**: at a level of the model's schedule, whatever two words, the coins of a list
    without repeats, read injectively in K, at which the pair is a miss of the level's code at its radius number at
    most ⌊mcaA⌋ (`prCoin_level_mca_le`, BCHKS25's bound). Checks on the parameters: the level is `Ok` and `Fits`. -/
theorem hits_pair_le (lv : Accounting.Level) (ok : lv.Ok) (fits : lv.Fits) {W : Type} (φ : W → FlockLevel3.GF256)
    (inj : Function.Injective φ) (elements : List W) (nodup : elements.Nodup)
    (U : Fin 2 → Fin (2 ^ lv.logLen) → FlockLevel3.GF256) :
    hits elements (fun e => IsMCA (AffineLineGenerator _) (codeK execArith execArith_correct lv fits) (φ e) U
      lv.radius) ≤ ⌊lv.mcaA⌋₊ := by
  exact hits_extension φ inj elements nodup _ _ (prCoin_level_mca_le execArith execArith_correct lv ok fits U)

/-- Convert a count of mismatched positions into the agreement
threshold used by both decoding theorems. -/
theorem agreement_card (d radius : ℕ) (δ : ℝ) (bad : ℕ → Prop) [DecidablePred bad]
    (within : (radius : ℝ) ≤ 2 ^ d * δ) (near : hits (List.range (2 ^ d)) bad ≤ radius) :
    ((Finset.univ.filter fun q : Fin (2 ^ d) => ¬bad q.val).card : ℝ) ≥
      Fintype.card (Fin (2 ^ d)) * (1 - δ) := by
  have total := congrArg (Nat.cast : ℕ → ℝ) (card_add_hits (2 ^ d) bad)
  have count : (hits (List.range (2 ^ d)) bad : ℝ) ≤ radius := by exact_mod_cast near
  rw [Fintype.card_fin]
  push_cast at total ⊢
  nlinarith

/-! ## The deployed field's lanes as the model's -/

namespace Deployed
open _root_.Flock (F128 F256)
open FlockSoundness.Refine (gOf gOf_add gOf_mul gOf_smul gOf_ofF gOf_one gOf_zero fOf fOf_add fOf_mul fOf_one
  fOf_zero fOf_injective fOf_foldl_ite)

/-- A number of K as the model's K. -/
noncomputable def toK : Wide F128 →+* FlockLevel3.GF256 where
  toFun w := gOf (wide w)
  map_one' := by rw [Deployed.wide_one, gOf_one]
  map_mul' a b := by rw [Deployed.wide_mul, gOf_mul]
  map_zero' := by rw [Deployed.wide_zero, gOf_zero]
  map_add' a b := by rw [Deployed.wide_add, gOf_add]

theorem toK_injective : Function.Injective toK := fun a b h => by
  have := gOf_inj h
  cases a; cases b
  injection this with h0 h1
  exact Wide.ext h0 h1

/-- K, the numbers of the opening's field over F128, is a domain: it embeds in the model's field. -/
instance wideDomain : IsDomain (Wide F128) := Function.Injective.isDomain toK toK_injective

theorem toK_ofE (e : F128) : toK (Wide.ofE e) = FlockLevel3.embed (fOf e) := gOf_ofF e

theorem toK_smul (a : Wide F128) (s : F128) : toK (a * s) = toK a * FlockLevel3.embed (fOf s) := by
  show gOf (wide (a * s)) = _
  rw [Deployed.wide_smul, gOf_smul]; rfl

/-- The novel basis's polynomial c at the domain's point q is the model's. -/
theorem fOf_xhat (cols q c : ℕ) (hc : cols < 64) :
    fOf (xhat omega (svTable omega (cols + 1)) cols q c) = execArith.Xhat c cols (execArith.omega q) := by
  unfold xhat xhatFrom Model.Arith.Xhat
  rw [fOf_foldl_ite, fOf_one, one_mul, Fin.prod_univ_eq_prod_range (fun i => if c.testBit i then execArith.What i (execArith.omega q) else 1)]
  simp only [Finset.prod, Finset.range_val, Multiset.range, Multiset.map_coe, Multiset.prod_coe]
  refine congrArg List.prod (List.map_congr_left fun i hi => ?_)
  have hi := List.mem_range.1 hi
  split_ifs
  · rw [← whats_get cols q cols i hc, FlockSoundness.Refine.whats_get (cols + 1) q cols i (by omega) hi]; rfl
  · rfl

/-- A level as the model's: its rate, queries, columns and lanes. -/
def modelLevel (lv : Level) : Accounting.Level := ⟨lv.rate, lv.queries, lv.cols, lv.lanes⟩

/-- A level's rows as the model's table: lane ℓ at position q, its word packed, a missing word read as zero. -/
noncomputable def laneTable (word : ℕ → List Word) : Oracle FlockLevel3.GF128 :=
  fun ℓ q => fOf (packing.pack (((word q)[ℓ]?).getD fun _ => false))

/-- A message of the model as a table of the deployed field, lanes lowest. -/
noncomputable def tableOf {lanes cols : ℕ} (M : Message FlockLevel3.GF128 lanes cols) : ℕ → F128 :=
  fun i => read.symm (flat M i)

/-- A row's lanes folded at the coins, in the model's K: `foldColumn`. -/
theorem rowFold_toK (coins : List (Wide F128)) (row : List Word) (hrow : row.length = 2 ^ coins.length) :
    toK (rowFold packing coins row) =
      foldColumn execArith (coins.map toK) fun ℓ => fOf (packing.pack ((row[ℓ]?).getD fun _ => false)) := by
  unfold rowFold foldColumn
  rw [zipIdx_eq, List.foldl_map, foldl_range, map_sum, List.length_map, hrow]
  refine Finset.sum_congr rfl fun j hj => ?_
  have hj : j < row.length := by rw [hrow]; exact Finset.mem_range.1 hj
  rw [toK_smul, eqList_map toK (map_add toK) (map_mul toK) (map_one toK), getElem!_pos row j hj]
  simp only [List.getElem?_eq_getElem hj, Option.getD_some]
  rfl

/-- A table's codeword at a position, in the model's K: `encK`. -/
theorem encodeAt_toK (lv : Level) (hc : lv.cols < 64) (u : ℕ → F128) (q : ℕ) :
    toK (encodeAt omega lv u q) = encK execArith lv.cols (fun c => toK (unsplit u c)) q := by
  unfold encodeAt encK
  rw [foldl_range, map_sum]
  refine Finset.sum_congr rfl fun c _ => ?_
  rw [map_mul, toK_ofE, fOf_xhat lv.cols q c hc]
  rfl

/-- A lane's encoding at a position is the model's. -/
theorem fOf_encAt (lv : Level) (hc : lv.cols < 64) (v : ℕ → F128) (q : ℕ) :
    fOf (encAt omega lv v q) = execArith.encodeAt lv.cols (fun c => fOf (v c.val)) q := by
  unfold encAt Model.Arith.encodeAt
  rw [show fOf (∑ cc ∈ Finset.range (2 ^ lv.cols), v cc * xhat omega (svTable omega (lv.cols + 1)) lv.cols q cc) =
      read (∑ cc ∈ Finset.range (2 ^ lv.cols), v cc * xhat omega (svTable omega (lv.cols + 1)) lv.cols q cc) from rfl,
    map_sum, ← Fin.sum_univ_eq_sum_range (fun cc => read (v cc * xhat omega (svTable omega (lv.cols + 1)) lv.cols q cc))]
  refine Finset.sum_congr rfl fun c _ => ?_
  rw [map_mul]
  exact congrArg _ (fOf_xhat lv.cols q c hc)

/-- A table's front after the lanes, in the model's K: its entries folded at the coins, lanes lowest. -/
theorem folded_toK (W : Front F128) (coins : List (Wide F128)) (g : ℕ → F128) (y : ℕ) :
    toK ((foldedAt W coins g).word y) = ∑ ℓ ∈ Finset.range (2 ^ coins.length),
      Model.eqList (coins.map toK) ℓ * FlockLevel3.embed (fOf (g (ℓ + 2 ^ coins.length * y))) := by
  unfold foldedAt
  rw [(rounds_halves coins _).1, halveAll_word, foldList_eq, foldLow_eq, map_sum]
  refine Finset.sum_congr rfl fun ℓ _ => ?_
  rw [map_mul, ← eqList_map toK (map_add toK) (map_mul toK) (map_one toK)]
  congr 1
  · unfold eqList
    exact congrArg toK (congrArg (fun f => eqAt f ℓ) (funext fun j => List.getD_eq_getElem _ _ j.isLt))

/-- **The lanes fold the word, off the misses**: at level l of the deployed field, on lane coins no round of which is
    a miss of the level's code over K at its radius (`MCAGood`), every table whose codeword the folded rows match off
    at most `rad l` positions is the fold of a table near the word. Checks on the parameters: the coins are the level's
    lanes, the level fits the model's code (`Fits`), and `rad l` is within its radius. -/
theorem folds_of_good (S : Constraints) (rad : ℕ → ℕ) (word : ℕ → List Word) (l : ℕ) (W : Front F128)
    (coins : List (Wide F128)) (hk : coins.length = (levelOf S.m l).lanes) (fits : (modelLevel (levelOf S.m l)).Fits)
    (within : (rad l : ℝ) ≤ 2 ^ (levelOf S.m l).d * (modelLevel (levelOf S.m l)).radius)
    (good : MCAGood (codeK execArith execArith_correct _ fits) (modelLevel (levelOf S.m l)).radius
      (levelOf S.m l).lanes (coins.map toK)
      (rowsK execArith (levelOf S.m l).lanes (modelLevel (levelOf S.m l)).logLen (laneTable word))) :
    Folds packing omega S rad word l W coins := by
  classical
  intro u hu
  set lv := levelOf S.m l with hlv
  have hc : lv.cols < 64 := by have := fits.1; simp only [modelLevel] at this; omega
  let bad : ℕ → Prop := fun p =>
    (word p).length ≠ 2 ^ lv.lanes ∨ rowFold packing coins (word p) ≠ encodeAt omega lv u p
  let T : Finset (Fin (2 ^ (modelLevel lv).logLen)) := Finset.univ.filter fun q => ¬ bad q.val
  have hT : (T.card : ℝ) ≥ Fintype.card (Fin (2 ^ (modelLevel lv).logLen)) * (1 - (modelLevel lv).radius) :=
    agreement_card lv.d (rad l) (modelLevel lv).radius bad within hu
  have hag : ∀ q ∈ T, foldColumn execArith (coins.map toK) (fun ℓ => laneTable word ℓ q.val) =
      encK execArith (modelLevel lv).logCols (fun c => toK (unsplit u c)) q.val := by
    intro q hq
    simp only [T, bad, Finset.mem_filter, Finset.mem_univ, true_and, not_or, not_not] at hq
    unfold laneTable
    rw [← rowFold_toK coins (word q) (by rw [hq.1, hk]), hq.2, encodeAt_toK lv hc]
    rfl
  obtain ⟨M, hm, hG⟩ := decode_on execArith execArith_correct (modelLevel lv) fits lv.lanes (laneTable word)
    (coins.map toK) (by rw [List.length_map, hk]) good (modelLevel lv).radius le_rfl _ T hT hag
  have hg : ∀ (ℓ : Fin (2 ^ lv.lanes)) (x : Fin (2 ^ (modelLevel lv).logCols)), fOf (tableOf M (ℓ.val + 2 ^ lv.lanes * x.val)) = M ℓ x :=
    fun ℓ x => by rw [tableOf, flat_add_mul]; exact read.apply_symm_apply _
  refine ⟨tableOf M, le_trans (hits.mono_mem _ fun p hp hne => ?_) hu, fun y hy => toK_injective ?_⟩
  · by_contra good'
    have hp' := List.mem_range.1 hp
    have hq : (⟨p, hp'⟩ : Fin (2 ^ (modelLevel lv).logLen)) ∈ T := by
      simp only [T, Finset.mem_filter, Finset.mem_univ, true_and]; exact good'
    simp only [not_or, not_not] at good'
    refine hne (List.ext_getElem? fun i => ?_)
    by_cases hi : i < 2 ^ lv.lanes
    · rw [codeRow_getElem omega packing.bit lv (tableOf M) p hi, List.getElem?_eq_getElem (by rw [good'.1]; exact hi)]
      have e := hm ⟨i, hi⟩ _ hq
      simp only [laneTable, List.getElem?_eq_getElem (show i < (word p).length by rw [good'.1]; exact hi),
        Option.getD_some] at e
      have e' : packing.pack (word p)[i] = encAt omega lv (fun cc => tableOf M (cc * 2 ^ lv.lanes + i)) p := by
        apply fOf_injective
        rw [← e, fOf_encAt lv hc]
        congr 1
        funext c
        rw [show c.val * 2 ^ lv.lanes + i = i + 2 ^ lv.lanes * c.val by ring]
        exact (hg ⟨i, hi⟩ c).symm
      rw [← e']
      exact congrArg some (funext fun v => (packing_facts.bit_pack _ v).symm)
    · rw [List.getElem?_eq_none (by rw [good'.1]; omega), List.getElem?_eq_none (by rw [codeRow_length]; exact Nat.le_of_not_lt hi)]
  · rw [folded_toK, hG y hy, foldMsg_eq execArith (coins.map toK) (by rw [List.length_map, hk]) M ⟨y, hy⟩,
      hk, ← Fin.sum_univ_eq_sum_range]
    exact Finset.sum_congr rfl fun ℓ _ => by rw [hg ℓ ⟨y, hy⟩]; rfl

/-- **LanesFold at the deployed field**: at each level up to the last, for any word and weight, the sequences of the
    level's lanes of coins from `elements` on which the lanes fail to fold the word number at most
    (2^lanes − 1)·⌊mcaA⌋·|elements|^(lanes − 1): a round's pairs at a time, each pair at BCHKS25's bound. Checks on
    the parameters: `elements` has no repeats, each level is the model's `Ok` and `Fits`, and `rad l` is within its
    radius. No assumption. -/
theorem lanesFold (S : Constraints) (rad : ℕ → ℕ) (elements : List (Wide F128)) (nodup : elements.Nodup)
    (ok : ∀ l ≤ lastIndex S.m, (modelLevel (levelOf S.m l)).Ok) (fits : ∀ l ≤ lastIndex S.m, (modelLevel (levelOf S.m l)).Fits)
    (within : ∀ l ≤ lastIndex S.m, (rad l : ℝ) ≤ 2 ^ (levelOf S.m l).d * (modelLevel (levelOf S.m l)).radius) :
    LanesFold packing omega S rad (fun l => seqs elements (levelOf S.m l).lanes) fun l =>
      (2 ^ (levelOf S.m l).lanes - 1) * ⌊(modelLevel (levelOf S.m l)).mcaA⌋₊ *
        elements.length ^ ((levelOf S.m l).lanes - 1) := by
  intro l hl word W
  refine (hits.mono_mem _ fun r hr miss good => miss ?_).trans (hits_not_mcaGood _ _ toK elements _
    (fun U => hits_pair_le _ (ok l hl) (fits l hl) toK toK_injective elements nodup U) _
    (rowsK execArith (levelOf S.m l).lanes (modelLevel (levelOf S.m l)).logLen (laneTable word)))
  exact folds_of_good S rad word l W r ((mem_seqs elements).1 hr).1 (fits l hl) (within l hl) good

end Deployed

end Constructions.FlockTyped
