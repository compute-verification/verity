import Proofs.Constructions.FlockTyped.OpeningQueriesRun
import Proofs.Constructions.FlockTyped.OpeningFirstSample
import Proofs.Constructions.FlockTyped.OpeningLanesSum
import Proofs.Constructions.FlockTyped.FrontCount
import Proofs.Constructions.FlockTyped.HonestCoins
import Proofs.Constructions.FlockTyped.Counts.Wides

/-! The opening's coins as one product of blocks in the order drawn (`openingProduct`): level 0's point and batching
coin, each level's lanes, samples and queries, the last level's lanes and queries, every block's draws from one list
`elements`. A block of a product splits it into that block and the rest (`splits_blocksProduct`, `splits_slot`), so
each count's `Splits` is an instance (`splits_batch`, `splits_lanes`, `splits_samples`, `splits_query`); every coins
of the product have the schedule's lengths (`fit_openingProduct`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity
open Constructions.Common (seqs mem_seqs length_seqs nodup_product)

/-! ## A product of blocks -/

section blocks
variable {C : Type}

/-- A block of coins: its draws, and how a draw is set into the coins. -/
structure CoinBlock (C : Type) where
  (Q : Type) (draws : List Q) (set : C → Q → C)

/-- Every draw of each block set into c, the first block outermost. -/
def blocksProduct : List (CoinBlock C) → C → List C
  | [], c => [c]
  | b :: bs, c => b.draws.flatMap fun q => blocksProduct bs (b.set c q)

/-- Block b's draws set in either order with those of `set`. -/
def CoinBlock.Commutes {Q : Type} (b : CoinBlock C) (set : C → Q → C) : Prop :=
  ∀ c q q', b.set (set c q) q' = set (b.set c q') q

theorem blocksProduct_set {Q : Type} (set : C → Q → C) : ∀ (bs : List (CoinBlock C)), (∀ b ∈ bs, b.Commutes set) →
    ∀ c q, blocksProduct bs (set c q) = (blocksProduct bs c).map (set · q)
  | [], _, _, _ => rfl
  | b :: bs, h, c, q => by
    simp only [blocksProduct, List.map_flatMap]
    congr 1
    funext q'
    rw [h b List.mem_cons_self c q q', blocksProduct_set set bs (fun b' hb' => h b' (List.mem_cons_of_mem _ hb')) _ q]

theorem flatMap_cons_perm {B : Type} (hd : B → C) (tl : B → List C) : ∀ ys : List B,
    (ys.flatMap fun b => hd b :: tl b).Perm (ys.map hd ++ ys.flatMap tl)
  | [] => by simp
  | b :: ys => by
    simp only [List.flatMap_cons, List.map_cons, List.cons_append]
    refine List.Perm.cons _ (((flatMap_cons_perm hd tl ys).append_left _).trans ?_)
    exact List.perm_append_comm_assoc _ _ _

/-- Every pair of two lists, in either order. -/
theorem flatMap_map_swap {A B : Type} (f : A → B → C) : ∀ (xs : List A) (ys : List B),
    (xs.flatMap fun a => ys.map (f a)).Perm (ys.flatMap fun b => xs.map (f · b))
  | [], ys => by simp
  | a :: xs, ys => by
    rw [List.flatMap_cons]
    refine ((flatMap_map_swap f xs ys).append_left _).trans ?_
    simp only [List.map_cons]
    exact (flatMap_cons_perm (fun b => f a b) (fun b => xs.map (f · b)) ys).symm

/-- **A block of a product splits it**: the product is, up to order, every choice of the other blocks joined to every
    draw of the block, where the block's draws are set in either order with every other block's. -/
theorem splits_blocksProduct {Q : Type} (draws : List Q) (set : C → Q → C) (post : List (CoinBlock C)) :
    ∀ (pre : List (CoinBlock C)), (∀ b ∈ pre ++ post, b.Commutes set) → ∀ c,
      Splits (blocksProduct (pre ++ ⟨Q, draws, set⟩ :: post) c) (blocksProduct (pre ++ post) c) draws set
  | [], comm, c => by
    unfold Splits Transfer.pairs
    simp only [List.nil_append, blocksProduct, List.map_flatMap, List.map_map, Function.comp_def]
    rw [List.flatMap_congr fun q _ => blocksProduct_set set post comm c q]
    exact flatMap_map_swap (fun q x => set x q) draws _
  | b :: pre, comm, c => by
    unfold Splits Transfer.pairs
    simp only [List.cons_append, blocksProduct, List.flatMap_assoc, List.map_flatMap]
    refine List.Perm.flatMap_left _ fun q _ => ?_
    have := splits_blocksProduct draws set post pre (fun b' hb' => comm b' (List.mem_cons_of_mem _ hb')) (b.set c q)
    unfold Splits Transfer.pairs at this
    simpa only [List.map_flatMap] using this

theorem length_blocksProduct : ∀ (bs : List (CoinBlock C)) (c : C),
    (blocksProduct bs c).length = (bs.map fun b => b.draws.length).prod
  | [], _ => rfl
  | b :: bs, c => by
    simp only [blocksProduct, List.length_flatMap, List.map_cons, List.prod_cons]
    rw [List.map_congr_left fun q _ => length_blocksProduct bs (b.set c q), Verity.sum_const]

/-- A property of c kept by every block's draws holds of every coins of the product. -/
theorem blocksProduct_all (P : C → Prop) : ∀ (bs : List (CoinBlock C)),
    (∀ b ∈ bs, ∀ c, P c → ∀ q ∈ b.draws, P (b.set c q)) → ∀ c, P c → ∀ x ∈ blocksProduct bs c, P x
  | [], _, c, hc, x, hx => by
    rw [blocksProduct, List.mem_singleton] at hx; exact hx ▸ hc
  | b :: bs, keep, c, hc, x, hx => by
    obtain ⟨q, hq, hx⟩ := List.mem_flatMap.mp hx
    exact blocksProduct_all P bs (fun b' hb' => keep b' (List.mem_cons_of_mem _ hb')) _
      (keep b List.mem_cons_self c hc q hq) x hx

end blocks

/-! ## The opening's blocks -/

section slots
variable {E : Type} [Field E]

/-- The opening's blocks of coins: level 0's point and batching coin, a level's lanes, samples and queries below the
    last, the last level's lanes and queries. -/
inductive OpeningSlot
  | point | batch | lanes (l : Nat) | samples (l : Nat) | query (l : Nat) | lastRounds | lastQuery
  deriving DecidableEq

/-- A draw of a block. -/
def OpeningSlot.Q (E : Type) (S : Constraints) : OpeningSlot → Type
  | .point => List E
  | .batch => E
  | .lanes _ => List (Wide E)
  | .samples _ => List (List E × E)
  | .query l => Fin (slotCount S l + alphaCount S l + 1) → E
  | .lastRounds => List (Wide E)
  | .lastQuery => Fin (slotCount S (lastIndex S.m) + alphaCount S (lastIndex S.m) + 1) → E

/-- Level l's coins below the last with f applied. -/
def setFold (l : Nat) (f : FoldCoins E → FoldCoins E) (oc : OpeningCoins E) : OpeningCoins E :=
  { oc with folds := oc.folds.set l (f (foldCoinsAt oc l)) }

/-- A draw of a block set into the opening's coins. -/
def OpeningSlot.set (S : Constraints) : (k : OpeningSlot) → OpeningCoins E → k.Q E S → OpeningCoins E
  | .point, oc, z => { oc with point := z }
  | .batch, oc, β => { oc with batch := β }
  | .lanes l, oc, q => setFold l (fun fc => { fc with rounds := q }) oc
  | .samples l, oc, ss => setFold l (fun fc => { fc with samples := ss }) oc
  | .query l, oc, r => setFold l (fun fc => { fc with query := toQueryCoins _ _ r }) oc
  | .lastRounds, oc, q => { oc with rounds := q }
  | .lastQuery, oc, r => { oc with query := toQueryCoins _ _ r }

omit [Field E] in
theorem nodup_wides (elements : List E) (nodup : elements.Nodup) : (wides elements).Nodup := by
  unfold wides Transfer.pairs
  rw [List.map_flatMap]
  simp only [List.map_map, Function.comp_def]
  exact nodup_product (fun a b => (⟨a, b⟩ : Wide E)) (fun _ _ _ _ e => by cases e; exact ⟨rfl, rfl⟩) nodup nodup

/-- A block's draws from `elements`. -/
def OpeningSlot.drawn (elements : List E) (S : Constraints) : (k : OpeningSlot) → List (k.Q E S)
  | .point => (draws elements (S.m - 7)).map List.ofFn
  | .batch => elements
  | .lanes l => seqs (wides elements) (levelOf S.m l).lanes
  | .samples l => sampleDraws elements ((levelOf S.m (l + 1)).cols + 4)
  | .query l => draws elements (slotCount S l + alphaCount S l + 1)
  | .lastRounds => seqs (wides elements) (levelOf S.m (lastIndex S.m)).lanes
  | .lastQuery => draws elements (slotCount S (lastIndex S.m) + alphaCount S (lastIndex S.m) + 1)

/-- A block as a block of coins. -/
def OpeningSlot.block (elements : List E) (S : Constraints) (k : OpeningSlot) : CoinBlock (OpeningCoins E) :=
  ⟨k.Q E S, k.drawn elements S, k.set S⟩

/-- The opening's blocks in the order drawn. -/
def openingSlots (S : Constraints) : List OpeningSlot :=
  [.point, .batch] ++ (List.range (lastIndex S.m)).flatMap (fun l => [.lanes l, .samples l, .query l]) ++
    [.lastRounds, .lastQuery]

theorem nodup_openingSlots (S : Constraints) : (openingSlots S).Nodup := by
  unfold openingSlots
  refine List.Nodup.append (List.Nodup.append (by simp) ?_ ?_) (by simp) ?_
  · refine List.nodup_flatMap.mpr ⟨fun l _ => by simp, ?_⟩
    refine (List.nodup_range).pairwise_of_forall_ne fun l _ l' _ ne => ?_
    simp [Function.onFun, Ne.symm ne]
  · simp [List.disjoint_left]
  · intro a ha hb
    simp only [List.mem_append, List.mem_flatMap, List.mem_cons, List.mem_nil_iff, or_false] at ha hb
    rcases hb with rfl | rfl <;> rcases ha with (h | h) | ⟨_, _, h | h | h⟩ <;> cases h

/-- **The opening's coins**: every draw of each block from `elements`, set into `base`, in the order drawn. -/
def openingProduct (elements : List E) (S : Constraints) (base : OpeningCoins E) : List (OpeningCoins E) :=
  blocksProduct ((openingSlots S).map (OpeningSlot.block elements S)) base

theorem setFold_comm (l l' : Nat) (f g : FoldCoins E → FoldCoins E) (h : l = l' → ∀ x, f (g x) = g (f x))
    (oc : OpeningCoins E) : setFold l f (setFold l' g oc) = setFold l' g (setFold l f oc) := by
  unfold setFold foldCoinsAt
  by_cases hl : l = l'
  · subst hl
    by_cases hlt : l < oc.folds.length
    · simp [List.getD_eq_getElem?_getD, hlt, h rfl]
    · simp [List.set_eq_of_length_le (Nat.le_of_not_lt hlt), List.getD_eq_getElem?_getD,
        List.getElem?_eq_none (Nat.le_of_not_lt hlt)]
  · simp [List.getD_eq_getElem?_getD, Ne.symm hl, hl, List.set_comm _ _ hl]

/-- **Two blocks' draws set in either order.** -/
theorem slot_commutes (elements : List E) (S : Constraints) (k k' : OpeningSlot) (ne : k ≠ k') :
    (k.block elements S).Commutes (k'.set S) := by
  intro oc q q'
  cases k <;> cases k' <;> simp only [OpeningSlot.block, OpeningSlot.set] <;>
    first
    | exact absurd rfl ne
    | rfl
    | (refine setFold_comm _ _ _ _ (fun e x => ?_) _; first | rfl | (subst e; simp at ne))

/-- **A block of the opening's coins splits them**: the coins are, up to order, every choice of the other blocks joined
    to every draw of the block. -/
theorem splits_slot (elements : List E) (S : Constraints) (base : OpeningCoins E) (k : OpeningSlot)
    (hk : k ∈ openingSlots S) :
    Splits (openingProduct elements S base)
      (blocksProduct (((openingSlots S).erase k).map (OpeningSlot.block elements S)) base) (k.drawn elements S)
      (k.set S) := by
  obtain ⟨pre, post, e⟩ := List.append_of_mem hk
  have nd := nodup_openingSlots S
  rw [e] at nd
  have nk : k ∉ pre ++ post := (List.nodup_middle.mp nd |> List.nodup_cons.mp).1
  have er : (openingSlots S).erase k = pre ++ post := by
    rw [e, List.erase_append_right _ (fun h => nk (List.mem_append_left _ h)), List.erase_cons_head]
  unfold openingProduct
  rw [er, e, List.map_append, List.map_cons, List.map_append]
  refine splits_blocksProduct _ _ _ _ (fun b hb => ?_) base
  obtain ⟨k', hk', rfl⟩ := List.mem_map.mp (by simpa only [← List.map_append] using hb)
  exact slot_commutes elements S k' k fun h => nk (h ▸ hk')

/-! ## The schedule's lengths -/

omit [Field E] in
theorem fit_parts (S : Constraints) (c : OpeningCoins E) : c.Fit S ↔ c.point.length = S.m - 7 ∧
    c.folds.length = levelsAt S.m - 1 ∧ (∀ i (h : i < c.folds.length), FoldFits S.m (0 + i) c.folds[i]) ∧
    c.rounds.length = 4 ∧ c.query.queries.length = (levelAt S.m (levelsAt S.m - 1)).queries ∧
    c.query.alpha.length = Nat.log2 ((levelAt S.m (levelsAt S.m - 1)).queries - 1) + 1 := by
  refine ⟨fun fit => ?_, fun ⟨fp, nf, fits, fr, fq, fa⟩ => fit_of_foldFits S c fp nf fits fr fq fa⟩
  obtain ⟨nf, fits⟩ := foldFits_of_fit S c fit
  obtain ⟨fp, -, -, fr, fq, fa⟩ := fit
  rw [length_schedule, schedule_getD S.m _ (by have := levelsAt_ge S.m; omega)] at fq fa
  exact ⟨fp, nf, fits, fr, fq, fa⟩

theorem fit_setFold (S : Constraints) (l : Nat) (f : FoldCoins E → FoldCoins E) (oc : OpeningCoins E) (fit : oc.Fit S)
    (keep : ∀ fc, l < levelsAt S.m - 1 → FoldFits S.m l fc → FoldFits S.m l (f fc)) : (setFold l f oc).Fit S := by
  obtain ⟨a, b, c, d, e, g⟩ := (fit_parts S oc).mp fit
  refine (fit_parts S _).mpr ⟨a, by simpa [setFold] using b, fun i hi => ?_, d, e, g⟩
  simp only [setFold, List.length_set] at hi
  simp only [setFold]
  by_cases hil : l = i
  · subst hil
    rw [List.getElem_set_self]
    have := c l hi
    simp only [Nat.zero_add] at this ⊢
    simp only [foldCoinsAt, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi, Option.getD_some]
    exact keep _ (by omega) this
  · rw [List.getElem_set_ne hil]
    exact c i hi

theorem slotCount_eq (S : Constraints) (l : Nat) : slotCount S l = (levelOf S.m l).queries := by
  simp only [slotCount]
  rw [show ((levelOf S.m l).strata.flatMap fun c => (List.range (2 ^ c)).map fun s => (c, s)) =
    FlockSoundness.Refine.slotsOf (levelOf S.m l).strata from rfl]
  exact Deployed.slots_length _

theorem levelOf_eq (m l : Nat) (hl : l < levelsAt m) : levelOf m l = levelAt m l := schedule_getD m l hl

/-- **A block's draw keeps the schedule's lengths.** -/
theorem fit_set (elements : List E) (S : Constraints) (k : OpeningSlot) (oc : OpeningCoins E) (fit : oc.Fit S)
    (q : k.Q E S) (hq : q ∈ k.drawn elements S) : (k.set S oc q).Fit S := by
  have R3 := levelsAt_ge S.m
  obtain ⟨a, b, c, d, e, g⟩ := (fit_parts S oc).mp fit
  cases k with
  | point =>
    obtain ⟨z, -, rfl⟩ := List.mem_map.mp hq
    exact (fit_parts S _).mpr ⟨by simp [OpeningSlot.set], b, c, d, e, g⟩
  | batch => exact fit
  | lanes l =>
    refine fit_setFold S l _ oc fit fun fc hl ⟨_, f2, f3, f4, f5⟩ => ⟨?_, f2, f3, f4, f5⟩
    have := ((mem_seqs _).mp hq).1
    simp only [lanesAt]
    rw [← levelOf_eq S.m l (by omega)]
    exact this
  | samples l =>
    change List (List E × E) at q
    change q ∈ sampleDraws elements ((levelOf S.m (l + 1)).cols + 4) at hq
    obtain ⟨z₀, β₀, z₁, β₁, hqe⟩ : ∃ (z₀ : Fin ((levelOf S.m (l + 1)).cols + 4) → E) (β₀ : E)
        (z₁ : Fin ((levelOf S.m (l + 1)).cols + 4) → E) (β₁ : E),
        q = [(List.ofFn z₀, β₀), (List.ofFn z₁, β₁)] := by
      unfold sampleDraws at hq
      simp only [List.mem_flatMap, List.mem_map] at hq
      obtain ⟨z₀, -, β₀, -, z₁, -, β₁, -, h⟩ := hq
      exact ⟨z₀, β₀, z₁, β₁, h.symm⟩
    refine fit_setFold S l _ oc fit fun fc hl ⟨f1, _, _, f4, f5⟩ => ⟨f1, ?_, ?_, f4, f5⟩
    · show q.length = 2
      rw [hqe]; rfl
    · intro zb hzb
      change zb ∈ q at hzb
      rw [hqe] at hzb
      rw [← levelOf_eq S.m (l + 1) (by omega)]
      simp only [List.mem_cons, List.mem_nil_iff, or_false] at hzb
      rcases hzb with rfl | rfl <;> simp
  | query l =>
    refine fit_setFold S l _ oc fit fun fc hl ⟨f1, f2, f3, _, _⟩ => ⟨f1, f2, f3, ?_, ?_⟩
    · show (toQueryCoins (slotCount S l) (alphaCount S l) q).queries.length = _
      unfold toQueryCoins
      rw [List.length_ofFn, slotCount_eq, levelOf_eq S.m l (by omega)]
    · simp [toQueryCoins, alphaCount, levelOf_eq S.m l (by omega)]
  | lastRounds =>
    have := ((mem_seqs _).mp hq).1
    rw [lastIndex, length_schedule, levelOf_eq S.m _ (by omega)] at this
    refine (fit_parts S _).mpr ⟨a, b, c, ?_, e, g⟩
    simp only [OpeningSlot.set, this, levelAt]
    simp only [show levelsAt S.m - 1 ≠ 0 by omega, ↓reduceIte]
  | lastQuery =>
    have e' : levelOf S.m (lastIndex S.m) = levelAt S.m (levelsAt S.m - 1) := by
      rw [lastIndex, length_schedule, levelOf_eq S.m _ (by omega)]
    refine (fit_parts S _).mpr ⟨a, b, c, d, ?_, ?_⟩
    · show (toQueryCoins (slotCount S (lastIndex S.m)) (alphaCount S (lastIndex S.m)) q).queries.length = _
      unfold toQueryCoins
      rw [List.length_ofFn, slotCount_eq, e']
    · simp [OpeningSlot.set, toQueryCoins, alphaCount, e']

/-- **Every coins of the opening's product have the schedule's lengths**, from the zero coins. -/
theorem fit_openingProduct (elements : List E) (S : Constraints) :
    ∀ oc ∈ openingProduct elements S (zeroOpeningCoins S.m), oc.Fit S := by
  refine blocksProduct_all _ _ (fun b hb c hc q hq => ?_) _ (zeroOpeningCoins_fit S)
  obtain ⟨k, -, rfl⟩ := List.mem_map.mp hb
  exact fit_set elements S k c hc q hq

end slots

/-! ## The repetitions' coins -/

section repetitions

/-- **A block of the opening's coins splits the repetitions' coins**: the front's draws paired with the opening's
    coins, a block of the opening's set in the repetition's coins as `set` sets it. -/
theorem splits_front {E : Type} {S : Constraints} {Q : Type} (front : List (FrontDraw E S))
    (openings outer : List (OpeningCoins E))
    (inner : List Q) (setO : OpeningCoins E → Q → OpeningCoins E) (set : RepetitionCoins E S → Q → RepetitionCoins E S)
    (h : ∀ oc t q, set (frontCoins oc t) q = frontCoins (setO oc q) t) (split : Splits openings outer inner setO) :
    Splits ((Transfer.pairs front openings).map fun (t, oc) => frontCoins oc t)
      ((Transfer.pairs front outer).map fun (t, oc) => frontCoins oc t) inner set := by
  unfold Splits Transfer.pairs at *
  simp only [List.map_flatMap, List.map_map, Function.comp_def, List.flatMap_assoc, List.flatMap_map, h]
  refine List.Perm.flatMap_left _ fun t _ => ?_
  have := split.map fun oc => frontCoins oc t
  simpa only [List.map_flatMap, List.map_map, Function.comp_def] using this

variable {E : Type} [Field E]

variable (elements : List E) (S : Constraints) (base : OpeningCoins E) (front : List (FrontDraw E S))

/-- The repetitions' coins: the front's draws paired with the opening's. -/
def repetitionProduct : List (RepetitionCoins E S) :=
  (Transfer.pairs front (openingProduct elements S base)).map fun (t, oc) => frontCoins oc t

/-- **Every repetition's coins have the schedule's lengths**, the opening's product from the zero coins. -/
theorem fit_repetitionProduct : ∀ rc ∈ repetitionProduct elements S (zeroOpeningCoins S.m) front, rc.opening.Fit S := by
  intro rc hrc
  obtain ⟨⟨t, oc⟩, hp, rfl⟩ := List.mem_map.mp hrc
  exact fit_openingProduct elements S oc (List.mem_flatMap.mp hp |>.elim fun _ ⟨_, h⟩ => by
    obtain ⟨_, h, e⟩ := List.mem_map.mp h; cases e; exact h)

/-- The repetitions' coins but for one block of the opening's. -/
def outerDraws (k : OpeningSlot) : List (RepetitionCoins E S) :=
  (Transfer.pairs front (blocksProduct (((openingSlots S).erase k).map (OpeningSlot.block elements S)) base)).map
    fun (t, oc) => frontCoins oc t

theorem splits_batch :
    Splits (repetitionProduct elements S base front) (outerDraws elements S base front .batch) elements (setBatch S) :=
  splits_front _ _ _ _ _ _ (fun _ _ _ => rfl) (splits_slot elements S base .batch (by simp [openingSlots]))

theorem splits_samples (l : Nat) (hl : l < lastIndex S.m) :
    Splits (repetitionProduct elements S base front) (outerDraws elements S base front (.samples l))
      (sampleDraws elements ((levelOf S.m (l + 1)).cols + 4)) (setSamples S l) :=
  splits_front _ _ _ _ _ _ (fun _ _ _ => rfl)
    (splits_slot elements S base (.samples l) (by simp [openingSlots, hl]))

theorem splits_query (l : Nat) (hl : l < lastIndex S.m) :
    Splits (repetitionProduct elements S base front) (outerDraws elements S base front (.query l))
      (draws elements (slotCount S l + alphaCount S l + 1)) fun p r => setQuery l p (toQueryCoins _ _ r) :=
  splits_front _ _ _ _ _ _ (fun _ _ _ => rfl)
    (splits_slot elements S base (.query l) (by simp [openingSlots, hl]))

/-- Level l's lanes' block: a level's below the last, the last level's at it. -/
def laneSlot (l : Nat) : OpeningSlot := if l < lastIndex S.m then .lanes l else .lastRounds

theorem splits_lanes (l : Nat) (hl : l ≤ lastIndex S.m) :
    Splits (repetitionProduct elements S base front) (outerDraws elements S base front (laneSlot S l))
      (seqs (wides elements) (levelOf S.m l).lanes) (setLanes S l) := by
  by_cases h : l < lastIndex S.m
  · have e : laneSlot S l = .lanes l := by simp [laneSlot, h]
    rw [e]
    exact splits_front _ _ _ _ _ _ (fun _ _ _ => by simp [setLanes, h, OpeningSlot.set, setFold, frontCoins])
      (splits_slot elements S base (.lanes l) (by simp [openingSlots, h]))
  · have e : laneSlot S l = .lastRounds := by simp [laneSlot, h]
    have hR : l = lastIndex S.m := by omega
    rw [e]
    subst hR
    exact splits_front _ _ _ _ _ _ (fun _ _ _ => by simp [setLanes, OpeningSlot.set, frontCoins])
      (splits_slot elements S base .lastRounds (by simp [openingSlots]))

end repetitions

end Constructions.FlockTyped
