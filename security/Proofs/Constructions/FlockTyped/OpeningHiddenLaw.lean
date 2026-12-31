module

public import Proofs.Constructions.FlockTyped.OpeningLevels
public import constructions.FlockTyped.OpeningHiddenProver

/-! The masked opening's hand-over, at a field of characteristic 2 (`handOver_holds`): on a true batched claim, the
check's lane claim on the honest messages is the folded front's, and with the pair's sums at the pair's coins it is the
blinded word's claim the prover sends. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset

variable {F : Type} [Field F] [CharP F 2] [Extension F]

/-! ## The masked schedule -/

omit [Field F] [CharP F 2] [Extension F] in
theorem hiddenSchedule_length (m : ℕ) : (hiddenSchedule m).length = levelsAt m := by
  simp [hiddenSchedule, schedule]

omit [Field F] [CharP F 2] [Extension F] in
theorem hiddenSchedule_getD (m l : ℕ) (hl : l < levelsAt m) :
    (hiddenSchedule m).getD l noLevel =
      if l = 0 then { levelAt m 0 with queries := hiddenQueries m } else levelAt m l := by
  obtain ⟨n, hn⟩ : ∃ n, levelsAt m = n + 1 := ⟨levelsAt m - 1, by omega⟩
  rcases l with _ | l
  · simp [hiddenSchedule, schedule, hn, List.range_succ_eq_map]
  · simp only [hiddenSchedule, schedule, hn, List.range_succ_eq_map, List.map_cons, List.modifyHead_cons,
      List.getD_cons_succ, List.map_map]
    simp [List.getD_eq_getElem?_getD, show l < n by omega]

omit [Field F] [CharP F 2] [Extension F] in
/-- The masked schedule has the plain one's levels but for level 0's queries. -/
theorem hiddenSchedule_shape (m l : ℕ) (hl : l < levelsAt m) :
    let lv := (hiddenSchedule m).getD l noLevel
    lv.cols = (levelAt m l).cols ∧ lv.lanes = (levelAt m l).lanes ∧ lv.rate = (levelAt m l).rate ∧
      lv.d = (levelAt m l).d := by
  rw [hiddenSchedule_getD m l hl]
  split_ifs with h <;> [subst h; skip] <;> exact ⟨rfl, rfl, rfl, rfl⟩

/-! ## The hand-over -/

variable (ω : ℕ → F) (c : F) {Digest : Type} [Inhabited Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (low : F → ℕ) (saltBits : ℕ) (pack : Word → F) (unpack : F → Word)

theorem inner_word_add (f : Front F) (u v : ℕ → Wide F) (a b : Wide F) :
    ({ f with word := fun y => f.word y + u y * a + v y * b } : Front F).inner =
      f.inner + ({ f with word := u } : Front F).inner * a + ({ f with word := v } : Front F).inner * b := by
  simp only [inner_eq, Finset.sum_mul, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun y _ => by ring

/-- **The hand-over holds**: on a true batched claim and coins of the masked schedule's lengths, the hand-over's
    equations hold of the honest numbers. -/
theorem handOver_holds (S : Constraints) (w : Witness S) (bl : Blinds F) (rep : ℕ) (b : Batched F F S)
    (k : HiddenCoins F) (h1 : 25 ≤ S.m) (h2 : S.m ≤ 35) (hfit : k.opening.FitAt (hiddenSchedule S.m) S)
    (hb : b.Holds pack w.table) :
    let r := hiddenOpening ω node leaf low saltBits pack unpack S w
      (hiddenCommit ω c node leaf saltBits pack unpack S w bl).1 bl rep b k
    Hold (handOver (laneClaim b.total r.2 k.opening) r.2.handOver k.pair) := by
  intro r
  have hr : r = _ := hiddenOpening_eq ..
  dsimp only at hr
  rw [hiddenRounds_eq] at hr
  obtain ⟨hpt, hlen, hper, -, -⟩ := hfit
  obtain ⟨hL3, hfl, hsum⟩ := schedule_shape S.m (by omega) h2
  set coins := k.opening.lanes0
  have hcoins : coins.length = firstLanes S.m := by
    have hk : 0 < k.opening.folds.length := by rw [hlen, hiddenSchedule_length]; omega
    obtain ⟨hr, -⟩ := hper 0 hk
    rw [hiddenSchedule_getD S.m 0 (by omega)] at hr
    simp only [↓reduceIte, levelAt] at hr
    simp only [coins, OpeningCoins.lanes0, List.headD_eq_head?_getD, List.head?_eq_getElem? ]
    rw [List.getElem?_eq_getElem hk]
    simpa using hr
  set f₀ := (firstFront S (packed pack w) b k.opening).1 with hf₀
  have hsize : f₀.size = 2 ^ (S.m - 7) := rfl
  -- the check's start is the front's claim
  have hbegin : (begin b.total (sample (packed pack w) k.opening.point).2 f₀.message k.opening.point
      k.opening.batch).claim = (f₀.inner, f₀.message) := by
    rw [hf₀, firstFront_eq]
    exact begin_tracks pack S w b k.opening hpt hb
  -- the lane rounds but the last
  have hdiv : 2 ^ coins.dropLast.length ∣ f₀.size := by
    rw [hsize, List.length_dropLast, hcoins]
    exact Nat.pow_dvd_pow 2 (by omega)
  have hl := rounds_correct (F := F) false f₀ coins.dropLast hdiv
  set f' := (f₀.rounds false coins.dropLast).1 with hf'
  have h2' : 2 ∣ f'.size := by
    rw [hf', (rounds_halves coins.dropLast f₀).1, halveAll_size, hsize, List.length_dropLast, hcoins]
    refine ⟨2 ^ (S.m - 7 - firstLanes S.m), ?_⟩
    rw [← pow_succ', Nat.pow_div (by omega) (by norm_num)]
    congr 1; omega
  have hlast := lane_halve f' (coins.getLastD 0) h2'
  -- the check's lane claim is the halved front's
  have hclaim : laneClaim b.total r.2 k.opening = (f'.halve (coins.getLastD 0)).inner := by
    rw [hr]
    show lane (lanes (begin b.total (sample (packed pack w) k.opening.point).2 f₀.message k.opening.point
      k.opening.batch).claim (f₀.rounds false coins.dropLast).2 coins.dropLast).1
      (lanes (begin b.total (sample (packed pack w) k.opening.point).2 f₀.message k.opening.point
      k.opening.batch).claim (f₀.rounds false coins.dropLast).2 coins.dropLast).2 (coins.getLastD 0) = _
    rw [hbegin, hl, hlast]
  set g := f'.halve (coins.getLastD 0)
  have hh : r.2.handOver = ⟨({ g with word := bl.word (2 * rep) } : Front F).inner,
      ({ g with word := bl.word (2 * rep + 1) } : Front F).inner,
      ({ g with word := fun y => g.word y + bl.word (2 * rep) y * k.pair.1 + bl.word (2 * rep + 1) y * k.pair.2 } :
        Front F).inner, bl.padding ((hiddenSchedule S.m).getD 0 noLevel) rep coins k.pair⟩ := by
    rw [hr]
  rw [hclaim, hh, inner_word_add]
  intro e he
  simp only [handOver, List.mem_cons, List.mem_nil_iff, or_false] at he
  rcases he with rfl | rfl <;> exact (zero_add _).symm

end Constructions.FlockTyped
