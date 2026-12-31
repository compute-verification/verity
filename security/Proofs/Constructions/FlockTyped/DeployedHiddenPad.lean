module

public import Proofs.Constructions.FlockTyped.DeployedOpeningRun
public import Proofs.Flock.Soundness.Discharge.ZkExec.VerdictLigPad
public import constructions.FlockTyped.OpeningHidden
public import Proofs.Constructions.FlockTyped.OpeningAsk

/-! The padding's codeword against the deployed one (`padAt_deployed`): the deployed `Zk.padAt` at a position's `Ŵ`s
is the typed `padAt` at that position under `wide`, its monomials built by the same recursion on the top bit. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open _root_.Flock (F128 F256)
open FlockSoundness.Discharge.ZkExec (padStep padAt_foldl)
open Finset (range)

theorem foldl_bits {F : Type} [CommMonoid F] (w : ℕ → F) (b : ℕ → Bool) :
    ∀ (n : ℕ) (a : F), (List.range n).foldl (fun acc i => if b i then acc * w i else acc) a =
      a * ∏ i ∈ range n, if b i then w i else 1
  | 0, a => by simp
  | n + 1, a => by
    rw [List.range_succ, List.foldl_append, foldl_bits w b n, List.foldl_cons, List.foldl_nil, Finset.prod_range_succ]
    split <;> simp [mul_assoc]

/-- A product over k's bits is the product over the bits below its top one, times the top one's. -/
theorem bits_top {F : Type} [CommMonoid F] (w : ℕ → F) (n k : ℕ) (h0 : 0 < k) (hk : k < 2 ^ n) :
    (∏ i ∈ range n, if k.testBit i then w i else 1) =
      (∏ i ∈ range n, if (k - 2 ^ k.log2).testBit i then w i else 1) * w k.log2 := by
  have hle := Nat.log2_self_le (n := k) (by omega)
  have hlt := Nat.lt_log2_self (n := k)
  have htn : k.log2 < n := (Nat.log2_lt (by omega)).2 hk
  generalize ht : k.log2 = t at hle hlt htn ⊢
  have hx : k - 2 ^ t < 2 ^ t := by rw [pow_succ] at hlt; omega
  generalize hxd : k - 2 ^ t = x at hx ⊢
  have hkx : k = 2 ^ t + x := by omega
  rw [hkx]
  have mem : t ∈ range n := Finset.mem_range.2 htn
  rw [← Finset.mul_prod_erase _ _ mem, ← Finset.mul_prod_erase _ (fun i => if x.testBit i then w i else 1) mem,
    Nat.testBit_two_pow_add_eq, Nat.testBit_lt_two_pow hx]
  simp only [Bool.not_false, ite_true, Bool.false_eq_true, ite_false, one_mul]
  rw [mul_comm]
  congr 1
  refine Finset.prod_congr rfl fun i hi => ?_
  have hne := Finset.ne_of_mem_erase hi
  rcases Nat.lt_or_gt_of_ne hne with h | h
  · rw [Nat.testBit_two_pow_add_gt h]
  · rw [Nat.testBit_lt_two_pow (show 2 ^ t + x < 2 ^ i from lt_of_lt_of_le (by rw [pow_succ]; omega)
      (Nat.pow_le_pow_right (by omega) h)), Nat.testBit_lt_two_pow (lt_of_lt_of_le hx
      (Nat.pow_le_pow_right (by omega) h.le))]

/-- The typed monomial X̂_i at position p, on `cols + 1` bits. -/
abbrev xhatAt (cols p i : ℕ) : F128 := xhat omega (svTable omega (cols + 1)) (cols + 1) p i

theorem xhatAt_eq (cols p i : ℕ) : xhatAt cols p i = ∏ j ∈ range (cols + 1),
    if i.testBit j then (whats omega (svTable omega (cols + 1)) p (cols + 1)).getD j 0 else 1 := by
  rw [xhatAt, xhat, xhatFrom, foldl_bits, one_mul]

theorem xhatAt_top (cols p i : ℕ) (h0 : 0 < i) (hi : i < 2 ^ (cols + 1)) :
    xhatAt cols p i = xhatAt cols p (i - 2 ^ i.log2) * (whats omega (svTable omega (cols + 1)) p (cols + 1)).getD i.log2 0 := by
  rw [xhatAt_eq, xhatAt_eq, bits_top _ _ _ h0 hi]

theorem xhatAt_zero (cols p : ℕ) : xhatAt cols p 0 = 1 := by
  rw [xhatAt_eq]; simp

/-- `Zk.padAt`'s loop after n steps: its monomials are the typed X̂_k, and its sum the typed sum under `wide`. -/
theorem padFold_typed (cols p : ℕ) (hc : cols < 64) (ybar : Array F256) :
    let ws := _root_.Flock.whats (_root_.Flock.svTable (cols + 1)) p (cols + 1)
    ∀ n, n ≤ 2 ^ (cols + 1) →
      ((List.range' 0 n).foldl (padStep ws ybar) (#[1], 0)).1.size = max n 1 ∧
      (∀ k < max n 1, ((List.range' 0 n).foldl (padStep ws ybar) (#[1], 0)).1[k]! = xhatAt cols p k) ∧
      ((List.range' 0 n).foldl (padStep ws ybar) (#[1], 0)).2 =
        wide ((List.range n).foldl (fun acc i => acc + unwide ybar[i]! * xhatAt cols p i) 0) := by
  intro ws n
  induction n with
  | zero =>
    intro _
    refine ⟨rfl, fun k hk => ?_, rfl⟩
    obtain rfl : k = 0 := by omega
    rw [xhatAt_zero]; rfl
  | succ n ih =>
    intro hn
    obtain ⟨hsz, hxs, hacc⟩ := ih (by omega)
    rw [List.range'_concat, List.foldl_append, List.foldl_cons, List.foldl_nil, Nat.zero_add, Nat.one_mul,
      List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]
    generalize (List.range' 0 n).foldl (padStep ws ybar) (#[1], 0) = s at hsz hxs hacc
    unfold padStep
    by_cases h0 : n > 0
    · rw [ite_eq_left_of_eq_true _ _ (eq_true h0)]
      have hsz' : s.1.size = n := by rw [hsz]; omega
      have hn2 : n - 2 ^ n.log2 < n := by
        have := Nat.log2_self_le (n := n) (by omega); have := Nat.one_le_two_pow (n := n.log2); omega
      have hpush : (s.1.push (s.1[n - 2 ^ n.log2]! * ws[n.log2]!))[n]! = s.1[n - 2 ^ n.log2]! * ws[n.log2]! := by
        rw [getElem!_pos _ n (by simp [hsz'])]
        simp [Array.getElem_push, hsz']
      have hlast : (s.1.push (s.1[n - 2 ^ n.log2]! * ws[n.log2]!))[n]! = xhatAt cols p n := by
        rw [hpush, hxs _ (by omega), xhatAt_top cols p n h0 (by omega), whats_get cols p (cols + 1) _ hc]
      refine ⟨by simp [hsz'], fun k hk => ?_, ?_⟩
      · rcases Nat.lt_or_ge k n with hk' | hk'
        · have : (s.1.push (s.1[n - 2 ^ n.log2]! * ws[n.log2]!))[k]! = s.1[k]! := by
            rw [getElem!_pos _ k (by simp [hsz']; omega), getElem!_pos _ k (by omega)]
            simp [Array.getElem_push, hsz', hk']
          rw [this]
          exact hxs k (by omega)
        · obtain rfl : k = n := by omega
          exact hlast
      · rw [hacc, hlast, wide_add, wide_smul]; rfl
    · rw [ite_eq_right_of_eq_false _ _ (eq_false h0)]
      obtain rfl : n = 0 := by omega
      refine ⟨hsz, hxs, ?_⟩
      rw [hacc, hxs 0 (by omega), wide_add, wide_smul]; rfl

/-- **The padding's codeword is the deployed one**: at position p of a level of `cols + 1` bits, on at most `2^cols`
coefficients, the deployed `Zk.padAt` is the typed `padAt` at `Zk.PAD_C`, the coefficients read by `unwide`. -/
theorem padAt_deployed (cols p : ℕ) (hc : cols < 64) (ybar : Array F256) (hy : ybar.size ≤ 2 ^ cols) :
    _root_.Flock.Zk.padAt (_root_.Flock.whats (_root_.Flock.svTable (cols + 1)) p (cols + 1)) cols ybar =
      wide (padAt omega (0 : Wide F128) _root_.Flock.Zk.PAD_C cols (ybar.toList.map unwide) p) := by
  rw [padAt_foldl, (padFold_typed cols p hc ybar ybar.size (by rw [pow_succ]; omega)).2.2]
  unfold padAt
  rw [← wide_smul, whats_get cols p (cols + 1) cols hc]
  congr 2
  have hl : ybar.toList.map unwide = (List.range ybar.size).map fun i => unwide ybar[i]! := by
    refine List.ext_getElem (by simp) fun i h1 h2 => ?_
    simp only [List.getElem_map, List.getElem_range, Array.getElem_toList]
    rw [getElem!_pos ybar i (by simpa using h1)]
  rw [hl, range_zipIdx, List.foldl_map]
  rfl

theorem zip_zipIdx {α β : Type} [Inhabited α] [Inhabited β] (L : List α) (P : List β) (h : L.length = P.length) :
    (L.zip P).zipIdx = (List.range P.length).map fun j => ((L[j]!, P[j]!), j) := by
  refine List.ext_getElem (by simp [h]) fun i h1 h2 => ?_
  simp only [List.length_zipIdx, List.length_zip] at h1
  simp only [List.getElem_zipIdx, List.getElem_zip, List.getElem_map, List.getElem_range, Nat.zero_add]
  rw [getElem!_pos L i (by omega), getElem!_pos P i (by omega)]

/-- **The pair's and the padding's sum is the deployed one**: on level 0's opened rows of `2^lanes + 4` entries, the
deployed `extraE` is the typed `blindSum` at `Zk.PAD_C` under `wide`, the pair's coins and the padding read by
`unwide`. -/
theorem extra_deployed (pack : Word → F128) (word : F128 → Word) (hpw : ∀ x, pack (word x) = x) (lv : Level)
    (hc : lv.cols < 64) (rows : Array (Array F128)) (pos : List ℕ) (rep : ℕ) (hrep : rep < 2) (rho : F256 × F256)
    (alpha : List F128) (ybar : Array F256) (hy : ybar.size ≤ 2 ^ lv.cols) (hq : rows.size = pos.length)
    (hrows : ∀ j < pos.length, rows[j]!.size = 2 ^ lv.lanes + 4) (halpha : pos.length ≤ 2 ^ alpha.length) :
    FlockSoundness.Discharge.ZkExec.extraE rows pos.toArray (2 ^ lv.lanes) rep lv.cols rho alpha.toArray ybar =
      wide (blindSum omega pack _root_.Flock.Zk.PAD_C lv rep (unwide rho.1, unwide rho.2) (ybar.toList.map unwide)
        pos alpha (rows.toList.map (·.toList.map word))) := by
  unfold blindSum FlockSoundness.Discharge.ZkExec.extraE
  rw [zip_zipIdx _ _ (by simp [hq]), List.foldl_map, List.size_toArray, List.range'_eq_map_range]
  simp only [Nat.zero_add, List.map_id']
  symm
  refine (foldl_hom wide wide_add _ _ _ _ fun j hj => ?_).trans rfl
  have hj : j < pos.length := List.mem_range.mp hj
  have hrow : (rows.toList.map (·.toList.map word))[j]! = rows[j]!.toList.map word := by
    rw [getElem!_pos _ j (by simp; omega), List.getElem_map, Array.getElem_toList, getElem!_pos rows j (by omega)]
  have hent : ∀ i < 4, pack ((rows[j]!.toList.map word).getD (2 ^ lv.lanes + i) fun _ => false) =
      (rows[j]!)[2 ^ lv.lanes + i]! := fun i hi => by
    rw [List.getD_eq_getElem _ _ (by simp [hrows j hj]; omega), List.getElem_map, hpw, Array.getElem_toList,
      getElem!_pos rows[j]! _ (by rw [hrows j hj]; omega)]
  simp only [hrow]
  rw [hent _ (by omega), hent _ (by omega), wide_smul, eqList_table alpha j (by omega), wide_add, wide_add,
    wide_smul, wide_smul, padAt_deployed lv.cols _ hc ybar hy]
  have hp : pos.toArray[j]! = pos[j]! := by
    rw [getElem!_pos pos.toArray j (by simpa using hj), getElem!_pos pos j hj, List.getElem_toArray]
  rw [hp, show 2 ^ lv.lanes + (2 * rep + 1) = 2 ^ lv.lanes + 2 * rep + 1 by omega]
  rfl

/-- **Level 0's queries' sum is the deployed one**: on rows of at least `2^|fold|` entries, the deployed `consE0`
over their first `2^|fold|` is the typed `enforced` on the rows cut there. -/
theorem enforced0_deployed (pack : Word → F128) (word : F128 → Word) (hpw : ∀ x, pack (word x) = x)
    (fold : List (Wide F128)) (alpha : List F128) (rows : Array (Array F128)) (q : ℕ) (hq : rows.size = q)
    (hrows : ∀ j < q, 2 ^ fold.length ≤ rows[j]!.size) (halpha : q ≤ 2 ^ alpha.length) :
    FlockSoundness.Discharge.ZkExec.consE0 rows q (2 ^ fold.length) alpha.toArray (fold.toArray.map wide) =
      wide (enforced pack fold alpha ((rows.toList.map (·.toList.map word)).map (·.take (2 ^ fold.length)))) := by
  have hcut : (rows.toList.map (·.toList.map word)).map (·.take (2 ^ fold.length)) =
      (rows.map (·.extract 0 (2 ^ fold.length))).toList.map (·.toList.map word) := by
    simp only [List.map_map, Array.toList_map]
    refine List.map_congr_left fun r _ => ?_
    simp [List.map_take]
  rw [hcut, enforced_deployed pack word hpw fold alpha _ q (by simpa using hq) (fun j hj => by
    rw [getElem!_pos _ j (by simp; omega), Array.getElem_map, Array.size_extract, ← getElem!_pos rows j (by omega),
      Nat.min_eq_left (hrows j hj), Nat.sub_zero]) halpha]
  unfold FlockSoundness.Discharge.ZkExec.consE0 FlockSoundness.Refine.consE
  refine List.foldl_ext _ _ _ fun e j hj => ?_
  have hj : j < q := List.mem_range.mp hj
  have hr : (rows.map (·.extract 0 (2 ^ fold.length)))[j]! = rows[j]!.extract 0 (2 ^ fold.length) := by
    rw [getElem!_pos _ j (by simp; omega), Array.getElem_map, getElem!_pos rows j (by omega)]
  rw [hr, Array.size_extract, Nat.min_eq_left (hrows j hj), Nat.sub_zero]
  congr 2
  refine List.foldl_ext _ _ _ fun a l hl => ?_
  have hl : l < 2 ^ fold.length := List.mem_range.mp hl
  rw [getElem!_pos (rows[j]!.extract 0 (2 ^ fold.length)) l (by simp; have := hrows j hj; omega),
    Array.getElem_extract, getElem!_pos rows[j]! l (by have := hrows j hj; omega)]
  simp only [Nat.zero_add]

end Constructions.FlockTyped.Deployed
