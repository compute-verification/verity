import Proofs.Flock.Argument.Complete.Reply
import Proofs.Flock.Argument.Run.Record
import Proofs.Flock.Claims.Complete.Coins
import Proofs.Core.UnionBound

/-!
# The outer coins are rarely one

`outerOne`: a zerocheck outer coin of the run is one, as the honest session reads it. `outerBound`: over the
uniform live coins that has probability at most `2·(t.m − 13)/2^128`, the union bound over two repetitions of
`t.m − 13` elements, each a uniform field element (`pr_element`, through the record's wire `elements`).

`coinRead` is the fact of bytes under it: the element the session reads from a coin message (`coinOf`, two
little-endian words at bytes `16 i` and `16 i + 8`) is the element the record's wire reads from the same bits
(`elements`) where it is one, and a missing or shorter message is not read as one. So the honest prover and
the verifier's record read the same outer coins.
-/

set_option autoImplicit false

namespace FlockArgument

open Verity Verity.Flock.Argument FlockDeploy FlockLevel3
open FlockComplete.JsonRT (be8)
open Rounds (Message)

local notation "𝔽" => FlockLevel3.GF128

/-- One element of a round's uniform coins is a given field element with probability at most `2^-128`. -/
theorem pr_element (n : ℕ) (i : Fin n) (a : 𝔽) :
    Claims.Pr (fun c : Fin (128 * n) → Bool => elements n c i = a) ≤ 1 / 2 ^ 128 := by
  refine le_of_eq_of_le (FlockComplete.Pr_equiv (elements n) fun f : Fin n → 𝔽 => f i = a) ?_
  refine Pouw.pr_le_of_update (Ω := fun _ : Fin n => 𝔽) i _ fun ξ => ?_
  simp only [Function.update_self]
  refine le_of_eq ?_
  rw [← Pouw.Pr_eq_pr, FlockComplete.Pr_eq_const, card_F]
  norm_num

/-- **An event of one round's coin message** has the probability it has over that round's bits, and none where
the round does not exist. -/
theorem pr_message (E : Option Message → Prop) {δ : ℝ} (hδ : 0 ≤ δ) (hnone : ¬ E none)
    (hE : ∀ n, Claims.Pr (fun c : Fin (128 * n) → Bool => E (some (List.ofFn c))) ≤ δ) :
    ∀ (L : List (Fin 2 × ℕ)) (j : ℕ), Claims.Pr (fun ω : RoundCoins L => E (RoundCoins.message L ω j)) ≤ δ
  | [], j => by
      show Claims.Pr (fun _ : RoundCoins [] => E none) ≤ δ
      rw [Claims.Pr_congr (q := fun _ => False) fun _ => iff_false_intro hnone, Claims.Pr_false]
      exact hδ
  | r :: L, 0 =>
      (Pouw.pr_split_fst_le (Equiv.refl ((Fin (128 * r.2) → Bool) × RoundCoins L))
        fun c => E (some (List.ofFn c))).trans (hE r.2)
  | r :: L, j + 1 =>
      (Pouw.pr_split_fst_le (Equiv.prodComm (Fin (128 * r.2) → Bool) (RoundCoins L))
        fun ω' => E (RoundCoins.message L ω' j)).trans (pr_message E hδ hnone hE L j)

/-- **The session reads the element the record's wire reads**, stated: if the session reads element `i` of a
coin message of `128 n` bits as one, `i < n` and the wire's element `i` of those bits is one; and it reads no
one where there is no message. -/
def CoinRead : Prop :=
  (∀ i, FlockComplete.coinOf (Claims.toMsg (bytesOf none)) i ≠ 1) ∧
    ∀ (n : ℕ) (c : Fin (128 * n) → Bool) (i : ℕ),
      FlockComplete.coinOf (Claims.toMsg (bytesOf (some (List.ofFn c)))) i = 1 →
        ∃ h : i < n, elements n c ⟨i, h⟩ = GF128.of 1

/-! ## Eight bytes as one word -/

private def pack (a : Nat → UInt8) : UInt64 :=
  (List.range 8).foldl (fun x i => x ||| (a i).toUInt64 <<< (8 * i).toUInt64) 0
private theorem u64OfLE_eq (b : ByteArray) (o : Nat) : _root_.Flock.u64OfLE b o = pack fun i => b.get! (o + i) := by
  simp [_root_.Flock.u64OfLE, pack, Std.Legacy.Range.forIn_eq_forIn_range', Std.Legacy.Range.size, List.range', List.range, List.range.loop]
private theorem term (x : UInt8) (k : Nat) (hk : k < 8) :
    x.toNat <<< ((8 * k).toUInt64.toNat % 64) % 2 ^ 64 = x.toNat * 2 ^ (8 * k) := by
  have hx := x.toNat_lt
  interval_cases k <;> simp [Nat.shiftLeft_eq] <;> omega
private theorem pack_one (a : Nat → UInt8) (h : pack a = 1) : a 0 = 1 ∧ ∀ k, 0 < k → k < 8 → a k = 0 := by
  have hn := congrArg UInt64.toNat h
  have hb := fun k => (a k).toNat_lt
  simp only [pack, List.range, List.range.loop, List.foldl, UInt64.toNat_or, UInt64.toNat_shiftLeft,
    UInt8.toNat_toUInt64, UInt64.toNat_zero] at hn
  rw [term _ 0 (by omega), term _ 1 (by omega), term _ 2 (by omega), term _ 3 (by omega), term _ 4 (by omega),
    term _ 5 (by omega), term _ 6 (by omega), term _ 7 (by omega)] at hn
  have h1 : UInt64.toNat 1 = 1 := rfl
  rw [h1] at hn
  have split : ∀ {x y z : Nat}, x ||| y ≤ z → x ≤ z ∧ y ≤ z := fun h =>
    ⟨Nat.left_le_or.trans h, Nat.right_le_or.trans h⟩
  obtain ⟨p7, t7⟩ := split (le_of_eq hn)
  obtain ⟨p6, t6⟩ := split p7
  obtain ⟨p5, t5⟩ := split p6
  obtain ⟨p4, t4⟩ := split p5
  obtain ⟨p3, t3⟩ := split p4
  obtain ⟨p2, t2⟩ := split p3
  obtain ⟨p1, t1⟩ := split p2
  norm_num at t1 t2 t3 t4 t5 t6 t7
  have z : ∀ k, 0 < k → k < 8 → (a k).toNat = 0 := by
    intro k h0 h8
    interval_cases k <;> omega
  refine ⟨?_, fun k h0 h8 => UInt8.toNat_inj.1 (z k h0 h8)⟩
  rw [z 1 (by omega) (by omega), z 2 (by omega) (by omega), z 3 (by omega) (by omega), z 4 (by omega) (by omega),
    z 5 (by omega) (by omega), z 6 (by omega) (by omega), z 7 (by omega) (by omega)] at hn
  simp at hn
  exact UInt8.toNat_inj.1 hn
private theorem pack_zero (a : Nat → UInt8) (h : pack a = 0) : ∀ k, k < 8 → a k = 0 := by
  have hn := congrArg UInt64.toNat h
  have hb := fun k => (a k).toNat_lt
  simp only [pack, List.range, List.range.loop, List.foldl, UInt64.toNat_or, UInt64.toNat_shiftLeft,
    UInt8.toNat_toUInt64, UInt64.toNat_zero] at hn
  rw [term _ 0 (by omega), term _ 1 (by omega), term _ 2 (by omega), term _ 3 (by omega), term _ 4 (by omega),
    term _ 5 (by omega), term _ 6 (by omega), term _ 7 (by omega)] at hn
  have split : ∀ {x y z : Nat}, x ||| y ≤ z → x ≤ z ∧ y ≤ z := fun h =>
    ⟨Nat.left_le_or.trans h, Nat.right_le_or.trans h⟩
  obtain ⟨p7, t7⟩ := split (le_of_eq hn)
  obtain ⟨p6, t6⟩ := split p7
  obtain ⟨p5, t5⟩ := split p6
  obtain ⟨p4, t4⟩ := split p5
  obtain ⟨p3, t3⟩ := split p4
  obtain ⟨p2, t2⟩ := split p3
  obtain ⟨p1, t1⟩ := split p2
  obtain ⟨-, t0⟩ := split p1
  norm_num at t0 t1 t2 t3 t4 t5 t6 t7
  intro k h8
  refine UInt8.toNat_inj.1 ?_
  interval_cases k <;> simp_all
private theorem get!_of_le (b : ByteArray) (i : Nat) (h : b.size ≤ i) : b.get! i = 0 := by
  simp [ByteArray.get!, h]; rfl
private theorem get!_of_lt (b : ByteArray) (i : Nat) (h : i < b.size) : b.get! i = b[i] := by
  simp [ByteArray.get!, h, ByteArray.getElem_eq_getElem_data]
private theorem toBytes_ofFn (n : Nat) (c : Fin (128 * n) → Bool) :
    ∃ B, toBytes (List.ofFn c) = some B ∧ B.size = 16 * n := by
  have hw : (List.ofFn c).toArray.size % 8 = 0 := by simp; omega
  refine ⟨_, by unfold toBytes; exact ite_eq_left hw, ?_⟩
  rw [bytesOfBits_size]; simp; omega
/-- **The session reads the element the record's wire reads.** -/
theorem coinRead : CoinRead := by
  refine ⟨fun i h => ?_, fun n c i h => ?_⟩
  · have hlo : _root_.Flock.u64OfLE (bytesOf none) (16 * i) = 1 := by
      have := congrArg _root_.Flock.F128.lo h
      simp only [FlockComplete.coinOf, Claims.ofMsg_toMsg] at this
      exact this
    rw [u64OfLE_eq] at hlo
    have h0 := (pack_one _ hlo).1
    rw [get!_of_le _ _ (by simp [bytesOf])] at h0
    exact absurd h0 (by decide)
  · obtain ⟨B, hB, hsz⟩ := toBytes_ofFn n c
    have hbo : bytesOf (some (List.ofFn c)) = B := by simp [bytesOf, hB]
    rw [hbo] at h
    have hlo : _root_.Flock.u64OfLE B (16 * i) = 1 :=
      (by simpa [FlockComplete.coinOf] using congrArg _root_.Flock.F128.lo h :
        _root_.Flock.u64OfLE B (16 * i) = _root_.Flock.F128.lo 1).trans rfl
    have hhi : _root_.Flock.u64OfLE B (16 * i + 8) = 0 :=
      (by simpa [FlockComplete.coinOf] using congrArg _root_.Flock.F128.hi h :
        _root_.Flock.u64OfLE B (16 * i + 8) = _root_.Flock.F128.hi 1).trans rfl
    rw [u64OfLE_eq] at hlo hhi
    obtain ⟨h0, hrest⟩ := pack_one _ hlo
    have hz := pack_zero _ hhi
    have hin : i < n := by
      by_contra hn
      rw [get!_of_le _ _ (by omega)] at h0
      exact absurd h0 (by decide)
    refine ⟨hin, ?_⟩
    rw [elements_apply]
    have hbits := elementOf_bits hB (i := i) (by omega)
    have hfun : (fun j : Fin 128 => (List.ofFn c).getD (128 * i + j.val) false) =
        fun j : Fin 128 => c ⟨128 * i + j.val, by omega⟩ := by
      funext j
      have hj : 128 * i + j.val < 128 * n := by omega
      simp [List.getD_eq_getElem?_getD, hj]
    refine (congrArg elementOf hfun.symm).trans (hbits.trans (congrArg GF128.of ?_))
    have hk : ∀ k (hk : k < 16), (B.extract (16 * i) (16 * i + 16))[k]'(by
        rw [ByteArray.size_extract]; omega) = B.get! (16 * i + k) := by
      intro k hk
      rw [ByteArray.getElem_extract, get!_of_lt _ _ (by omega)]
    have hdata : (B.extract (16 * i) (16 * i + 16)).data = #[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] := by
      apply Array.ext
      · show (B.extract (16 * i) (16 * i + 16)).size = 16
        rw [ByteArray.size_extract]; omega
      · intro k h1 h2
        have hk16 : k < 16 := by simpa using h2
        rw [← ByteArray.getElem_eq_getElem_data, hk k hk16]
        by_cases hk0 : k = 0
        · subst hk0; simpa using h0
        · by_cases hk8 : k < 8
          · rw [hrest k (by omega) hk8]
            interval_cases k <;> simp_all
          · have := hz (k - 8) (by omega)
            rw [show 16 * i + 8 + (k - 8) = 16 * i + k by omega] at this
            rw [this]
            interval_cases k <;> simp_all
    have harr : (#[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] : Array UInt8).reverse =
        (be8 (1 : _root_.Flock.F128).hi ++ be8 (1 : _root_.Flock.F128).lo).toArray := by
      have e1 : (1 : _root_.Flock.F128).hi = 0 := rfl
      have e2 : (1 : _root_.Flock.F128).lo = 1 := rfl
      rw [e1, e2]
      simp [be8]
      decide
    rw [hdata, harr]
    exact f128OfBytes_be8 1

variable (s : Setting) (t : _root_.Flock.Stmt)

/-- **A zerocheck outer coin is one**: element `i < t.m − 13` of the second coin round of a repetition, as
the session reads it. -/
def outerOne (ω : Live s) : Prop :=
  ∃ q < 2, ∃ i < t.m - 13,
    FlockComplete.coinOf (Claims.toMsg (bytesOf
      (RoundCoins.message (rounds s) ω.2 (1 + q * s.schedule.plan.length)))) i = 1

/-- **The outer coins are one with probability at most `2·(t.m − 13)/2^128`** over the live coins. -/
theorem outerBound : Claims.Pr (outerOne s t) ≤ 2 * ((t.m - 13 : ℕ) : ℝ) / 2 ^ 128 := by
  have hread := coinRead
  have hone : ∀ (j i : ℕ), Claims.Pr (fun ω : Live s =>
      FlockComplete.coinOf (Claims.toMsg (bytesOf (RoundCoins.message (rounds s) ω.2 j))) i = 1) ≤ 1 / 2 ^ 128 := by
    intro j i
    refine (Pouw.pr_split_fst_le (Equiv.prodComm _ (RoundCoins (rounds s)))
      fun ω' => FlockComplete.coinOf (Claims.toMsg (bytesOf (RoundCoins.message (rounds s) ω' j))) i = 1).trans ?_
    refine pr_message (fun m => FlockComplete.coinOf (Claims.toMsg (bytesOf m)) i = 1) (by positivity)
      (hread.1 i) (fun n => ?_) (rounds s) j
    by_cases hi : i < n
    · refine (Claims.Pr_mono fun c hc => ?_).trans (pr_element n ⟨i, hi⟩ (GF128.of 1))
      obtain ⟨_, h⟩ := hread.2 n c i hc
      exact h
    · rw [Claims.Pr_congr (q := fun _ => False) fun c => iff_false_intro fun hc => hi (hread.2 n c i hc).1,
        Claims.Pr_false]
      positivity
  have hrep : ∀ q : ℕ, Claims.Pr (fun ω : Live s => ∃ i ∈ List.range (t.m - 13),
      FlockComplete.coinOf (Claims.toMsg (bytesOf
        (RoundCoins.message (rounds s) ω.2 (1 + q * s.schedule.plan.length)))) i = 1) ≤
      ((t.m - 13 : ℕ) : ℝ) / 2 ^ 128 := by
    intro q
    refine (FlockComplete.Pr_exists_le _ _).trans ?_
    refine (List.sum_le_length_nsmul _ (1 / 2 ^ 128) fun y hy => ?_).trans (le_of_eq ?_)
    · obtain ⟨i, -, rfl⟩ := List.mem_map.1 hy
      exact hone _ i
    · simp [div_eq_mul_inv]
  refine (Claims.Pr_mono (q := fun ω => (∃ i ∈ List.range (t.m - 13), FlockComplete.coinOf (Claims.toMsg (bytesOf
      (RoundCoins.message (rounds s) ω.2 (1 + 0 * s.schedule.plan.length)))) i = 1) ∨
    ∃ i ∈ List.range (t.m - 13), FlockComplete.coinOf (Claims.toMsg (bytesOf
      (RoundCoins.message (rounds s) ω.2 (1 + 1 * s.schedule.plan.length)))) i = 1) ?_).trans ?_
  · rintro ω ⟨q, hq, i, hi, h⟩
    interval_cases q
    · exact .inl ⟨i, List.mem_range.2 hi, h⟩
    · exact .inr ⟨i, List.mem_range.2 hi, h⟩
  · refine (FlockComplete.Pr_or_le _ _).trans ?_
    have := add_le_add (hrep 0) (hrep 1)
    linarith

end FlockArgument
