import Proofs.Flock.Argument.Complete.Reply
import Proofs.Flock.Argument.Run.Record
import Proofs.Flock.Claims.Complete.Coins
import Proofs.Flock.Claims.ZK.FramePass

/-!
# The coins the honest prover is refused on

The plain verifier's zerocheck divides by `1 + r` at each outer coin `r` (`bindAndZerocheck`,
`verity/protocols/proof/flock/verifier/Flock/Piop.lean:128`: `g0 := (claim + req * g1) * (1 + req).inv`, `req` an
element of `pinned ++ rOuter`). At `r = 1` the executable's inverse is `0⁻¹ = 0` and the honest round polynomial
fails the final check. `rOuter` is the second squeeze of a repetition, `sampleVec (m - 13)` (`Piop.lean:114`),
after the six elements of `r_skip`: the round at index 1 of the repetition's stream, for `m > 13`.

* `coinRead`: element `i` of a coin message as the honest prover reads it (`answers`, then
  `FlockComplete.coinOf`): bytes `16 i` to `16 i + 15`, two little-endian words.
* `coinRead_ofFn`: that reading is the record's wire's (`recordWire`, which `Record.decode` reads of the record,
  `Run/Record.lean`): the prover and the verifier read one field element off the same 128 bits, and the reading is a
  bijection of a 128-bit block (`element`).
* `repRounds_coin`: the coin the verifier's replay is handed for round `k` of a repetition, element `i`, is
  `coinRead` of the message after that round.
* `outerOne`: an element `i < m - 13` of the coins after round 1 of a repetition reads as one.
* `pr_outerOne_le`: its probability over the live coins is at most `2 (m - 13) / 2^128`.
-/

set_option autoImplicit false

namespace FlockArgument

open Verity Verity.Flock.Argument FlockSoundness.Refine FlockLevel3
open FlockComplete.JsonRT (be8)
open _root_.Flock (F128 u64OfLE)
open Rounds (Message)

local notation "𝔽" => FlockLevel3.GF128

/-- **Element `i` of a coin message as the honest prover reads it**: `FlockComplete.coinOf` of the message's
bytes, zero where the message is absent, not whole bytes, or shorter than `16 i + 16` bytes. -/
def coinRead (msg : Option Message) (i : ℕ) : F128 := FlockComplete.coinOf (Claims.toMsg (bytesOf msg)) i

theorem u64OfLE_past (b : ByteArray) (o : ℕ) (ho : b.size ≤ o) : u64OfLE b o = 0 := by
  rw [FlockSoundness.Discharge.ZkView.u64OfLE_eq]
  have : ∀ k, b.get! (o + k) = 0 := fun k => by
    simp only [ByteArray.get!, ByteArray.size] at ho ⊢
    rw [getElem!_neg _ _ (by omega)]
    rfl
  simp only [this]
  decide

theorem be8_u64OfLE (B : ByteArray) (o : ℕ) :
    be8 (u64OfLE B o) = [B.get! (o + 7), B.get! (o + 6), B.get! (o + 5), B.get! (o + 4), B.get! (o + 3),
      B.get! (o + 2), B.get! (o + 1), B.get! (o + 0)] := by
  have h := fun i hi => Claims.ZKServer.u64OfLE_byte B o i hi
  have h0 : (u64OfLE B o).toUInt8 = B.get! (o + 0) := by simpa using h 0 (by omega)
  unfold be8
  rw [← h 7 (by omega), ← h 6 (by omega), ← h 5 (by omega), ← h 4 (by omega), ← h 3 (by omega), ← h 2 (by omega),
    ← h 1 (by omega), ← h0]
  rfl

/-- Sixteen bytes, reversed, are the big-endian words of the element they read as. -/
theorem reverse_be8 (B : ByteArray) (i : ℕ) (hi : 16 * i + 16 ≤ B.size) :
    (⟨(B.extract (16 * i) (16 * i + 16)).data.reverse⟩ : ByteArray) =
      ⟨(be8 (FlockComplete.coinOf (Claims.toMsg B) i).hi ++ be8 (FlockComplete.coinOf (Claims.toMsg B) i).lo).toArray⟩ := by
  congr 1
  apply Array.toList_inj.1
  have hsz : (B.extract (16 * i) (16 * i + 16)).size = 16 := by simp only [ByteArray.size_extract]; omega
  have hget : ∀ k (hk : k < 16), (B.extract (16 * i) (16 * i + 16)).data.toList[k]'(by
      rw [Array.length_toList, ByteArray.size_data, hsz]; exact hk) =
      B.get! (16 * i + k) := fun k hk => by
    rw [Array.getElem_toList, ← ByteArray.getElem_eq_getElem_data, ByteArray.getElem_extract]
    simp only [ByteArray.get!]
    rw [getElem!_pos B.data (16 * i + k) (by simpa using (by omega : 16 * i + k < B.size))]
    rfl
  show (B.extract (16 * i) (16 * i + 16)).data.reverse.toList = be8 (u64OfLE B (16 * i + 8)) ++ be8 (u64OfLE B (16 * i))
  rw [be8_u64OfLE, be8_u64OfLE, Array.toList_reverse]
  have hlen : (B.extract (16 * i) (16 * i + 16)).data.toList.length = 16 := by
    rw [Array.length_toList, ByteArray.size_data, hsz]
  apply List.ext_getElem (by rw [List.length_reverse, hlen]; rfl)
  intro k h1 h2
  have hk : k < 16 := by simpa using h2
  rw [List.getElem_reverse, hget _ (by rw [hlen]; omega)]
  simp only [hlen]
  interval_cases k <;> rfl

/-- **Sixteen bytes read as two little-endian words are the element the record writes of them.** -/
theorem f128OfBytes_reverse (B : ByteArray) (i : ℕ) (hi : 16 * i + 16 ≤ B.size) :
    f128OfBytes ⟨(B.extract (16 * i) (16 * i + 16)).data.reverse⟩ = FlockComplete.coinOf (Claims.toMsg B) i := by
  rw [reverse_be8 B i hi, f128OfBytes_be8]

/-- **The prover and the verifier read one element off a coin's bits**: `coinRead` of a round's coins is the
record's wire, `recordWire`. -/
theorem coinRead_ofFn (mPts n : ℕ) (c : Fin (128 * n) → Bool) (i : Fin n) :
    GF128.of (coinRead (some (List.ofFn c)) i.val) = (recordWire mPts).coins n c i := by
  have hlen : (List.ofFn c).length % 8 = 0 := by rw [List.length_ofFn]; omega
  obtain ⟨B, hB⟩ : ∃ B, toBytes (List.ofFn c) = some B := by
    unfold toBytes
    simp only [List.size_toArray, hlen, ↓reduceIte]
    exact ⟨_, rfl⟩
  have hsz : B.size = 16 * n := by
    obtain ⟨-, rfl⟩ := toBytes_eq hB
    rw [bytesOfBits_size, List.length_ofFn]
    omega
  have hi : 16 * i.val + 16 ≤ B.size := by have := i.isLt; omega
  have hb : bytesOf (some (List.ofFn c)) = B := by simp [bytesOf, hB]
  rw [wire_coins, coinRead, hb, ← f128OfBytes_reverse B i.val hi, ← elementOf_bits hB hi]
  congr 1
  funext j
  have hj : 128 * i.val + j.val < 128 * n := by have := i.isLt; omega
  simp [List.getD_eq_getElem?_getD, hj]

/-- A coin message past its elements reads as zero. -/
theorem coinRead_past (n : ℕ) (c : Fin (128 * n) → Bool) {i : ℕ} (hi : n ≤ i) : coinRead (some (List.ofFn c)) i = 0 := by
  have hsz : (bytesOf (some (List.ofFn c))).size ≤ 16 * n := by
    unfold bytesOf
    cases hB : toBytes (List.ofFn c) with
    | none => simp [hB]
    | some B =>
      obtain ⟨-, rfl⟩ := toBytes_eq hB
      simp only [Option.bind_some, hB, Option.getD_some, bytesOfBits_size, List.length_ofFn]
      omega
  unfold coinRead FlockComplete.coinOf
  show (⟨u64OfLE (bytesOf _) _, u64OfLE (bytesOf _) _⟩ : F128) = 0
  rw [u64OfLE_past _ _ (by omega), u64OfLE_past _ _ (by omega)]
  rfl

/-- An absent coin message reads as zero. -/
theorem coinRead_none (i : ℕ) : coinRead none i = 0 := by
  unfold coinRead FlockComplete.coinOf
  show (⟨u64OfLE (bytesOf none) _, u64OfLE (bytesOf none) _⟩ : F128) = 0
  rw [u64OfLE_past _ _ (by simp [bytesOf]), u64OfLE_past _ _ (by simp [bytesOf])]
  rfl

/-- **The coin the verifier's replay is handed is the coin the honest prover read.** Round `k` of the repetition
read off the messages from position `p` (`repRounds`, the stream `Flock.verify`'s transcript squeezes) holds, as
its element `i`, `coinRead` of the message after that round. -/
theorem repRounds_coin (dg : ByteArray → ByteArray) (mPts : ℕ) (get : ℕ → Option Message) (L : List ℕ) (p k : ℕ)
    (hk : k < L.length) (c : Fin (128 * L[k]) → Bool) (hc : get (p + 2 * k + 1) = some (List.ofFn c)) (i : ℕ)
    (hi : i < L[k]) :
    ((repRounds dg (recordWire mPts) get L p)[k]'(by rw [repRounds_length]; exact hk)).coins[i]! =
      coinRead (get (p + 2 * k + 1)) i := by
  rw [repRounds_getElem dg (recordWire mPts) get L p k hk, hc, bitsOf_ofFn]
  have := coinRead_ofFn mPts L[k] c ⟨i, hi⟩
  simp only [roundOf]
  rw [getElem!_pos _ i (by simpa using hi), Array.getElem_ofFn]
  exact this.symm

/-! ## The event and its probability -/

/-- **A zerocheck outer coin is one**: some element `i < m - 13` of the coins after round 1 of a repetition (the
verifier's `rOuter`, `Piop.lean:114`; round 0 is `r_skip`) reads as one, where the verifier's `(1 + r)⁻¹`
(`Piop.lean:128`) is `0`. Repetition `r`'s round 1 is the round at index `r |plan| + 1` of `rounds s`, whose coins
are the message at position `6 + 2 (r |plan| + 1)`. -/
def outerOne (s : Setting) (t : _root_.Flock.Stmt) (ω : Live s) : Prop :=
  ∃ p ∈ (List.range 2).flatMap fun r => (List.range (t.m - 13)).map fun i => (r, i),
    coinRead (RoundCoins.message (rounds s) ω.2 (p.1 * s.schedule.plan.length + 1)) p.2 = 1

/-- **The event at the run's messages**: the coins after round `j` are the message Core's provider hands the
verifier at position `6 + 2 j`. -/
theorem outerOne_iff (s : Setting) (t : _root_.Flock.Stmt) (first : Message) (ω : Live s) :
    outerOne s t ω ↔ ∃ r < 2, ∃ i < t.m - 13,
      coinRead (coinAt s first ω (6 + 2 * (r * s.schedule.plan.length + 1))) i = 1 := by
  have hpos : ∀ j, coinAt s first ω (6 + 2 * j) = RoundCoins.message (rounds s) ω.2 j := fun j => by
    simp only [coinAt, show ¬ (6 + 2 * j = 1) by omega, show ¬ (6 + 2 * j = 3) by omega, ↓reduceIte,
      show 6 ≤ 6 + 2 * j ∧ (6 + 2 * j) % 2 = 0 by omega, and_self, show (6 + 2 * j - 6) / 2 = j by omega]
  simp only [outerOne, List.mem_flatMap, List.mem_map, List.mem_range, hpos]
  constructor
  · rintro ⟨_, ⟨r, hr, i, hi, rfl⟩, h⟩
    exact ⟨r, hr, i, hi, h⟩
  · rintro ⟨r, hr, i, hi, h⟩
    exact ⟨(r, i), ⟨r, hr, i, hi, rfl⟩, h⟩

theorem Pr_snd' {α β : Type} [Fintype α] [Fintype β] [Nonempty α] (p : β → Prop) :
    Claims.Pr (fun x : α × β => p x.2) = Claims.Pr p :=
  (FlockComplete.Pr_equiv (Equiv.prodComm α β) (fun x : β × α => p x.1)).trans (Claims.Pr_fst p)

/-- **An element of a round's uniform coins reads as one with probability at most `2^-128`.** -/
theorem pr_coinRead_le (n i : ℕ) :
    Claims.Pr (fun c : Fin (128 * n) → Bool => coinRead (some (List.ofFn c)) i = 1) ≤ 1 / 2 ^ 128 := by
  by_cases hi : i < n
  · let e1 : (Fin n → 𝔽) ≃ 𝔽 × ({i' // i' ≠ (⟨i, hi⟩ : Fin n)} → 𝔽) := Equiv.piSplitAt (⟨i, hi⟩ : Fin n) fun _ => 𝔽
    have : Nonempty 𝔽 := ⟨(0 : F128)⟩
    have hev : ∀ c : Fin (128 * n) → Bool, coinRead (some (List.ofFn c)) i = 1 ↔
        (((recordWire 0).coins n).trans e1 c).1 = GF128.of 1 := fun c => by
      show _ ↔ (recordWire 0).coins n c ⟨i, hi⟩ = GF128.of 1
      rw [← coinRead_ofFn 0 n c ⟨i, hi⟩]
      exact Iff.rfl
    rw [Claims.Pr_congr hev, FlockComplete.Pr_equiv (((recordWire 0).coins n).trans e1) (fun x => x.1 = GF128.of 1),
      Claims.Pr_fst (fun g : 𝔽 => g = GF128.of 1)]
    exact le_of_eq ((FlockComplete.Pr_eq_const (α := 𝔽) (GF128.of 1)).trans (by rw [card_F]; norm_num))
  · refine le_trans (le_of_eq (Claims.Pr_congr (q := fun _ => False) fun c => ?_)) ?_
    · rw [coinRead_past n c (by omega), iff_false]
      decide
    · rw [Claims.Pr_false]; positivity

/-- **An element of the coins after a round reads as one with probability at most `2^-128`**, at any round and
element. -/
theorem pr_message_le (i : ℕ) : ∀ (L : List (Fin 2 × ℕ)) (j : ℕ),
    Claims.Pr (fun ω : RoundCoins L => coinRead (RoundCoins.message L ω j) i = 1) ≤ 1 / 2 ^ 128
  | [], j => by
      refine le_trans (le_of_eq (Claims.Pr_congr (q := fun _ => False) fun ω => ?_)) ?_
      · show coinRead none i = 1 ↔ False
        rw [coinRead_none, iff_false]
        decide
      · rw [Claims.Pr_false]; positivity
  | r :: L, 0 => by
      have : Nonempty (RoundCoins L) := CoinBits.instNonempty _
      exact le_of_eq_of_le
        (Claims.Pr_fst (α := Fin (128 * r.2) → Bool) (β := RoundCoins L) fun c => coinRead (some (List.ofFn c)) i = 1)
        (pr_coinRead_le r.2 i)
  | r :: L, j + 1 => by
      exact le_of_eq_of_le
        (Pr_snd' (α := Fin (128 * r.2) → Bool) (β := RoundCoins L) fun ω => coinRead (RoundCoins.message L ω j) i = 1)
        (pr_message_le i L j)

/-- **The coin bound**: over the uniform live coins, a zerocheck outer coin is one with probability at most
`2 (m - 13) / 2^128`: two repetitions, `m - 13` elements each. -/
theorem pr_outerOne_le (s : Setting) (t : _root_.Flock.Stmt) :
    Claims.Pr (outerOne s t) ≤ 2 * ((t.m - 13 : ℕ) : ℝ) / 2 ^ 128 := by
  have h1 := FlockComplete.Pr_exists_le (fun (p : ℕ × ℕ) (ω : Live s) =>
      coinRead (RoundCoins.message (rounds s) ω.2 (p.1 * s.schedule.plan.length + 1)) p.2 = 1)
    ((List.range 2).flatMap fun r => (List.range (t.m - 13)).map fun i => (r, i))
  refine le_trans h1 (le_trans (List.sum_le_length_nsmul _ (1 / 2 ^ 128) ?_) (le_of_eq ?_))
  · intro y hy
    obtain ⟨p, -, rfl⟩ := List.mem_map.1 hy
    exact le_of_eq_of_le (Pr_snd' (α := Fin (128 * (2 * s.spec.mPts)) → Bool) (β := RoundCoins (rounds s))
      fun ω => coinRead (RoundCoins.message (rounds s) ω (p.1 * s.schedule.plan.length + 1)) p.2 = 1)
      (pr_message_le p.2 (rounds s) _)
  · simp [List.length_flatMap]
    ring

end FlockArgument
