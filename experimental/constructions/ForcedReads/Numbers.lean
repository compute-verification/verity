import constructions.ForcedReads.Expiry

/-! The parameter point: the cost model of resealing over exact fractions, and its values.

    free = β·T/E + s·min(1, E/(g·L)): the share of memory a cheater keeps free, where E is the time to
    encode all memory, T the time to read it once, L the lifetime of dynamic data, β = 1 the cheater's
    share of integer compute, g = 1/4 the share of compute spent re-keying (so the key expiry period is
    P = E/g = 4E) and s = 1/4 the dynamic share of memory. Times are in milliseconds. The first term is
    a block not held and re-encoded at each read; the second is young data, which is not credited. -/
set_option autoImplicit false
namespace Verity.ForcedReads.Numbers

/-- free = `num / den`, with β = 1 and g = s = 1/4. -/
def num (T E L : Nat) : Nat := T * (4 * L) + E * min L (4 * E)
def den (E L : Nat) : Nat := 4 * L * E

/-- free at E is at most free at E'. -/
def NoWorse (T L E E' : Nat) : Prop := num T E L * den E' L ≤ num T E' L * den E L

/-- free, rounded to the nearest 1/unit, is x/unit. -/
def Rounds (unit x T E L : Nat) : Prop :=
  (2 * x - 1) * den E L ≤ 2 * unit * num T E L ∧ 2 * unit * num T E L < (2 * x + 1) * den E L

instance (T L E E' : Nat) : Decidable (NoWorse T L E E') := by unfold NoWorse; infer_instance
instance (unit x T E L : Nat) : Decidable (Rounds unit x T E L) := by unfold Rounds; infer_instance

/-- The key expiry period. -/
def period (E : Nat) : Nat := 4 * E

/-- Reading 96 GiB at 1.54 TB/s. -/
abbrev read : Nat := 67
abbrev minutes (n : Nat) : Nat := n * 60000

/-- E from 0.1 s to 30 s in steps of 0.1 s. -/
def OnGrid (T L E : Nat) : Prop := ∀ i, i < 300 → NoWorse T L E (100 * (i + 1))

/-! The three valleys: the value, and that no E of the grid does better. -/

set_option maxRecDepth 100000 in
theorem valley_25_minutes : Rounds 1000 13 read 10000 (minutes 25) ∧ period 10000 = 40000 ∧
    OnGrid read (minutes 25) 10000 := by unfold OnGrid; decide

set_option maxRecDepth 100000 in
theorem valley_5_minutes : Rounds 1000 30 read 4500 (minutes 5) ∧ period 4500 = 18000 ∧
    OnGrid read (minutes 5) 4500 := by unfold OnGrid; decide

set_option maxRecDepth 100000 in
/-- The period is 3.2 s, which the note gives as 3 s. -/
theorem valley_10_seconds : Rounds 100 16 read 800 10000 ∧ period 800 = 3200 ∧
    OnGrid read 10000 800 := by unfold OnGrid; decide

/-! The two existing codecs, at 32 s and 121 s an encode, on the 5- and 25-minute lines. -/

theorem codec_32_seconds : Rounds 100 11 read 32000 (minutes 5) ∧ Rounds 1000 23 read 32000 (minutes 25) := by
  decide

theorem codec_121_seconds : Rounds 100 25 read 121000 (minutes 5) ∧ Rounds 1000 81 read 121000 (minutes 25) := by
  decide

/-! The measured node: E = 6.4 s, P = 26 s, free 2.8%, "anything from 3.7 to 11 s within 10% of that".
    The period is 25.6 s. On the node the lifetime is not a constant: it is the period over the young
    share measured at that period, 5.2 minutes at P = 18 s and 7.1 minutes at P = 40 s. Below, the
    lifetime at other periods is the line through those two points, an interpolation of two
    measurements and no measurement: 11·L = 2,406,000 + 228·E milliseconds at P = 4E.

    With it the best E of the grid is 6.0 s, and 6.4 s is within 1% of it; 3.7 s and 11 s are within
    10%. The value at 6.4 s is 2.87%, which rounds to 2.9% where the note has 2.8%. With a constant
    lifetime of 6 minutes the model gives 2.8% at 6.4 s, and its valley is 4.9 s at 2.7%. -/

/-- Eleven times the interpolated lifetime at encode cost E. -/
def lifetime11 (E : Nat) : Nat := 2406000 + 228 * E

/-- free on the measured node = `numM / denM`. -/
def numM (T E : Nat) : Nat := T * (4 * lifetime11 E) + E * min (lifetime11 E) (44 * E)
def denM (E : Nat) : Nat := 4 * lifetime11 E * E

/-- free at E is at most a/b of free at E'. -/
def Within (a b T E E' : Nat) : Prop := numM T E * denM E' * b ≤ numM T E' * denM E * a

instance (a b T E E' : Nat) : Decidable (Within a b T E E') := by unfold Within; infer_instance

set_option maxRecDepth 100000 in
theorem measured_interpolated : period 6400 = 25600 ∧
    (∀ i, i < 300 → Within 1 1 read 6000 (100 * (i + 1))) ∧ Within 101 100 read 6400 6000 ∧
    Within 11 10 read 3700 6000 ∧ Within 11 10 read 11000 6000 ∧
    (2 * 29 - 1) * denM 6400 ≤ 2000 * numM read 6400 ∧ 2000 * numM read 6400 < (2 * 29 + 1) * denM 6400 := by
  decide

set_option maxRecDepth 100000 in
theorem measured_constant_lifetime : Rounds 1000 28 read 6400 (minutes 6) ∧
    ¬ NoWorse read (minutes 6) 6400 4900 ∧ Rounds 1000 27 read 4900 (minutes 6) ∧
    OnGrid read (minutes 6) 4900 := by unfold OnGrid; decide

end Verity.ForcedReads.Numbers

namespace Verity.ForcedReads

/-! The cost model as a bound: what a period of the protocol forces, from Credit and Expiry.

    Quantities, per pass over memory of n blocks: `traffic` blocks loaded from memory, `encodes` blocks
    loaded by encoding, `young` blocks not credited, c the chip's capacity. Times: T a pass, E an encode
    of all memory at full compute, P the key expiry period, L the lifetime of dynamic data.

    Not covered: reads of young blocks, which carry no claim; the honest prover's own overhead, which
    is no security quantity; and the chip's capacity only as the term c below, so the bound degrades
    by c/n. -/
/-- The distinct entries of a sequence. -/
def distinct : List Nat → List Nat
  | [] => []
  | a :: l => if a ∈ distinct l then distinct l else a :: distinct l

theorem mem_distinct {x : Nat} : ∀ {l : List Nat}, x ∈ distinct l ↔ x ∈ l
  | [] => Iff.rfl
  | a :: l => by
    unfold distinct
    split
    · next h => rw [mem_distinct,List.mem_cons]; exact ⟨.inr,fun m => m.elim (fun e => e ▸ mem_distinct.mp h) id⟩
    · rw [List.mem_cons,List.mem_cons,mem_distinct]

theorem nodup_distinct : ∀ l : List Nat, (distinct l).Nodup
  | [] => List.nodup_nil
  | a :: l => by
    unfold distinct
    split
    · exact nodup_distinct l
    · next h => exact List.nodup_cons.mpr ⟨h,nodup_distinct l⟩

theorem length_le_of_subset : ∀ {l L : List Nat}, l.Nodup → (∀ x ∈ l, x ∈ L) → l.length ≤ L.length
  | [], _, _, _ => Nat.zero_le _
  | a :: l, L, nodup, sub => by
    obtain ⟨fresh,nodup⟩ := List.nodup_cons.mp nodup
    have inside : a ∈ L := sub a List.mem_cons_self
    have := length_le_of_subset (L := L.erase a) nodup fun x m =>
      (List.mem_erase_of_ne (fun e : x = a => fresh (by rw [← e]; exact m))).mpr (sub x (List.mem_cons_of_mem a m))
    rw [List.length_erase_of_mem inside] at this
    have := List.length_pos_of_mem inside
    simp only [List.length_cons]; omega

/-- **The first term.** If an encode of one block costs E/n and the cheater has the share β = a/b of
    compute for a pass of time T, the blocks it encodes are at most the share β·T/E of memory. -/
theorem encodes_share (n encodes work E T a b : Nat) (cost : encodes * E ≤ work * n)
    (budget : work * b ≤ a * T) : encodes * E * b ≤ a * T * n := by
  calc encodes * E * b ≤ work * n * b := Nat.mul_le_mul_right b cost
    _ = work * b * n := Nat.mul_right_comm ..
    _ ≤ a * T * n := Nat.mul_le_mul_right n budget

/-- A block whose data was committed at d is credited at t exactly when its data is P old. -/
theorem credited_iff_old {P : Nat} {es : Timed} {j t d : Nat} (at_ : dataTime es j t = some d) :
    Credited P es j t ↔ d + P ≤ t :=
  ⟨fun ⟨d',eq,old⟩ => by rw [at_] at eq; cases eq; exact old,fun old => ⟨d,at_,old⟩⟩

/-- **The second term's y, when every dynamic block lives exactly L.** A modelling assumption: the
    block is rewritten every L ticks, so over a lifetime its data's age takes each value below L once,
    and it is young (not credited, by `credited_iff_old`) at min(L, P) of them: the share min(1, P/L). -/
theorem young_ages (L P : Nat) : (List.range L).countP (· < P) = min L P := by
  induction L with
  | zero => simp
  | succ L ih =>
    rw [List.range_succ,List.countP_append,ih]
    by_cases h : L < P <;> simp [h] <;> omega

/-- **The constraint tying P to E.** R1 has every block's key drawn within the last P, so a window of P
    holds a re-key of each of the n blocks. At the share g = a/b of compute, with a re-key costing an
    encode, E/n, that is possible only if P ≥ E/g. -/
theorem period_at_least (n rekeys work E P a b : Nat) (pos : 0 < n) (all : n ≤ rekeys)
    (cost : rekeys * E ≤ work * n) (budget : work * b ≤ a * P) : E * b ≤ a * P := by
  have : n * E ≤ work * n := Nat.le_trans (Nat.mul_le_mul_right E all) cost
  have : E ≤ work := Nat.le_of_mul_le_mul_left (by rwa [Nat.mul_comm work n] at this) pos
  exact Nat.le_trans (Nat.mul_le_mul_right b this) budget

/-- The block an event draws a key for. -/
def keyOf : Event → Option Nat
  | .write j | .rekey j => some j
  | .read => none

/-- **R1 gives the re-keys.** If the keys expire up to t + P and every block was written by t, the
    writes and re-keys at times in (t, t + P] number at least the blocks: `period_at_least`'s `all`. -/
theorem rekeys_of_keys_expire {es : Timed} {P T t : Nat} (r1 : KeysExpire es P T) (le : t + P ≤ T)
    (written : ∀ j ∈ blocks es, ∃ d, dataTime es j t = some d) :
    (distinct (blocks es)).length ≤
      (es.filterMap fun e => if t < e.1 ∧ e.1 ≤ t + P then keyOf e.2 else none).length := by
  refine length_le_of_subset (nodup_distinct _) fun j m => ?_
  have mem := mem_distinct.mp m
  obtain ⟨d,dj⟩ := written j mem
  obtain ⟨k,e,in_,is,lo,hi⟩ := rekeyed_within r1 le mem dj
  refine List.mem_filterMap.mpr ⟨(k,e),in_,?_⟩
  rcases is with rfl | rfl <;> simp [keyOf,lo,hi]

/-- **An honest prover meets R1 only if P ≥ E/g**: with every block written by t and the keys expiring
    up to t + P, the re-keys of that window cost at least an encode of all memory. -/
theorem keys_expire_needs_period {es : Timed} {P T t : Nat} (r1 : KeysExpire es P T) (le : t + P ≤ T)
    (written : ∀ j ∈ blocks es, ∃ d, dataTime es j t = some d) (work E a b : Nat)
    (pos : 0 < (distinct (blocks es)).length)
    (cost : (es.filterMap fun e => if t < e.1 ∧ e.1 ≤ t + P then keyOf e.2 else none).length * E ≤
      work * (distinct (blocks es)).length) (budget : work * b ≤ a * P) : E * b ≤ a * P :=
  period_at_least _ _ work E P a b pos (rekeys_of_keys_expire r1 le written) cost budget

/-- **The period statement with the permutation idealized and no model of the chip**, in bits. Memory
    of n blocks of K bits, `young` of them not credited. A pass over the m credited blocks answers all
    but e of them; off the share 2^-s of `Ideal.pass_traffic` that is `short`: their bits are below
    the bits the device held, those loaded, those of forward answers and the slack c'·e + s. Then the
    bits not loaded are at most space + forward + young·K + slack, with forward/(n·K) ≤ β·T/E and
    young/n ≤ s·y; `Numbers.valleys` at n·K, `forward` and young·K gives the values. By kind: `short`
    is the idealized permutation with the device of `Traffic`, a hardware hypothesis (it holds `space`
    bits when the pass starts and learns of the memory only by loads and forward calls); `cost` defines
    E, the work of forward calls for all memory; `budget` is the compute share; `dynamic` the
    workload's. A count over executions through `short`. -/
theorem period_ideal (n m young K space loaded forward slack work E T a b sa sb ya yb : Nat)
    (credited : m + young = n) (short : m * K < space + loaded + forward + slack)
    (cost : forward * E ≤ work * (n * K)) (budget : work * b ≤ a * T)
    (dynamic : young * sb * yb ≤ sa * ya * n) :
    n * K < loaded + space + forward + young * K + slack ∧ forward * E * b ≤ a * T * (n * K) ∧
      young * sb * yb ≤ sa * ya * n := by
  subst credited
  exact ⟨by rw [Nat.add_mul]; omega,encodes_share ((m + young) * K) forward work E T a b cost budget,dynamic⟩

namespace Numbers

/-- **The note's formula is the bound's value**: with β = 1, s = 1/4, exact lifetime L (so y is
    min(L, P)/L by `young_ages`) and P = 4E (the least `period_at_least` allows at g = 1/4), the encoded
    and young blocks are at most the share `num / den` of memory. -/
theorem free_bounds (n encodes young T E L : Nat) (first : encodes * E * 1 ≤ 1 * T * n)
    (second : young * 4 * L ≤ 1 * min L (period E) * n) :
    (encodes + young) * den E L ≤ num T E L * n := by
  have a := Nat.mul_le_mul_right (4 * L) first
  have b := Nat.mul_le_mul_right E second
  simp only [Nat.mul_one,Nat.one_mul,period] at a b
  simp only [den,num,Nat.add_mul]
  refine Nat.add_le_add ?_ ?_
  · calc encodes * (4 * L * E) = encodes * E * (4 * L) := by ac_rfl
      _ ≤ T * n * (4 * L) := a
      _ = T * (4 * L) * n := by ac_rfl
  · calc young * (4 * L * E) = young * 4 * L * E := by ac_rfl
      _ ≤ min L (4 * E) * n * E := b
      _ = E * min L (4 * E) * n := by ac_rfl

/-- A share at most num/den, where num/den is below m/k, is below m/k. -/
theorem below {x n num den k m : Nat} (share : x * den ≤ num * n) (lt : k * num < m * den) (pos : 0 < n) :
    x * k < m * n := by
  have h : x * k * den < m * n * den :=
    calc x * k * den = x * den * k := by ac_rfl
      _ ≤ num * n * k := Nat.mul_le_mul_right k share
      _ = k * num * n := by ac_rfl
      _ < m * den * n := Nat.mul_lt_mul_of_pos_right lt pos
      _ = m * n * den := by ac_rfl
  exact Nat.lt_of_mul_lt_mul_right h

/-- **The three valleys as values of the bound**: the encoded and young blocks are under 1.35%, 3.05%
    and 16.5% of memory at the three parameter points. -/
theorem valleys (n encodes young : Nat) (pos : 0 < n) :
    (encodes * 10000 * 1 ≤ 1 * read * n → young * 4 * minutes 25 ≤ 1 * min (minutes 25) (period 10000) * n →
      (encodes + young) * 2000 < 27 * n) ∧
    (encodes * 4500 * 1 ≤ 1 * read * n → young * 4 * minutes 5 ≤ 1 * min (minutes 5) (period 4500) * n →
      (encodes + young) * 2000 < 61 * n) ∧
    (encodes * 800 * 1 ≤ 1 * read * n → young * 4 * 10000 ≤ 1 * min 10000 (period 800) * n →
      (encodes + young) * 200 < 33 * n) :=
  ⟨fun a b => below (free_bounds n encodes young read 10000 (minutes 25) a b) valley_25_minutes.1.2 pos,
   fun a b => below (free_bounds n encodes young read 4500 (minutes 5) a b) valley_5_minutes.1.2 pos,
   fun a b => below (free_bounds n encodes young read 800 10000 a b) valley_10_seconds.1.2 pos⟩

end Numbers

set_option maxRecDepth 100000 in
/-- **D. The 5-minute valley, the bits.** On an execution off that share: with an encode of all
    memory taking 4.5 s and a pass 67 ms (the forward answers' bits b·F are at most the share 67/4500
    of memory's), a re-key period of 18 s and a quarter of memory dynamic with lifetime 5 minutes (the
    young blocks, not credited, at most 1/4 · 18/300 of all), the bits of memory not loaded are at most
    `space` and 3.05% of memory, the slack included: the value of `Numbers.valleys` at this point, as
    the headline gives it. ONE execution; arithmetic. `work` is the compute share β = 1 with the cost
    of forward calls, a hardware hypothesis; `dynamic` is the workload's. No codec with a 4.5 s encode
    exists; `codec_32_seconds_bits` is the same statement for the one that does. -/
theorem valley_bits (m young space loaded forward : Nat) (credited : m + young = 3 * 2^20)
    (forced : m*2^18 - space - forward - (40*m + (22+2^18+1)*767 + 128) ≤ loaded)
    (work : forward * 4500 ≤ 67 * (3 * 2^20 * 2^18)) (dynamic : young * 4 * 300000 ≤ 18000 * (3 * 2^20)) :
    (3 * 2^20 * 2^18 - loaded - space) * 2000 ≤ 61 * (3 * 2^20 * 2^18) := by
  omega

set_option maxRecDepth 100000 in
/-- The existing codec, 32 s an encode, so a re-key period of 128 s: 11% of memory, and `space`. -/
theorem codec_32_seconds_bits (m young space loaded forward : Nat) (credited : m + young = 3 * 2^20)
    (forced : m*2^18 - space - forward - (40*m + (22+2^18+1)*767 + 128) ≤ loaded)
    (work : forward * 32000 ≤ 67 * (3 * 2^20 * 2^18)) (dynamic : young * 4 * 300000 ≤ 128000 * (3 * 2^20)) :
    (3 * 2^20 * 2^18 - loaded - space) * 100 ≤ 11 * (3 * 2^20 * 2^18) := by
  omega

end Verity.ForcedReads
