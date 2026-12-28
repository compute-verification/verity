import constructions.ForcedReads.Numbers

/-! The cost model as a bound: what a period of the protocol forces, from Credit and Expiry.

    Quantities, per pass over memory of n blocks: `traffic` blocks loaded from memory, `encodes` blocks
    loaded by encoding, `young` blocks not credited, c the chip's capacity. Times: T a pass, E an encode
    of all memory at full compute, P the key expiry period, L the lifetime of dynamic data.

    Not covered: reads of young blocks, which carry no claim; the honest prover's own overhead, which
    is no security quantity; and the chip's capacity only as the term c below, so the bound degrades
    by c/n. -/
set_option autoImplicit false
namespace Verity.ForcedReads

/-- **Loads that are not encodes are traffic.** A policy whose loads are `traffic` from memory and
    `encodes` by encoding, with at most `work` spent on encodes of at least w each, moves at least the
    credit less work/w blocks from memory. One execution of a policy. Hypotheses: Credit's model (a
    hardware hypothesis) and `cost`, that a load that is not traffic costs w. With the codec's
    permutation idealized, `cost` for one pass is `Ideal.pass_share` with `Ideal.encodes_cost`: off a
    share 2^-s of the memories, the blocks a pass answers and does not hold each cost an encode's
    forward calls, the pass's calls being shared among its reads. Still assumed in its use here: that
    what the chip and the memory hold when the pass starts is the retained value of that count; that a
    read answers with the encoding (for its digest, `Ideal.hashed` is about one read); that no key
    changes within the pass; and, for a concrete codec, `Region`. -/
theorem traffic_of_credit (c : Nat) (windows : List Steps) (chip : List Nat) (le : chip.length ≤ c)
    (valid : Valid c windows.flatten) (traffic encodes w work : Nat)
    (split : (loaded chip windows.flatten).length = traffic + encodes) (cost : encodes * w ≤ work)
    (pos : 0 < w) : credit c (windows.map (·.map (·.1))) ≤ traffic + work / w := by
  have := credit_le_loads c windows chip le valid
  have := (Nat.le_div_iff_mul_le pos).mpr cost
  omega

/-- **A pass over m credited blocks forces all but c of them onto the chip**: by traffic or by an
    encode. One execution of a policy, in Credit's model. -/
theorem pass (c : Nat) (steps : Steps) (chip : List Nat) (le : chip.length ≤ c) (valid : Valid c steps)
    (once : (steps.map (·.1)).Nodup) (traffic encodes : Nat)
    (split : (loaded chip steps).length = traffic + encodes) : steps.length ≤ traffic + encodes + c := by
  have := credit_le_loads c [steps] chip le (by simpa using valid)
  have all : (steps.map (·.1)).length ≤ (distinct (steps.map (·.1))).length :=
    length_le_of_subset once fun x m => mem_distinct.mpr m
  simp only [credit,List.map_cons,List.map_nil,List.sum_cons,List.sum_nil,List.flatten_cons,
    List.flatten_nil,List.append_nil,List.length_map] at this all
  omega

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

/-- **The period statement.** Memory of n blocks, of which `young` are not credited; a pass reads each
    credited block once on a chip of c. The blocks not forced through memory traffic number at most
    encodes + young + c, where encodes/n ≤ β·T/E and young/n ≤ s·y as hypotheses give them. One
    execution of a policy. By kind: Credit's model is a hardware hypothesis; `cost` is as in
    `traffic_of_credit` (proved a pass at a time with the permutation idealized, a `Prop` still to be
    proved for a concrete codec); `budget` is the cheater's compute share, a
    hardware hypothesis; `dynamic` is the workload's declared dynamic share s = sa/sb and young share
    y = ya/yb of it. -/
theorem period (n c young : Nat) (steps : Steps) (chip : List Nat) (le : chip.length ≤ c)
    (valid : Valid c steps) (once : (steps.map (·.1)).Nodup) (credited : steps.length + young = n)
    (traffic encodes work E T a b sa sb ya yb : Nat) (split : (loaded chip steps).length = traffic + encodes)
    (cost : encodes * E ≤ work * n) (budget : work * b ≤ a * T) (dynamic : young * sb * yb ≤ sa * ya * n) :
    n ≤ traffic + encodes + young + c ∧ encodes * E * b ≤ a * T * n ∧ young * sb * yb ≤ sa * ya * n := by
  have := pass c steps chip le valid once traffic encodes split
  exact ⟨by omega,encodes_share n encodes work E T a b cost budget,dynamic⟩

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
end Verity.ForcedReads
