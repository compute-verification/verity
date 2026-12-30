module

public import constructions.ForcedReads.Expiry

/-! The cost model of resealing, its values at the parameter points, and the point in bits.

    The share of memory a cheater keeps free is T/E + 1/4·min(1, P/L): E the time to encode all memory at full
    compute, T the time to read it once, L the lifetime of dynamic data, a quarter of memory, and P the key
    expiry period, 4E when a quarter of compute re-keys (`keys_expire_needs_period`). The first term is blocks
    not held and encoded again at each read; the second is young data, not credited. Times are in
    milliseconds. Arithmetic. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.ForcedReads

namespace Numbers

/-- The share kept free is `num / den`. -/
def num (T E L : Nat) : Nat := T * (4 * L) + E * min L (4 * E)
def den (E L : Nat) : Nat := 4 * L * E

/-- **The parameter points**, each (L, E, m, k): at lifetime L and encode time E the share kept free is under
    m/k. First the best encode time at 25 minutes, 5 minutes and 10 seconds: under 1.35%, 3.05% and 16.5%.
    Then the existing codecs, 32 s an encode at 5 and 25 minutes (11.5%, 2.35%) and 121 s (25.5%, 8.15%). -/
def best : List (Nat × Nat × Nat × Nat) := [(1500000,10000,27,2000),(300000,4500,61,2000),(10000,800,33,200)]
def existing : List (Nat × Nat × Nat × Nat) :=
  [(300000,32000,23,200),(1500000,32000,47,2000),(300000,121000,51,200),(1500000,121000,163,2000)]

set_option maxRecDepth 100000 in
/-- **The best encode time**, a pass taking 67 ms (96 GiB at 1.54 TB/s): at the three lifetimes no encode time
    from 0.1 s to 30 s, in steps of 0.1 s, keeps less memory free than 10 s, 4.5 s and 0.8 s. -/
theorem best_encode_time : ∀ x ∈ best, ∀ i, i < 300 →
    num 67 x.2.1 x.1 * den (100 * (i + 1)) x.1 ≤ num 67 (100 * (i + 1)) x.1 * den x.2.1 x.1 := by
  unfold best; decide

/-- **The memory kept free at each parameter point.** Of n blocks, `encodes` encoded again in a pass of 67 ms
    at full compute (`first`) and `young` not credited, a quarter of memory being rewritten every L
    (`second`): together under the share m/k of memory. Hypotheses: `first`, the compute, is a hardware bound;
    `second` is the workload's. ONE execution. -/
theorem points_bounds : ∀ x ∈ best ++ existing, ∀ n encodes young : Nat, 0 < n →
    encodes * x.2.1 ≤ 67 * n → young * 4 * x.1 ≤ min x.1 (4 * x.2.1) * n → (encodes + young) * x.2.2.2 < x.2.2.1 * n := by
  intro x mem n encodes young pos first second
  simp only [best,existing,List.cons_append,List.nil_append,List.mem_cons,List.not_mem_nil,or_false] at mem
  rcases mem with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> simp at first second ⊢ <;> omega

end Numbers

set_option maxRecDepth 100000 in
/-- **The parameter point, in bits.** On an execution off the share of `point`: with an encode of all
    memory taking 4.5 s and a pass 67 ms (the forward answers' bits b·F are at most the share 67/4500
    of memory's), a re-key period of 18 s and a quarter of memory dynamic with lifetime 5 minutes (the
    young blocks, not credited, at most 1/4 · 18/300 of all), the bits of memory not loaded are at most
    `space` and 3.05% of memory, the slack included.
    ONE execution; arithmetic. `work` is the compute share β = 1 with the cost of forward calls, a hardware hypothesis; `dynamic` is the workload's. No codec with a 4.5 s encode
    exists; `codec_32_seconds_bits` is the same statement for the one that does. -/
theorem point_bits (m young space loaded forward : Nat) (credited : m + young = 3 * 2^20)
    (forced : m*2^18 - space - forward - (40*(m + 2^19) + 2^18*767 + 170) ≤ loaded)
    (work : forward * 4500 ≤ 67 * (3 * 2^20 * 2^18)) (dynamic : young * 4 * 300000 ≤ 18000 * (3 * 2^20)) :
    (3 * 2^20 * 2^18 - loaded - space) * 2000 ≤ 61 * (3 * 2^20 * 2^18) := by
  omega

set_option maxRecDepth 100000 in
/-- The existing codec, 32 s an encode, so a re-key period of 128 s: 11% of memory, and `space`. -/
theorem codec_32_seconds_bits (m young space loaded forward : Nat) (credited : m + young = 3 * 2^20)
    (forced : m*2^18 - space - forward - (40*(m + 2^19) + 2^18*767 + 170) ≤ loaded)
    (work : forward * 32000 ≤ 67 * (3 * 2^20 * 2^18)) (dynamic : young * 4 * 300000 ≤ 128000 * (3 * 2^20)) :
    (3 * 2^20 * 2^18 - loaded - space) * 100 ≤ 11 * (3 * 2^20 * 2^18) := by
  omega

end Constructions.ForcedReads
