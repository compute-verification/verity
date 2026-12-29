import constructions.ForcedReads.Expiry

/-! The parameter point in bits, at a period of re-keying: E is the time to encode all memory and P = 4E the key
    expiry period, a quarter of integer compute being spent re-keying. Arithmetic, off the share of `point`. -/
set_option autoImplicit false
namespace Constructions.ForcedReads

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
