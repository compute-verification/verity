import constructions.ForcedReads.Sound
import constructions.ForcedReads.Credit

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

/-! The measured node: E = 6.4 s, P = 26 s, free 2.8%. The period is 25.6 s. With T = 67 ms the model
    gives 2.8% at E = 6.4 s for a lifetime of 6 minutes, where 6.4 s is not the valley: 4.9 s is, at
    2.7%. For 6.4 s to be the valley and 2.8% its value, the node's read time must be about 90 ms and
    its lifetime about 457 s, which is the second fact. The note states neither the lifetime nor the
    node's read time; which of the two it means is not decided here. -/

set_option maxRecDepth 100000 in
theorem measured_at_67 : period 6400 = 25600 ∧ Rounds 1000 28 read 6400 (minutes 6) ∧
    ¬ NoWorse read (minutes 6) 6400 4900 ∧ Rounds 1000 27 read 4900 (minutes 6) ∧
    OnGrid read (minutes 6) 4900 := by unfold OnGrid; decide

set_option maxRecDepth 100000 in
theorem measured_at_90 : Rounds 1000 28 90 6400 457000 ∧ OnGrid 90 457000 6400 := by unfold OnGrid; decide

end Verity.ForcedReads.Numbers

namespace Verity.ForcedReads

/-- The blocks the reads of a run name, in order. -/
def readsOf (S : Scheme) (events : List Event) (σ : Strategy) (ω : Nat → Nat) : Option (List Nat) := do
  let ms ← (transcript S events σ ω).mapM id
  let (v,_) ← view events (ms.map dec) {}
  return v.reads.map (·.index)

-- The honest toy run reads blocks 0, 1, 0. On a chip of one block, as one window, its credit is one load.
#guard readsOf Toy.scheme Toy.events (honestStrategy Toy.scheme Toy.events Toy.plan) Toy.coin = some [0,1,0]
#guard credit 1 [[0,1,0]] = 1

end Verity.ForcedReads
