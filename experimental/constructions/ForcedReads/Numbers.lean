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
open Rounds.Execution

/-- The blocks the reads of a run name, in order. -/
def readsOf (S : Scheme) (events : List Event) (σ : Strategy) (ω : Nat → Nat) : Option (List Nat) := do
  let ms ← (transcript S events σ ω).mapM id
  let (v,_) ← view events (decs (widths S.widths events) ms) {}
  return v.reads.map (·.index)

-- The honest toy run reads blocks 0, 1, 0. On a chip of one block, as one window, its credit is one load.
#guard readsOf Toy.scheme Toy.events (honestStrategy Toy.scheme Toy.events Toy.plan) Toy.coin = some [0,1,0]
#guard credit 1 [[0,1,0]] = 1

private theorem count_le_one {α : Type} [DecidableEq α] (f : Nat → α) (h : α) : ∀ (l : List Nat), l.Nodup →
    (∀ a ∈ l, ∀ b ∈ l, f a = f b → a = b) → l.countP (fun s => f s = h) ≤ 1
  | [], _, _ => by simp
  | a :: l, nodup, inj => by
    obtain ⟨fresh,nodup⟩ := List.nodup_cons.mp nodup
    have ih := count_le_one f h l nodup fun x mx y my => inj x (List.mem_cons_of_mem _ mx) y (List.mem_cons_of_mem _ my)
    rw [List.countP_cons]
    by_cases hit : f a = h
    · have none : l.countP (fun s => f s = h) = 0 := by
        rw [List.countP_eq_zero]
        intro b mb eq
        simp only [decide_eq_true_eq] at eq
        exact fresh (inj a List.mem_cons_self b (List.mem_cons_of_mem _ mb) (hit.trans eq.symm) ▸ mb)
      simp [none,hit]
    · simp [hit]; omega

/-- The toy H sends the 251 seeds below p to distinct digests, for every encoding. -/
theorem Toy.hash_spread (E h : Nat) : (List.range Toy.p).countP (fun s => Toy.hash s E = h) ≤ 1 :=
  count_le_one (fun s => Toy.hash s E) h _ List.nodup_range fun a ma b mb eq => by
    have la := List.mem_range.mp ma
    have lb := List.mem_range.mp mb
    unfold Toy.hash at eq
    generalize E * 40503 + 1 = c at eq
    unfold Toy.p at la lb
    omega

/-- `digest_before_seed` for the toy: a digest fixed before the seed passes for at most one of the
    251 seeds. -/
theorem Toy.digest_fixed (r : Read) (B salt h : Nat) :
    (List.range Toy.p).countP (fun s => decide (({r with seed := s, digest := h} : Read).Holds Toy.scheme B salt)) ≤ 1 :=
  Verity.ForcedReads.digest_before_seed Toy.scheme _ 1 Toy.hash_spread r B salt h

end Verity.ForcedReads
