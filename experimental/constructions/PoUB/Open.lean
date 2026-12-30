module

public import constructions.PoUB.Numbers

/-! What is open, as a `Prop`, with the caller that needs it and what is proved toward it. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.PoUB
open Verity Common

/-- The share of a window's closing coins at which the digit sampler can miss w wrong receipts of U,
    as a numerator and a denominator: none when every receipt is opened and one is wrong, else
    each of the s digits lands outside the wrong set (`digits_fair`'s estimate). -/
def missShare (B s U w : Nat) : Nat × Nat :=
  if U ≤ s then (if w = 0 then 1 else 0,1) else (((U - w) * (B / U + 1)) ^ s,B ^ s)

/-- **The pooled count at the digit sampler, to prove.** COUNT over the attester's coins, any ONE prover, the digit sampler:
    the runs accepted while the product of the windows' miss shares is below num/den are at most
    num/den of the runs. The headline charges only the first window with more than a/b wrong; this
    charges every window, as the deployed credit does. Proved in the Mathlib package for any sampler with
    a miss share (`pooled_count`, `PoUB/RefinesPooled.lean`) and for the deployed one (`sampler_misses`);
    open is only that the digit sampler has the share `missShare`. -/
def Pooled : Prop :=
  ∀ (S : Scheme) (D : Params) (σ : Rounds.Execution.Strategy) (Cs : List (List Nat)) (B num den : Nat),
    S.sample = digits B → (∀ c < B ^ D.samples, read S c = c) → Cs.length = 2 * D.windows + 1 →
    (∀ t < D.windows, Cs.getD (2*t+2) [] = List.range (B ^ D.samples)) →
    hits (vectors Cs) (fun v => verdict S D σ (coinsOf v) = some [true] ∧
      ((List.range D.windows).map fun t =>
          (missShare B D.samples (receiptsOf S D σ v t) (wrong S D σ Cs v t)).1).foldl (· * ·) 1 * den <
        num * ((List.range D.windows).map fun t =>
          (missShare B D.samples (receiptsOf S D σ v t) (wrong S D σ Cs v t)).2).foldl (· * ·) 1) * den ≤
      num * (vectors Cs).length

end Constructions.PoUB
