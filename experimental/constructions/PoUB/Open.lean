import constructions.PoUB.Numbers

/-! What is open, as a `Prop`, with the caller that needs it and what is proved toward it. -/
set_option autoImplicit false
namespace Constructions.PoUB
open Verity

/-- The share of a window's closing coins at which the digit sampler can miss w wrong receipts of U,
    as a numerator and a denominator: none when every receipt is opened and one is wrong, else
    each of the s digits lands outside the wrong set (`digits_fair`'s estimate). -/
def missShare (B s U w : Nat) : Nat × Nat :=
  if U ≤ s then (if w = 0 then 1 else 0,1) else (((U - w) * (B / U + 1)) ^ s,B ^ s)

/-- **The pooled count.** COUNT over the attester's coins, for any ONE strategy, under the digit
    sampler: the runs that are accepted while the product over the windows of their miss shares is
    below num/den are at most num/den of the runs.

    The headline charges the whole error to the first window with more than a/b wrong; this charges
    every window, so that many windows each a little wrong are caught too. Its caller is the credit
    the deployed check publishes, which subtracts the pooled bound from the receipts
    (`P2Session.credit`); with six windows of one size it gives 0.4502511% where the headline gives
    2.71%. The proof is the headline's with a product in place of the first bad window: `slice`
    along each closing coin, weighted by the miss shares of the windows before it. The deployed
    package proves it as a probability, with its binding term (`sampling`, `Sample.pooled`,
    `Numbers.pooled_even`). -/
def Pooled : Prop :=
  ∀ (S : Scheme) (D : Session) (σ : Rounds.Execution.Strategy) (Cs : List (List Nat)) (B num den : Nat),
    S.sample = digits B → (∀ c < B ^ D.samples, read S c = c) → Cs.length = 2 * D.windows + 1 →
    (∀ t < D.windows, Cs.getD (2*t+2) [] = List.range (B ^ D.samples)) →
    hits (vectors Cs) (fun v => verdict S D σ (coinsOf v) = some [true] ∧
      ((List.range D.windows).map fun t =>
          (missShare B D.samples (receiptsOf S D σ v t) (wrong S D σ Cs v t)).1).foldl (· * ·) 1 * den <
        num * ((List.range D.windows).map fun t =>
          (missShare B D.samples (receiptsOf S D σ v t) (wrong S D σ Cs v t)).2).foldl (· * ·) 1) * den ≤
      num * (vectors Cs).length

end Constructions.PoUB
