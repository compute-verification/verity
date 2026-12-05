module

public import Definitions.Model.Amounts
public import Definitions.Model.Argument
public import Definitions.Poub.BandwidthAudit

/-!
# PoUB: the bits delivered to a server (trusted)

PoUB's set is a lower bound at a window that is its own: during the window the links deliver to its server at
least `x` bits of the declared circuit's gates (`DeliveredAtLeast`).

PoUB's own guarantee (`ResourceAccounting.Guarantees.Remote.AuditRO`) is a bound in the bandwidth audit's game. A
device of the game, with `S` bits of on-chip state, `c` bits of side sources, `G` regenerations and `q` oracle
queries, is accepted having read fewer than `k b − S − c − G b − λ` bits from device memory with probability at
most `((k − 1)/N)^s + s/2^h + C(q, k)/2^λ`. `PoubDeliveredRun` is that guarantee as a narrowing of the run, where
PoUB is at the machines (`PoubAudited`, PoUB's tie, `Interaction.Plays`): the run against each program is the game
against a device of the game, the game accepts wherever the verifier's verdict does, and during the window the
links deliver to the server at least the device's ingress in bits of the declared circuit's gates. No statement
derives that premise from the actual circuit: the game's store is uniform, the bounds `S`, `c`, `G` and `q` on its
device are the premise's, and the model counts what the links deliver by the gates' widths.
-/

@[expose] public section

namespace Slowdown.Security

open Verity ResourceAccounting

universe v

variable {L E : Type*} [DecidableEq L] {α : Type} (I : Interaction.{_, v} α (Computation L E)) (F : Frame L)
  (i : Fin F.n) (j : Fin F.cuts.J)

/-- **PoUB is at the machines** at window `(i, j)` (PoUB's tie, `Interaction.Plays`). For every program the run
against it is, at each value of the run's other coins, the bandwidth audit's game with a store of `N` blocks of `b`
bits, `h`-bit tags and `s` sampled blocks, against a device of the game with `S` bits of on-chip state, at most `c`
bits of side sources, `G` regenerations and `q` oracle queries: the game accepts wherever the verifier's verdict
does, and during the window the links deliver to the server at least the device's ingress in bits of the declared
circuit's gates. -/
def PoubAudited (N b h S c G q s : ℕ) [Nonempty (BandwidthCoins N b h s)] (verdict : α → Prop) : Prop :=
  I.Plays (.coin (BandwidthCoins N b h s) .ret) (fun (_ : Bandwidth.Device N b h S c G q) _ => PUnit.unit)
    Set.univ (fun A x => Bandwidth.Accepts A x.1 x.2.1 x.2.2)
    (fun A x => DeliveredAtLeast F i j (A.ingress x.1 x.2.1)) verdict

/-- **PoUB at window `(i, j)`**, with the verdict `verdict` and the error `error`: during the window the links
deliver to its server at least `x` bits of the declared circuit's gates. -/
def delivered (verdict : α → Prop) (x : ℕ) (error : ENNReal) : Narrowing α (Computation L E) :=
  ⟨verdict, fun _ => DeliveredAtLeast F i j x, error⟩

end Slowdown.Security

namespace Slowdown.Guarantees

open Verity ResourceAccounting Slowdown.Security
open scoped ENNReal

universe v

/-- **PoUB enforces the bits delivered, over a run.** PoUB's audit with a store of `N` blocks of `b` bits, `h`-bit
tags and `s` sampled blocks, where it is at the machines at window `(i, j)` (`PoubAudited`) against devices of `S`
bits of on-chip state, `c` bits of side sources, `G` regenerations and `q` oracle queries. For any `k` and slack
`λ` it enforces `DeliveredAtLeast` at `k b − S − c − G b − λ` bits with error
`((k − 1)/N)^s + s/2^h + C(q, k)/2^λ`, in the run. -/
def PoubDeliveredRun : Prop :=
  ∀ {L E : Type*} [DecidableEq L] {α : Type} (N b h S c G q s k lam : ℕ) [Nonempty (BandwidthCoins N b h s)]
    (I : Interaction.{_, v} α (Computation L E)) (F : Frame L) (i : Fin F.n) (j : Fin F.cuts.J)
    (verdict : α → Prop),
    PoubAudited I F i j N b h S c G q s verdict →
      (delivered F i j verdict (k * b - S - c - G * b - lam)
        ((((k - 1 : ℕ) : ℝ≥0∞) / N) ^ s + (s : ℝ≥0∞) / 2 ^ h + (q.choose k : ℝ≥0∞) / 2 ^ lam)).Enforces I

end Slowdown.Guarantees
