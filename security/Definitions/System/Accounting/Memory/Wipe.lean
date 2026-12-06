module

public import Definitions.Model.Amounts
public import Definitions.Model.Argument
public import Definitions.Pous.Guarantees.StreamedWipe

/-!
# The wipe: what a server carries across it (trusted)

The wipe's set is an upper bound: across the cut that opens a window, its server carries at most `s` bits outside
the registered inputs (`CarriedAtMost`), which is the bound `onsite`'s fact about sets reads on what the server
carries in at that window.

The wipe's own guarantee (`Pous.Guarantees.StreamedWipe`) is a bound in the wipe game: a prover the challenger
accepts keeps `q` bits of uniform prior content with probability at most the game's bound and the advantage
against the labels' PRF. `WipeCarried` is that guarantee as a layer of the run, where the wipe is at the
machines (`WipeAtMachine`, the wipe's tie, `Interaction.Plays`): the run against each program is the wipe game
against a prover, the challenger accepts wherever the verifier's verdict does, and the program's circuit carries at
most `s` bits outside the registered inputs across the cut wherever the prover does not keep the prior content. No
statement derives that premise from the actual circuit: the game's prior content is uniform, and the model counts
what a server carries by its gates' widths.
-/

@[expose] public section

namespace Verity.Security

open Verity Verity.Game Pous

universe v

variable {L E : Type*} [DecidableEq L] {α : Type} (I : Interaction.{_, v} α (Computation L E)) (F : Frame L)
  (i : Fin F.n) (j : Fin F.cuts.J)

/-- **The wipe is at the machines**, at the cut that opens window `(i, j)` (the wipe's tie, `Interaction.Plays`).
For every program the run against it is, at each value of the run's other coins, the wipe game on its coins (the
prior content, the challenges and the labels' key) against a prover whose advantage against the labels' PRF is at
most `adv`: the challenger accepts wherever the verifier's verdict does, and the program's circuit carries at most
`s` bits outside the registered inputs across the cut wherever the prover does not keep the prior content. -/
def WipeAtMachine (verdict : α → Prop) (s : ℕ) {N k b q M Eg κ : ℕ} [NeZero N] (prf : Bits κ → Fin N → Bits b)
    (adv : ENNReal) : Prop :=
  I.Plays (.coin ((Bits q × (Fin k → Fin N)) × Bits κ) .ret)
    (fun (_ : StreamedWipe.Prover N k b q M Eg) _ => PUnit.unit)
    {W | StreamedWipe.prfAdvantage prf (StreamedWipe.wipeDistinguisher W) ≤ adv}
    (fun W x => StreamedWipe.Accepts W x.1.1 (prf x.2) x.1.2)
    (fun W x => {C | C ∉ CarriedAtMost F i j s → StreamedWipe.Keeps W x.1.1 (prf x.2) x.1.2}) verdict

/-- **The wipe at window `(i, j)`'s cut**, with the verdict `verdict` and the error `error`: the server carries at
most `s` bits outside the registered inputs across the cut. -/
def wipe (verdict : α → Prop) (s : ℕ) (error : ENNReal) : Layer α (Computation L E) :=
  ⟨verdict, fun _ => CarriedAtMost F i j s, error⟩

end Verity.Security

namespace Verity.Guarantees

open Verity Pous Verity.Security

universe v

/-- **The wipe enforces what a server carries across it.** The streamed-label wipe of `N` labels of `b` bits under
`k` challenges, with `M` bits inside the boundary when the fill ends, `Eg` bits of egress and `q` bits of prior
content, where it is at the machines at the cut that opens window `(i, j)` (`WipeAtMachine`): it enforces
`CarriedAtMost` at `s` with error `StreamedWipe.bound` at any `g` and the advantage `adv` against the labels' PRF,
in the run. -/
def WipeCarried : Prop :=
  ∀ {L E : Type*} [DecidableEq L] {α : Type} (I : Interaction.{_, v} α (Computation L E)) (F : Frame L)
    (i : Fin F.n) (j : Fin F.cuts.J) (verdict : α → Prop) (s N k b q M Eg κ g : ℕ) [NeZero N]
    (prf : Bits κ → Fin N → Bits b) (adv : ENNReal),
    WipeAtMachine I F i j verdict s (q := q) (M := M) (Eg := Eg) (k := k) prf adv →
    (wipe F i j verdict s (StreamedWipe.bound N k b q M Eg g + adv)).Enforces I

end Verity.Guarantees
