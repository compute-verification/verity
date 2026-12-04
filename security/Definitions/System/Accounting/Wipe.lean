module

public import Definitions.Model.Amounts
public import Definitions.Model.Argument
public import Definitions.Pous.Guarantees.StreamedWipe

/-!
# The wipe: what a server carries across it (trusted)

The wipe's set is an upper bound: across the cut that opens a window, its server carries at most `s` bits outside
the registered inputs (`CarriedAtMost`), which is the memory slot of `OnsiteNoTraining` at that window.

The wipe's own guarantee (`Pous.Guarantees.StreamedWipe`) is a bound in the wipe game: a prover the challenger
accepts keeps `q` bits of uniform prior content with probability at most the game's bound and the advantage
against the labels' PRF. `WipeCarried` is that guarantee as a narrowing of the run, where the wipe is at the
machines (`WipeAtMachine`): the run against each program is the wipe game against a prover, the challenger accepts
wherever the verifier's verdict does, and a computation that carries more than `s` bits outside the registered
inputs across the cut is one whose prover keeps the prior content. No statement derives that premise from the
actual circuit: the game's prior content is uniform, and the model counts what a server carries by its gates'
widths.
-/

@[expose] public section

namespace Slowdown.Security

open Verity Verity.Game Pous

universe v

variable {L E : Type*} [DecidableEq L] {α : Type} (I : Interaction.{_, v} α (Computation L E)) (F : Frame L)
  (i : Fin F.n) (j : Fin F.cuts.J)

/-- **The wipe is at the machines**, at the cut that opens window `(i, j)`. For every program the run against it
is, at each value `ξ` of everything else the run draws, the wipe game against a prover `W ξ` on the game's coins,
the prior content, the challenges and the labels' key: the challenger accepts wherever the verifier's verdict does,
the prover keeps the prior content wherever the program's circuit carries more than `s` bits outside the
registered inputs across the cut, and the prover's advantage against the labels' PRF is at most `adv`. -/
def WipeAtMachine (verdict : α → Prop) (s : ℕ) {N k b q M Eg κ : ℕ} (prf : Bits κ → Fin N → Bits b)
    (adv : ENNReal) : Prop :=
  ∀ P, ∃ (Ξ : Type) (_ : Fintype Ξ) (_ : Nonempty Ξ) (W : Ξ → StreamedWipe.Prover N k b q M Eg)
      (out : Ξ → (Bits q × (Fin k → Fin N)) × Bits κ → α),
    (∀ Ev, Game.value Ev (I.run P) = avg fun ξ => prCoin fun x => Ev (out ξ x)) ∧
      ∀ ξ, StreamedWipe.prfAdvantage prf (StreamedWipe.wipeDistinguisher (W ξ)) ≤ adv ∧
        ∀ x, (verdict (out ξ x) → StreamedWipe.Accepts (W ξ) x.1.1 (prf x.2) x.1.2) ∧
          (I.circuit P (out ξ x) ∉ CarriedAtMost F i j s → StreamedWipe.Keeps (W ξ) x.1.1 (prf x.2) x.1.2)

/-- **The wipe at window `(i, j)`'s cut**, with the verdict `verdict` and the error `error`: the server carries at
most `s` bits outside the registered inputs across the cut. -/
def wipe (verdict : α → Prop) (s : ℕ) (error : ENNReal) : Narrowing α (Computation L E) :=
  ⟨verdict, fun _ => CarriedAtMost F i j s, error⟩

end Slowdown.Security

namespace Slowdown.Guarantees

open Verity Pous Slowdown.Security

universe v

/-- **The wipe enforces what a server carries across it.** The streamed-label wipe of `N` labels of `b` bits under
`k` challenges, with `M` bits inside the boundary when the fill ends, `Eg` bits of egress and `q` bits of prior
content, where it is at the machines at the cut that opens window `(i, j)` (`WipeAtMachine`): it enforces
`CarriedAtMost` at `s` with error `StreamedWipe.bound` at any `g` and the advantage `adv` against the labels' PRF,
in the run. -/
def WipeCarried : Prop :=
  ∀ {L E : Type*} [DecidableEq L] {α : Type} (I : Interaction.{_, v} α (Computation L E)) (F : Frame L)
    (i : Fin F.n) (j : Fin F.cuts.J) (verdict : α → Prop) (s N k b q M Eg κ g : ℕ)
    (prf : Bits κ → Fin N → Bits b) (adv : ENNReal),
    WipeAtMachine I F i j verdict s (q := q) (M := M) (Eg := Eg) (k := k) prf adv →
    (wipe F i j verdict s (StreamedWipe.bound N k b q M Eg g + adv)).Enforces I

end Slowdown.Guarantees
