import Proofs.Constructions.Core
import Proofs.Constructions.Pouw.Extract

/-!
# PoUW, the adapter: the check in Core's period

The only file here that reads Core. Core's compute accounting (`Verity.Compute.accounting`) is not instantiated: nothing
deployed ties the committed ticket words to values the priced machine computed, or bounds the rest of what it computed.
-/

namespace Verity.Constructions.Pouw

open PouwVerifier.PearlPlus _root_.Pouw.PearlPlus _root_.Pouw.PearlPlus.Bridge _root_.Pouw.PearlPlus.Sample
  Properties.Pouw.PearlPlus in
/-- **An accepted run of Core's period holds a PoUW run `check` accepts**, of its report's input and openings: `opened_good` holds.
That the input's coins came after the commitments is not in this statement (`Rounds.pouw` orders them). -/
theorem sound_of_run {Q R Coins : Type} {I : Rounds.Inputs} {X Stated : Type} {p v sender : Rounds.Party}
    {policy : Rounds.Message → Bool} {accounting : List (Rounds.Graph I 1)} {input : I sender X}
    {observe : X → Rounds.Message} {select : Rounds.Message → Option Stated}
    {read : Rounds.Message → Option (Input × (ℕ → ℕ → Except String TileOpening))}
    (run : Core.AcceptedRun I p v policy accounting)
    (mem : Rounds.network sender v input observe select
      (fun _ r => (read r).any fun x => (check x.1 x.2).accept) ∈ accounting) :
    ∃ m i r x pl, run.SentBy sender m i r ∧ read r = some x ∧ plan x.1 = .ok pl ∧
      (x.1.testInstance = false → OneOperand pl.passes → ∀ (H : Q → R) (s : Coins),
        ∀ c ∈ _root_.Pouw.PearlPlus.Sample.cells pl.passes, c.weight.1 ∈ pl.todo →
          tileCells c ≠ 0 →
          GoodCell (fun _ : Coins => runSalt pl.passes) (runRoot pl.passes) H s pl.passes
              (workloadOf pl.passes (· ∈ pl.todo) x.2) (traceOf pl.passes (· ∈ pl.todo) x.2) c ∨
            (∃ o why, x.2 c.i c.weight.1.2 = .ok o ∧
              checkTile c.p (noiseOf c.p c.weight.1.2) c.weight.1.2 o = .overInertBound why) ∨
            SelfBreak pl x.2) := by
  obtain ⟨m, d, _, i, r, x, -, -, hr, hx, ok⟩ := run.report mem
  obtain ⟨pl, hpl, -⟩ := accept_checks _ _ ok
  exact ⟨m, i, r, x, pl, hr, hx, hpl, fun ht hone H s _ hc hdo hw => opened_good H s ok hpl ht hone hc hdo hw⟩

end Verity.Constructions.Pouw
