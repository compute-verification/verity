module

public import Definitions.System.Accounting.Compute.Pouw
public import Proofs.Model.Argument
public import Proofs.Pouw.PerRunStop
import Proofs.Pouw.Prob

/-!
# PoUW enforces work: the proof

`PouwWorkRun` is Pearl-C's own per-run guarantee from the gap property per coin (`PearlCStopEndToEndPerRun`), read
over the run (`Played`): a computation whose declared gates do the prover's cost in work, where that cost is at
least the certificate, is in `WorkAtLeast` at the certificate.
-/

@[expose] public section

namespace Slowdown.SecurityProofs

open Verity ResourceAccounting Slowdown.Security

universe v

theorem PouwWorkRun : Guarantees.PouwWorkRun := by
  intro L E _ α Q R S _ _ _ _ CM hnn prot D g δ hg hG U hU w κ hκ hw t εs hεs _ I F i j verdict q hq h
  refine Verity.SecurityProofs.Played I _ _ _ _ _
    (fun A x => (1 - g) * (1 - εs) * ∑ u ∈ Finset.range U.layout.N, prot.Wref U.layout u ≤
      onlineCostPearlC A U x.1 x.2.1) _ h (fun A hA => ?_)
    fun A x _ hgood M (hM : ⌈onlineCostPearlC A U x.1 x.2.1⌉₊ ≤ _) => (Nat.ceil_mono hgood).trans hM
  exact (Game.prob_flip _ _).trans_le (sound_flip_iff.1 (sound_flip_of_pr
    ((Pouw.pr_mono fun x hx => ⟨hx.1, lt_of_not_ge hx.2⟩).trans
      (ResourceAccounting.SecurityProofs.PearlCStopEndToEndPerRun Q R S CM hnn prot D g δ hg hG U hU w κ hκ hw q hq
        A hA t εs hεs))))

end Slowdown.SecurityProofs
