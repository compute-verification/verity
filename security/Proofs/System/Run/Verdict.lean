module

public import Definitions.System.Run.Verdict
public import Proofs.Model.Argument

/-!
# The verifier's verdict: the proof

The run against a strategy has the value of the strategy's play (`Game.value_against`), and a circuit outside the
sets is a claim that fails (`ClaimsComputed`). At the game with no message and no coin the statement's two premises
hold together (`VerdictEnforces_honest`), and without `ClaimsComputed` its conclusion fails
(`VerdictEnforces_nontrivial`).
-/

@[expose] public section

namespace Verity.SecurityProofs

open scoped ENNReal

theorem VerdictEnforces : Guarantees.VerdictEnforces := by
  intro β A C g S accept holds error δ circuit D hS hC P
  change Game.value _ (g.against P.1) ≤ δ
  rw [Game.value_against]
  refine ((Game.prob_mono (fun o ho => ⟨ho.1, ?_⟩) g P.1).trans (hS P.1)).trans P.2
  by_contra hall
  exact ho.2 fun a ha => hC P.1 o a ha (by_contra fun hn => hall ⟨a, ha, hn⟩)

/-- **`VerdictEnforces`'s honest lemma**: its two premises hold together, at the game with no message and no coin,
one subprotocol whose claim holds, and every circuit in its set. -/
theorem VerdictEnforces_honest :
    (∀ σ : (Game.ret ()).Strategy, Game.prob (fun _ => True ∧ ∃ a ∈ ({()} : Finset Unit), ¬ True) (Game.ret ()) σ ≤
        ∑ _a ∈ ({()} : Finset Unit), (0 : ℝ≥0∞)) ∧
      Guarantees.ClaimsComputed (Game.ret ()) ({()} : Finset Unit) (fun _ _ _ => True) (fun _ _ => ())
        (fun _ _ => Set.univ) := by
  refine ⟨fun σ => ?_, fun _ _ _ _ _ => Set.mem_univ _⟩
  simp [Game.prob]

/-- **`VerdictEnforces`'s nontrivial lemma**: without `ClaimsComputed` its conclusion fails. At the same game the
verifier is sound for its subprotocol's claim, and it does not enforce a set that holds no circuit. -/
theorem VerdictEnforces_nontrivial :
    (∀ σ : (Game.ret ()).Strategy, Game.prob (fun _ => True ∧ ∃ a ∈ ({()} : Finset Unit), ¬ True) (Game.ret ()) σ ≤
        ∑ _a ∈ ({()} : Finset Unit), (0 : ℝ≥0∞)) ∧
      ¬ (Narrowing.ofClaims (fun _ : Unit => True) ({()} : Finset Unit) (fun _ _ => (∅ : Set Unit)) 0).Enforces
        (Interaction.atGame (Game.ret ()) ({()} : Finset Unit) (fun _ _ => 0) 0 (fun _ _ => ())) := by
  refine ⟨fun σ => by simp [Game.prob], fun h => ?_⟩
  have h0 := h ⟨PUnit.unit, by simp⟩
  simp [Sound, Narrowing.ofClaims, Interaction.atGame, Interaction.run, Game.against] at h0

end Verity.SecurityProofs
