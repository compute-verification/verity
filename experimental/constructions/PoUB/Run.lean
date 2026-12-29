import constructions.PoUB.Honest

/-! The run of the graph against any prover: its turns one after another, an accepted run's messages,
    and which messages the coins before them fix. ONE execution each, or the executions of one prover
    as the coins vary; no assumption. -/
set_option autoImplicit false
namespace Constructions.PoUB
open Verity Rounds Rounds.Execution Common

/-- The log after the first m messages of a prover's run. -/
def logAt (S : Scheme) (D : Params) (σ : Strategy) (ω : Nat → Nat) (m : Nat) : Log :=
  (moves S "prover" "attester" ((kinds D.windows).take m)).foldl (turn σ "prover" (coins ω) []) []

/-- The messages of a prover's run, before the verdict; none where a party aborted. -/
def transcript (S : Scheme) (D : Params) (σ : Strategy) (ω : Nat → Nat) : List (Option Message) :=
  said (logAt S D σ ω (kinds D.windows).length)

/-- The words of every message of a prover's run, an aborted message's none. -/
def words (S : Scheme) (D : Params) (σ : Strategy) (ω : Nat → Nat) : List (List Nat) :=
  decs (widthAt S) ((transcript S D σ ω).map fun m => m.getD [])

/-- **An accepted run's messages pass the verifier's check.** ONE execution, any prover; no
    assumption. -/
theorem accepted (S : Scheme) (D : Params) (σ : Strategy) (ω : Nat → Nat)
    (ok : verdict S D σ ω = some [true]) :
    (∃ ms, (transcript S D σ ω).mapM id = some ms) ∧ accepts S D (words S D σ ω) = true := by
  obtain ⟨ms,all,pass⟩ := chain_accepted (by decide) _ _ ok
  have all : transcript S D σ ω = ms.map some := by
    unfold transcript logAt; rw [List.take_length]; exact all
  refine ⟨⟨ms,by rw [all]; exact mapM_map_some ms⟩,?_⟩
  have same : (transcript S D σ ω).map (fun m => m.getD []) = ms := by rw [all]; simp [Function.comp_def]
  unfold words
  rw [same]
  exact pass

end Constructions.PoUB
