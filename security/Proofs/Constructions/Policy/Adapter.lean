import Proofs.Constructions.Core
import Proofs.Constructions.Policy.Sound

/-!
# The check inside Core's period

The only file that mentions Core's rounds: what an accepted run of the period holds of the declaration it read, where the
deployed check is its policy.
-/

set_option autoImplicit false

namespace Verity.Constructions.Policy

open Rounds (Party Inputs Message Graph)
open InferenceOnlyVerifier.Protocol (Params Commitment Evidence)

/-- **An accepted run declared a case that satisfies the relation**, on every run, at Core's policy position
(`Core.AcceptedRun.policy`); `read` is the period's own reading of a message as a case. -/
theorem sound_of_run {I : Inputs} {p v : Party} {accounting : List (Graph I 1)}
    {read : Message → Option (Params × Commitment × Evidence)}
    (run : Core.AcceptedRun I p v (fun d => (read d).any fun x => accepts x.1 x.2.1 x.2.2) accounting) :
    ∃ m d q c e, run.Declared m d ∧ read d = some (q, c, e) ∧
      ∀ (l : Limits) (r : RegisteredCircuit), l.FixedIn q → Declares q e r → (∀ g, r.D.w g ≤ l.width) →
        (statement l r).Holds (division l r) :=
  let ⟨m, d, (q, c, e), hd, hr, ok⟩ := run.policy
  ⟨m, d, q, c, e, hd, hr, fun _ _ fixed decl wide => sound ok fixed decl wide⟩

end Verity.Constructions.Policy
