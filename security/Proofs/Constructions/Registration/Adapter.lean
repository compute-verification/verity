import Proofs.Constructions.Registration.Sound
import verity.runtime.Runtime

/-!
# The log as a message of Core's run

The only file that mentions Core's rounds. Where the runs of one setup send the whole log in one round, that message
fixes what is registered, and `HeadBinds` is not needed.
-/

set_option autoImplicit false

namespace Verity.Constructions.Registration

open Core.Registration (Log State)

/-- **Core's `RegisteredAtSetup`** for runs whose round `i` carries an accepted log, with that message as setup. -/
theorem registeredAtSetup_of_message {W : Type} {Gate : W → Type} {A : Core.Site.Registration.Auditor}
    {c : Core.Site.Registration.Composite} (read : Rounds.Message → Option Log) (history : W → Rounds.History)
    (i : ℕ) {log : W → Log} {s : W → State} {one : W → Prop}
    (sent : ∀ w, ((history w)[i]?.join).bind read = some (log w)) (ok : ∀ w, accepted A c (log w) = some (s w))
    {ref : ∀ w, Gate w → Option String} {values : ∀ w, Gate w → Option Core.Registration.Theta}
    (reads : ∀ w, one w → Security.Registered (s w).view.value? (ref w) (values w)) :
    Security.RegisteredAtSetup (fun w => (history w)[i]?.join) (fun w => (s w).view.value?) one ref values := by
  refine ⟨fun u v same => ?_, reads⟩
  have logs : log u = log v := Option.some.inj ((sent u).symm.trans ((congrArg (·.bind read) same).trans (sent v)))
  have : s u = s v := Option.some.inj ((ok u).symm.trans (logs ▸ ok v))
  simp only [this]

end Verity.Constructions.Registration
