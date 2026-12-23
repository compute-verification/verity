import Proofs.Constructions.Registration.Sound
import security.Definitions.Protocols.Registration
import verity.runtime.Runtime

/-!
# An accepted log is Core's setup

The only file that mentions Core. `Security.RegisteredAtSetup` holds with the log's head as setup. Where the runs of one setup send the whole log in one round, that message
fixes what is registered, and `HeadBinds` is not needed.
-/

set_option autoImplicit false

namespace Verity.Constructions.Registration

open Core.Registration (Log State)

variable {A : Core.Site.Registration.Auditor} {c : Core.Site.Registration.Composite}

/-- **Core's `RegisteredAtSetup`** for a family of runs, each with an accepted log, where setup is the log's head: the
registered values are fixed by the head, and each run's references read them. It takes `HeadBinds`, that no two of the
runs' logs collide, and that each run's registered gates hold their entries (`reads`: Policy's `roots` and openings). -/
theorem registeredAtSetup (binds : HeadBinds) {W : Type} {Gate : W → Type}
    {log : W → Log} {s : W → State} {one : W → Prop}
    (ok : ∀ w, accepted A c (log w) = some (s w)) (clean : ∀ u v, ¬ Collides c (log u) (log v))
    {ref : ∀ w, Gate w → Option String} {values : ∀ w, Gate w → Option Core.Registration.Theta}
    (reads : ∀ w, one w → Security.Registered (s w).view.value? (ref w) (values w)) :
    Security.RegisteredAtSetup (fun w => (s w).head) (fun w => (s w).view.value?) one ref values := by
  refine ⟨fun u v same => ?_, reads⟩
  have one := (binds _ _ _ _ _ _ _ (ok u) (ok v) same).resolve_right (clean u v)
  have : s u = s v := Option.some.inj ((ok u).symm.trans (one ▸ ok v))
  simp only [this]

/-- **Core's `RegisteredAtSetup`** for runs whose round `i` carries an accepted log, with that message as setup. -/
theorem registeredAtSetup_of_message {W : Type} {Gate : W → Type}
    (read : Rounds.Message → Option Log) (history : W → Rounds.History)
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
