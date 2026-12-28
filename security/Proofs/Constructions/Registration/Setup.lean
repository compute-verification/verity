import Proofs.Constructions.Registration.Sound
import security.Definitions.Protocols.Registration

/-!
# An accepted log is Core's setup

`Security.RegisteredAtSetup`, Core's premise, holds of any setup that fixes the log (`registeredAtSetup_of`): the log's
head, by `HeadBinds`, or a message that carries the whole log, without it.
-/

set_option autoImplicit false

namespace Verity.Constructions.Registration

open Core.Registration (Log State)

variable {A : Core.Site.Registration.Auditor} {c : Core.Site.Registration.Composite}

section
variable {W : Type} {Gate : W → Type} {log : W → Log} {s : W → State} {one : W → Prop}
  {ref : ∀ w, Gate w → Option String} {values : ∀ w, Gate w → Option Core.Registration.Theta}

/-- Runs whose setup fixes their accepted logs register one state's values. `reads`: each run's registered gates hold their
entries (Policy's `roots` and openings). -/
theorem registeredAtSetup_of {Setup : Type} {setup : W → Setup} (fixes : ∀ u v, setup u = setup v → log u = log v)
    (ok : ∀ w, accepted A c (log w) = some (s w))
    (reads : ∀ w, one w → Security.Registered (s w).view.value? (ref w) (values w)) :
    Security.RegisteredAtSetup setup (fun w => (s w).view.value?) one ref values := by
  refine ⟨fun u v same => ?_, reads⟩
  have : s u = s v := Option.some.inj ((ok u).symm.trans (fixes u v same ▸ ok v))
  simp only [this]

/-- **Core's `RegisteredAtSetup`** for a family of runs, each with an accepted log, where setup is the log's head: the
registered values are fixed by the head, and each run's references read them. It takes `HeadBinds` and that no two of the
runs that share a head have logs that collide: a family of finitely many logs can meet it, all logs at once cannot. -/
theorem registeredAtSetup (binds : HeadBinds) (ok : ∀ w, accepted A c (log w) = some (s w))
    (clean : ∀ u v, (s u).head = (s v).head → ¬ Collides (hashed c (log u)) (hashed c (log v)))
    (reads : ∀ w, one w → Security.Registered (s w).view.value? (ref w) (values w)) :
    Security.RegisteredAtSetup (fun w => (s w).head) (fun w => (s w).view.value?) one ref values :=
  registeredAtSetup_of (fun u v same => (binds _ _ _ _ _ _ _ (ok u) (ok v) same).resolve_right (clean u v same)) ok reads

/-- **Core's `RegisteredAtSetup`** for runs with a message that carries an accepted log, with that message as setup:
`message w` is what the run sent at the place setup reads, absent if it sent nothing, and `read` decodes a log. -/
theorem registeredAtSetup_of_message {M : Type} (read : M → Option Log) (message : W → Option M)
    (sent : ∀ w, (message w).bind read = some (log w)) (ok : ∀ w, accepted A c (log w) = some (s w))
    (reads : ∀ w, one w → Security.Registered (s w).view.value? (ref w) (values w)) :
    Security.RegisteredAtSetup message (fun w => (s w).view.value?) one ref values :=
  registeredAtSetup_of (fun u v same => Option.some.inj ((sent u).symm.trans ((congrArg (·.bind read) same).trans (sent v))))
    ok reads

end

end Verity.Constructions.Registration
