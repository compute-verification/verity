import Proofs.Constructions.Core
import Proofs.Constructions.Registration.Sound
import security.Definitions.Protocols.Registration

/-!
# An accepted log is Core's setup

The only file that mentions Core. `Security.RegisteredAtSetup` holds of any setup that fixes the log (`registeredAtSetup_of`):
the log's head, by `HeadBinds`, or a message that carries the whole log, without it. `sound_of_run` puts the check in Core's
period.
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

/-- **Core's `RegisteredAtSetup`** for runs whose round `i` carries an accepted log, with that message as setup. -/
theorem registeredAtSetup_of_message (read : Rounds.Message → Option Log) (history : W → Rounds.History) (i : ℕ)
    (sent : ∀ w, ((history w)[i]?.join).bind read = some (log w)) (ok : ∀ w, accepted A c (log w) = some (s w))
    (reads : ∀ w, one w → Security.Registered (s w).view.value? (ref w) (values w)) :
    Security.RegisteredAtSetup (fun w => (history w)[i]?.join) (fun w => (s w).view.value?) one ref values :=
  registeredAtSetup_of (fun u v same => Option.some.inj ((sent u).symm.trans ((congrArg (·.bind read) same).trans (sent v))))
    ok reads

end

/-- **An accepted run of Core's period holds a log the deployed check accepts** (`Core.AcceptedRun.report`), under the
auditor's own figures `A`, and the log satisfies the relation. That the log came before the first challenge is the place the
period's graph gives this child, and is not in this statement. -/
theorem sound_of_run {I : Rounds.Inputs} {X Stated : Type} {p v sender : Rounds.Party} {policy : Rounds.Message → Bool}
    {accounting : List (Rounds.Graph I 1)} {input : I sender X} {observe : X → Rounds.Message}
    {select : Rounds.Message → Option Stated} {read : Rounds.Message → Option Log}
    (run : Verity.Constructions.Core.AcceptedRun I p v policy accounting)
    (mem : Rounds.network sender v input observe select
      (fun _ r => (read r).any fun log => (accepted A c log).isSome) ∈ accounting) (compiler : String → Compiler) :
    ∃ m i r log D, run.SentBy sender m i r ∧ read r = some log ∧ Names compiler D log ∧
      Holds D (Properties.Site.auditor A) c (denote compiler log) := by
  obtain ⟨m, _, _, i, r, log, -, -, hr, hl, ok⟩ := run.report mem
  obtain ⟨_, ok⟩ := Option.isSome_iff_exists.1 ok
  obtain ⟨D, names, holds, -⟩ := sound (compiler := compiler) ok
  exact ⟨m, i, r, log, D, hr, hl, names, holds⟩

end Verity.Constructions.Registration
