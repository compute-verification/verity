import CoreOnsite
import Proofs.Constructions.Core
import Proofs.Constructions.Wipe.Sound

/-!
# The wipe in Core's period

The only file that reads Core. The list runs the wipe as rounds of its own; Core's accounting position reads one report
of one party, so here `read` gives, of that report, everything the verifier holds at the last round.
-/

set_option autoImplicit false

namespace Verity.Constructions.Wipe.Core

open Verity.Constructions.Core

/-- **What onsite's list runs**: its `wiped` entry is the wipe's own rounds, whose last is `verify`, and no tie of the
list names the wipe. -/
theorem listed : _root_.Core.Onsite.wiped = .ofRun _root_.Core.Onsite.tied _root_.Core.Onsite.ties
      MemoryAttester.WipeProtocol.protocol (MemoryAttester.WipeSpec.hosted MemoryAttester.WipeProtocol.protocol) id
      MemoryAttester.WipeSpec.case ∧
    _root_.Core.Composition.readers _root_.Core.Onsite.tied _root_.Core.Onsite.ties
      MemoryAttester.WipeProtocol.protocol = [] :=
  ⟨rfl, by decide +kernel⟩

/-- **An accepted run of Core's period holds messages the wipe's last round accepts** (`Core.AcceptedRun.report`): the
declaration states the auditor's parameters and what the check publishes, and of the report's messages the relation holds,
or a break, on every model of the memory attesters. -/
theorem sound_of_run {I : Rounds.Inputs} {W : Type} {p v attester : Rounds.Party} {policy : Rounds.Message → Bool}
    {accounting : List (Rounds.Graph I 1)} {input : I attester W} {observe : W → Rounds.Message}
    {select : Rounds.Message → Option (MemoryAttester.WipeSpec.Params × Lean.Json)}
    {read : Rounds.Message → Option _root_.Core.Held} (run : AcceptedRun I p v policy accounting)
    (mem : Rounds.network attester v input observe select
      (fun s r => (read r).any fun h => (verify s.1 s.2 h).isOk) ∈ accounting) :
    ∃ m d s i r h, run.Declared m d ∧ select d = some s ∧ run.SentBy attester m i r ∧ read r = some h ∧
      ∀ dev : MemoryAttester.Properties.SignedWipeParty, ∃ w signed, Reads s.1 h w ∧ w.evidence.signed = some signed ∧
        Published s.1 w.evidence s.2 ∧ (Relation dev s.1 w signed ∨ Break dev s.1.trusted signed) := by
  obtain ⟨m, d, s, i, r, h, hd, hs, hr, he, ok⟩ := run.report mem
  refine ⟨m, d, s, i, r, h, hd, hs, hr, he, relation_or_break ?_⟩
  cases hv : verify s.1 s.2 h with
  | ok u => rfl
  | error e => rw [hv] at ok; cases ok

end Verity.Constructions.Wipe.Core
