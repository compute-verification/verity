import Proofs.Constructions.Core
import Proofs.Constructions.Poub.Older

/-!
# PoUB's v0 and Core

Apart from `Adapter.lean`, whose binders a notation among v0's imports makes unreadable.
-/

set_option autoImplicit false

namespace Verity.Constructions.Poub.Core

open Verity.Security Verity.Constructions.Core

/-- **An accepted run of Core's period holds a log v0's check accepts**: its report is a registration and a log, and v0's relation
holds of it. No configuration places it. -/
theorem older_of_run {I : Rounds.Inputs} {D : Type} {p v challenger : Rounds.Party} {policy : Rounds.Message → Bool}
    {accounting : List (Rounds.Graph I 1)} {input : I challenger D} {observe : D → Rounds.Message}
    {select : Rounds.Message → Option _root_.Poub.Protocol.Params}
    {read : Rounds.Message → Option (_root_.Poub.Registration × _root_.Poub.Protocol.Evidence)}
    (run : AcceptedRun I p v policy accounting)
    (mem : Rounds.network challenger v input observe select
      (fun s r => (read r).any fun x => accepted (Older.verify s x.1 x.2)) ∈ accounting) :
    ∃ m d q i r c e, run.Declared m d ∧ select d = some q ∧ run.SentBy challenger m i r ∧ read r = some (c, e) ∧
      ∃ (out : _root_.Poub.Protocol.Public) (S : Older.Session q c e), Older.Relation S out := by
  obtain ⟨m, d, q, i, r, ⟨c, e⟩, hd, hq, hr, he, ok⟩ := run.report mem
  obtain ⟨out, _, ok⟩ := accepted_iff.1 ok
  exact ⟨m, d, q, i, r, c, e, hd, hq, hr, he, out, Older.relation_of_accept ok⟩

end Verity.Constructions.Poub.Core
