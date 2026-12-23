import Proofs.Constructions.Core
import Proofs.Constructions.Pous.Ideal
import Proofs.Constructions.Pous.Setup
import Proofs.Constructions.Pous.Verdict
import Proofs.Constructions.Pous.Timed
import Proofs.Constructions.Pous.Signed
import security.Proofs.Accounting.Space

/-!
# PoUS and Core: the gap to `Verity.Storage.fresh`

The only file that reads Core: `fresh`, and each check's adapter to Core's period (`sound_of_run`,
`setup_sound_of_run`, `verdict_sound_of_run`, `timed_sound_of_run`, `signed_sound_of_run`). Core's `Storage.fresh` counts information: over a list of worlds (stores), if a prover's
pre-challenge view `seen` takes at most `N` values (`limit`) and predicts every passing address's word (`sound`), few
(world, address) pairs pass. The deployed guarantee is computational: at a fixed payload and salt the SHA-512 keys
fix one store, so Core's list has one world and its bound is empty; and the deployed prover may compute within the
deadline, so its answer is not a function of its state alone. Two named idealisations close both gaps, and under them
Core's theorem applies to PoUS's store as it stands (`fresh`):

* `IdealKeys`: the worlds are the codes `p2ring` writes for the payload as the primitive (labeling and keys) ranges
  over the whole ring model, in place of `φ = id` and SHA-512 keys;
* `QueryFree`: a passing answer is a function of the prover's `S`-bit state, which depends on the store alone, and the
  address: no query to the primitive and no outside help within the deadline.

`QueryFree` is where P2's content is lost. The deployed bound allows `(16,446, 2^20, 2^64)` multiplication rounds, key
queries and ring operations per answer; read as help, `2^64` answers of 16,448 bits exceed the store, so Core's `limit`
holds only at an `N` that makes its bound empty. P2's hardness is sequential depth, which an information count does
not see. `Rounds.pous` is not related here: the deployed verifier reads the memory challenger's signed record after the
session, and the challenger that runs the rounds is served Python, so there is no Lean function on the runtime's side
to relate yet.
-/

set_option autoImplicit false
set_option exponentiation.threshold 20000

namespace Verity.Constructions.Pous.Core

open _root_.Pous _root_.Pous.EndToEnd

/-- **Core's bound at PoUS's store, under the two idealisations.** Over the ideal family, the (world, address) pairs
that pass number at most `(2^19 − (e+1)) · #worlds + (e+1) · 2^S · (2^19 · 2^16448 + 1)^e`, for every `e`: `limit` holds
at `N = 2^S` because the state has `S` bits, `target` because the world has no second target. -/
theorem fresh {W : Bits sch.n} {worlds : List World} {S : ℕ} {state : World → Bits S}
    {answer : Bits S → Fin (2 ^ 19) → Fin (2 ^ 16448)} {pass : World → Fin (2 ^ 19) → Bool} (e : ℕ)
    (keys : IdealKeys W worlds) (free : QueryFree state answer pass) :
    (worlds.flatMap fun w => (List.finRange (2 ^ 19)).map (Prod.mk w)).countP (fun t => pass t.1 t.2) ≤
      (2 ^ 19 - (e + 1)) * worlds.length + (e + 1) * (2 ^ S * (2 ^ 19 * 2 ^ 16448 + 1) ^ e) :=
  Verity.Storage.fresh worlds keys.1 state answer pass e free
    ⟨(Finset.univ : Finset (Bits S)).toList, by simp, fun _ _ => by simp⟩ (fun _ _ _ _ _ _ => rfl)

/-! ## The check in Core's period -/

open PousVerifier Verity.Constructions.Core

/-- **An accepted run of Core's period holds a session the deployed check accepts** (`Core.AcceptedRun.report`): the
declaration states the auditor's parameters and setup's public outputs, the challenger's report is setup's data and the signed
session, and of those `sound` holds on every memory challenger. The session's own rounds came before the report. -/
theorem sound_of_run {I : Rounds.Inputs} {X : Type} {p v challenger : Rounds.Party} {policy : Rounds.Message → Bool}
    {accounting : List (Rounds.Graph I 1)} {input : I challenger X} {observe : X → Rounds.Message}
    {select : Rounds.Message → Option (RunProtocol.Params × SetupProtocol.Public)}
    {read : Rounds.Message → Option RunProtocol.Evidence} (run : AcceptedRun I p v policy accounting)
    (mem : Rounds.network challenger v input observe select
      (fun s r => (read r).any fun e => accepted (verify s.1 s.2 e)) ∈ accounting) :
    ∃ m d s i r e, run.Declared m d ∧ select d = some s ∧ run.SentBy challenger m i r ∧ read r = some e ∧
      ∀ dev : MemoryAttester.Properties.Challengers,
        Relation s.1.point s.1.trusted.toList e.setup.commitment e.setup.store s.2 e.session s.1.sessionId dev ∨
          Break s.1.point s.1.trusted.toList s.2 e.digests e.session dev e.setup.store := by
  obtain ⟨m, d, s, i, r, e, hd, hs, hr, he, ok⟩ := run.report mem
  obtain ⟨_, _, ok⟩ := accepted_iff.1 ok
  exact ⟨m, d, s, i, r, e, hd, hs, hr, he, relation_or_break ok⟩


open Lean (Json)
open _root_.Pous.Period PousVerifier.Properties MemoryAttester MemoryAttester.Properties

/-- **An accepted run of Core's period holds a setup the setup check accepts**, and of it `SetupRelation`. -/
theorem setup_sound_of_run {I : Rounds.Inputs} {X : Type} {p v sender : Rounds.Party} {policy : Rounds.Message → Bool}
    {accounting : List (Rounds.Graph I 1)} {input : I sender X} {observe : X → Rounds.Message}
    {select : Rounds.Message → Option (P2.Params × SetupProtocol.Commitment)}
    {read : Rounds.Message → Option (Array (Array ByteArray))} (run : AcceptedRun I p v policy accounting)
    (mem : Rounds.network sender v input observe select
      (fun s r => (read r).any fun C => accepted (SetupProtocol.check s.1 s.2 C)) ∈ accounting) :
    ∃ m d s i r C pub, run.Declared m d ∧ select d = some s ∧ run.SentBy sender m i r ∧ read r = some C ∧
      SetupRelation s.1 s.2 C pub := by
  obtain ⟨m, d, s, i, r, C, hd, hs, hr, hC, ok⟩ := run.report mem
  obtain ⟨pub, u, ok⟩ := accepted_iff.1 ok
  exact ⟨m, d, s, i, r, C, pub, hd, hs, hr, hC, setup_sound ok⟩

/-- **An accepted run of Core's period holds a record `judge` accepts**, and of it the verdict's relation on every model
of the challengers. -/
theorem verdict_sound_of_run {I : Rounds.Inputs} {X : Type} {p v sender : Rounds.Party}
    {policy : Rounds.Message → Bool} {accounting : List (Rounds.Graph I 1)} {input : I sender X}
    {observe : X → Rounds.Message} {select : Rounds.Message → Option Unit}
    {read : Rounds.Message → Option Judge.JudgeInputs} (run : AcceptedRun I p v policy accounting)
    (mem : Rounds.network sender v input observe select
      (fun _ m => (read m).any judged) ∈ accounting) :
    ∃ m d s i msg r, run.Declared m d ∧ select d = some s ∧ run.SentBy sender m i msg ∧ read msg = some r ∧
      ∀ dev, ∃ schemes, Judge.schemesOf r.schemes = .ok schemes ∧
        VerdictRelation schemes r.trusted.toList r.expected.find r.signed r.commitment r.openings dev := by
  obtain ⟨m, d, s, i, msg, r, hd, hs, hm, hr, ok⟩ := run.report mem
  exact ⟨m, d, s, i, msg, r, hd, hs, hm, hr, judge_sound ((judged_iff r).1 ok)⟩

/-- **An accepted run of Core's period holds a document the timed audit accepts**, and of it `timed_sound`. -/
theorem timed_sound_of_run {I : Rounds.Inputs} {X : Type} {p v sender : Rounds.Party} {policy : Rounds.Message → Bool}
    {accounting : List (Rounds.Graph I 1)} {input : I sender X} {observe : X → Rounds.Message}
    {select : Rounds.Message → Option (Json × ByteArray)} {read : Rounds.Message → Option Json}
    (run : AcceptedRun I p v policy accounting)
    (mem : Rounds.network sender v input observe select
      (fun s m => (read m).any (timedAccepted s.1 s.2)) ∈ accounting) :
    ∃ md d s i m doc, run.Declared md d ∧ select d = some s ∧ run.SentBy sender md i m ∧ read m = some doc ∧
      ∀ C, TimedAuditAnswers s.1 s.2 doc C ∨ TimedBreak s.1 s.2 C := by
  obtain ⟨md, d, s, i, m, doc, hd, hs, hm, hr, ok⟩ := run.report mem
  exact ⟨md, d, s, i, m, doc, hd, hs, hm, hr, timed_sound ((timedAccepted_iff _ _ _).1 ok)⟩

/-- **An accepted run of Core's period holds a signed run the check accepts**, and of it `SignedRelation` on every model
of the challengers. -/
theorem signed_sound_of_run {I : Rounds.Inputs} {X : Type} {p v sender : Rounds.Party} {policy : Rounds.Message → Bool}
    {accounting : List (Rounds.Graph I 1)} {input : I sender X} {observe : X → Rounds.Message}
    {select : Rounds.Message → Option (RunProtocol.Params × SetupProtocol.Public)}
    {read : Rounds.Message → Option SignedRun.Evidence} (run : AcceptedRun I p v policy accounting)
    (mem : Rounds.network sender v input observe select
      (fun s m => (read m).any fun e => accepted (SignedRun.check SCHEMES s.1 s.2 e)) ∈ accounting) :
    ∃ md d s i m e, run.Declared md d ∧ select d = some s ∧ run.SentBy sender md i m ∧ read m = some e ∧
      ∀ dev, SignedRelation s.1.point s.1.trusted.toList s.2 e s.1.sessionId dev := by
  obtain ⟨md, d, s, i, m, e, hd, hs, hm, he, ok⟩ := run.report mem
  obtain ⟨out, prof, ok⟩ := accepted_iff.1 ok
  refine ⟨md, d, s, i, m, e, hd, hs, hm, he, fun dev => signed_sound ?_ dev⟩
  unfold SignedRun.check at ok
  cases hc : SignedRun.checkAt SCHEMES s.1.point s.1.trusted.toList s.2 e s.1.sessionId with
  | ok u => rfl
  | error r => rw [hc] at ok; cases ok

end Verity.Constructions.Pous.Core
