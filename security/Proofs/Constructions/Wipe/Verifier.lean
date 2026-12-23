import CoreProtocol.ProtocolSpec
import Proofs.Constructions.Wipe.Codec
import Proofs.Constructions.Wipe.Relation
import Proofs.Properties.Composition
import Proofs.Properties.Pous.WipeSigned

/-!
# The wipe: the real verifier

`verify` is the last round of the wipe's run as onsite's list runs it (`Core.listed`, in `Adapter.lean`): the session is on time, the attester's
coins open, and `verity/wipe/v0`'s check accepts the case and publishes the statement. `verify_iff` characterises its
accept on parsed values, from the bytes.
-/

set_option autoImplicit false

namespace Verity.Constructions.Wipe

open Lean (Json)
open Flock (V)
open MemoryAttester
open Claims.Json (Same)
open FlockComplete.JsonRT (canon_ok_some canon_same)

/-- **The verifier**: the last round's check, on the statement `x` and what the verifier holds. -/
abbrev verify (pp : WipeSpec.Params) (x : Json) (h : Core.Held) : V Unit :=
  WipeSpec.check WipeProtocol.protocol pp x h

/-- The four messages the verifier reads parse to `v`. -/
def Reads (pp : WipeSpec.Params) (h : Core.Held) (v : View) : Prop :=
  v.session = h.bytes WipeSpec.SESSION_AT ∧
    WipeProtocol.decodeEvidence (h.bytes (WipeSpec.recordAt pp + 2)) = .ok v.evidence ∧
    (Core.canonicalJson (h.bytes (WipeSpec.commitAt pp)) >>= CoinCommitment.ofJson) = .ok v.coins ∧
    (Core.canonicalJson (h.bytes (WipeSpec.recordAt pp + 3)) >>= openingsOf) = .ok v.openings

/-- What the check publishes of an accepted wipe: `uncounted` of its parameters, and its profile. -/
def outputs (pp : WipeSpec.Params) (e : WipeProtocol.Evidence) : Json :=
  Json.mkObj [("profile", WipeProtocol.profileJson (pp.wipe, e.egress)),
    ("public", (WipeProtocol.uncounted pp.wipe).toJson)]

/-- The statement is what the check publishes. -/
def Published (pp : WipeSpec.Params) (e : WipeProtocol.Evidence) (x : Json) : Prop :=
  ∃ t, Flock.canon (outputs pp e) = .ok t ∧ Flock.canon x = .ok t

local instance : LawfulBEq ByteArray where
  eq_of_beq h := ByteArray.ext (beq_iff_eq.1 h)
  rfl := FlockComplete.JsonRT.bytes_beq_self _

theorem bind_iff {α β : Type} {a : V α} {f : α → V β} {b : β} : (a >>= f) = .ok b ↔ ∃ x, a = .ok x ∧ f x = .ok b := by
  cases a <;> simp [bind, Except.bind]

theorem seq_iff {a b : V Unit} : (a >>= fun _ => b) = .ok () ↔ a = .ok () ∧ b = .ok () := by
  cases a <;> simp [bind, Except.bind]

theorem accepted_iff {a : Core.Answer} {x : Json} : Core.Protocol.accepted a x = .ok () ↔
    a.verdict = .accept ∧ ∃ t, Flock.canon (Core.Protocol.outputs a) = .ok t ∧ Flock.canon x = .ok t := by
  unfold Core.Protocol.accepted
  cases a.verdict
  case accept =>
    show ((Flock.canon _ >>= fun s => Flock.canon _ >>= fun t => if (s != t) = true then throw _ else pure ()) : V Unit) = _ ↔ _
    simp only [bind_iff, true_and]
    refine exists_congr fun s => and_congr_right fun _ => ⟨fun ⟨t, ht, h⟩ => ?_, fun ht => ⟨s, ht, by simp [pure, Except.pure]⟩⟩
    by_cases e : s = t
    · exact e ▸ ht
    · simp [e, throw, throwThe, MonadExceptOf.throw] at h
  all_goals exact ⟨fun h => (nomatch h), fun h => (nomatch h.1)⟩

/-- An accepted check publishes `uncounted`, whatever count the evidence gives, under any signature schemes. -/
theorem check_out_any {schemes : Schemes} {p : WipeProtocol.Params} {c : StreamedWipe.Commitment} {e : WipeProtocol.Evidence}
    {out : WipeProtocol.Public} {prof : StreamedWipe.Params × Int} (h : WipeProtocol.check schemes p c e = .accept out prof) :
    out = WipeProtocol.uncounted c.params ∧ prof = (c.params, e.egress) := by
  unfold WipeProtocol.check at h
  repeat' split at h
  all_goals first | cases h | skip
  dsimp only at h
  split at h
  · injection h with a b
    exact ⟨a.symm, b.symm⟩
  · cases h

theorem check_out {p : WipeProtocol.Params} {c : StreamedWipe.Commitment} {e : WipeProtocol.Evidence}
    {out : WipeProtocol.Public} {prof : StreamedWipe.Params × Int}
    (h : WipeProtocol.protocol.check p c e = .accept out prof) :
    out = WipeProtocol.uncounted c.params ∧ prof = (c.params, e.egress) :=
  check_out_any (schemes := SCHEMES) h

/-- The check's case of a view: the verifier's own server, session id and keys. -/
abbrev caseParams (pp : WipeSpec.Params) (v : View) : WipeProtocol.Params := ⟨pp.server, v.session, pp.trusted⟩

theorem coins_iff (pp : WipeSpec.Params) (h : Core.Held) : WipeSpec.coinsOpened pp h = .ok () ↔
    ∃ v, Reads pp h v ∧ Opened pp.wipe v ((v.evidence.signed.map (·.batches.size)).getD 0) := by
  have refuse {c : Bool} {a : V Unit} {m : String} : (if c = true then (throw m : V Unit) else a) = .ok () ↔ c = false ∧ a = .ok () := by
    cases c <;> simp [throw, throwThe, MonadExceptOf.throw]
  have accept {c : Bool} {m : String} : (if c = true then (pure () : V Unit) else throw m) = .ok () ↔ c = true := by
    cases c <;> simp [throw, throwThe, MonadExceptOf.throw, pure, Except.pure]
  unfold WipeSpec.coinsOpened Reads Opened
  simp only [bind_iff]
  constructor
  · rintro ⟨jc, hjc, c, hc, jo, hjo, os, ho, e, he, h'⟩
    obtain ⟨hl, h'⟩ := refuse.1 h'
    have all := accept.1 h'
    simp only [Bool.or_eq_false_iff, bne_eq_false_iff_eq] at hl
    obtain ⟨⟨⟨h₁, h₂⟩, h₃⟩, h₄⟩ := hl
    refine ⟨⟨_, e, c, os⟩, ⟨rfl, he, ⟨jc, hjc, hc⟩, jo, hjo, ho⟩, h₁, h₂, h₃, h₄, fun j hj => ?_⟩
    rw [Array.all_eq_true] at all
    have := all j (by simpa using hj)
    simp only [Array.getElem_zipIdx, Bool.and_eq_true, beq_iff_eq, Nat.zero_add] at this
    rw [h₁, h₂, h₃] at this
    exact ⟨this.1, by have t := this.2; rw [this.1] at t; exact t⟩
  · rintro ⟨⟨_, e, c, os⟩, ⟨rfl, he, ⟨jc, hjc, hc⟩, jo, hjo, ho⟩, h₁, h₂, h₃, h₄, h₅⟩
    refine ⟨jc, hjc, c, hc, jo, hjo, os, ho, e, he, refuse.2 ⟨?_, accept.2 ?_⟩⟩
    · simp only [Bool.or_eq_false_iff, bne_eq_false_iff_eq]
      exact ⟨⟨⟨h₁, h₂⟩, h₃⟩, h₄⟩
    · rw [Array.all_eq_true]
      intro j hj
      have := h₅ j (by simpa using hj)
      simp only [Array.getElem_zipIdx, Bool.and_eq_true, beq_iff_eq, Nat.zero_add]
      dsimp only at h₁ h₂ h₃ this ⊢
      rw [h₁, h₂, h₃]
      exact ⟨this.1, by rw [this.1]; exact this.2⟩

theorem answers {P : Core.Protocol} {a b d : ByteArray} {p : P.Params} {c : P.Commitment} {e : P.Evidence} {out : P.Public}
    {prof : P.Profile} (hp : (Core.canonicalJson a >>= P.params) = .ok p) (hc : P.commitment b = .ok c)
    (he : P.evidence d = .ok e) (check : P.check p c e = .accept out prof) : Core.Protocol.outputs (P.answer a b d) =
      Json.mkObj [("profile", P.profileJson prof), ("public", P.publicJson out)] := by
  unfold Core.Protocol.answer
  simp only [hp, hc, he, check]
  rfl

/-- **`verify` accepts exactly** where the four messages parse, the evidence is signed, the attester's coins open, the
deployed check accepts the evidence against the verifier's own wipe and session id, and the statement is what it publishes. -/
theorem verify_iff (pp : WipeSpec.Params) (x : Json) (h : Core.Held) : verify pp x h = .ok () ↔
    ∃ v s, Reads pp h v ∧ v.evidence.signed = some s ∧ Opened pp.wipe v s.batches.size ∧
      WipeProtocol.protocol.check (caseParams pp v) (WipeSpec.commitment pp v.session) v.evidence =
        .accept (WipeProtocol.uncounted pp.wipe) (pp.wipe, v.evidence.egress) ∧
      Published pp v.evidence x ∧ pp.wipe.check = .ok () := by
  obtain ⟨pb, hpb, -, dp⟩ := text_decodes (decodes_params ⟨pp.server, h.bytes WipeSpec.SESSION_AT, pp.trusted⟩)
  obtain ⟨cb, hcb, dc⟩ := commitment_text (WipeSpec.commitment pp (h.bytes WipeSpec.SESSION_AT))
  have case_ : WipeSpec.accepts WipeProtocol.protocol pp x h = Core.Protocol.accepted
      (WipeProtocol.protocol.answer pb cb (h.bytes (WipeSpec.recordAt pp + 2))) x := by
    simp only [WipeSpec.accepts, WipeSpec.case, hpb, hcb, bind, Except.bind, pure, Except.pure]
  show (_ >>= fun _ => _ >>= fun _ => _) = _ ↔ _
  rw [seq_iff, seq_iff, coins_iff, case_, accepted_iff, _root_.Properties.Composition.answer_accepts_iff]
  constructor
  · rintro ⟨-, ⟨v, reads, opened⟩, ⟨p, c, e, hp, hc, he, out, prof, check⟩, published⟩
    have hp' := dp.symm.trans hp
    obtain ⟨hc', valid⟩ := (dc c).1 hc
    have he' := reads.2.1.symm.trans he
    cases hp'; cases he'; subst hc'
    obtain ⟨rfl, rfl⟩ := check_out check
    obtain ⟨s, signed, -⟩ := MemoryAttester.Properties.SecurityProofs.Wipe.accepted_of check
    have check' := check
    rw [← reads.1] at check
    refine ⟨v, s, reads, signed, by simpa [signed] using opened, check, ?_, valid⟩
    rwa [answers dp hc reads.2.1 check'] at published
  · rintro ⟨v, s, reads, signed, opened, check, published, valid⟩
    obtain ⟨s', hs', -, -, -, ended, -⟩ := MemoryAttester.Properties.SecurityProofs.Wipe.accepted_of check
    obtain rfl : s = s' := Option.some.inj (signed.symm.trans hs')
    simp only [caseParams, reads.1] at check
    have dc := (dc _).2 ⟨rfl, valid⟩
    refine ⟨?_, ⟨v, reads, by simpa [signed] using opened⟩, ⟨_, _, _, dp, dc, reads.2.1, _, _, check⟩, ?_⟩
    · unfold WipeSpec.onTime
      simp only [reads.2.1, signed, ended, bind, Except.bind]
      rfl
    · rw [answers dp dc reads.2.1 check]
      exact published

end Verity.Constructions.Wipe
