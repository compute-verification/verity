module

public import Properties.Remote.Sampled
public import Proofs.Properties.Remote.Policy
public import Proofs.Properties.Spec.Held
public import Proofs.Core.CanonicalJson

/-!
# SPOT's run is sound: the proofs

The verifier's walk of SPOT's run accepts only where it read the registration record, the device's answer, the
evidence and the blobs at places 0 to 3, the record gave the device's question (a record that does not parse is
refused before the device is asked), and the last round's check accepts (`walk_accept`): the evidence's coins are the
device's answer, and SPOT's answer on the parameters, the record, the evidence and the blobs accepts (`check_ok`), so
what they decode to is accepted (`Properties.Composition.answer_accepts_iff`) and `StageHeld` holds of the case
(`Properties.Remote.SecurityProofs.stage_held`, which takes `CallerCheckSound`). What the verifier held then is what it
holds of the run's log up to its bit but that bit, its times aside (`Core.Spec.Accepted`), so it has the same messages at
those places (`message_held`). That is `holds`, by `Core.Spec.soundOfAccepted`.
-/

@[expose] public section

namespace Properties.Remote.Sampled

open Core Core.Spec Properties.Spec.Loop VStar.Recursive
open Lean (Json)

/-- The last round's check accepts only where the evidence's coins are the device's answer and SPOT's answer on the
parameters, the record, the evidence and some blobs accepts. -/
theorem check_ok {pp : ByteArray} {x : Json} {held : Held} (h : SampledRun.check pp x held = .ok ()) :
    SampledRun.coinsReason (held.bytes SampledRun.EVIDENCE) (held.bytes SampledRun.COINS_AT) = none ∧
      ∃ bs, (Sampled.protocol.answer pp (held.bytes SampledRun.RECORD) (held.bytes SampledRun.EVIDENCE) bs).verdict =
        .accept := by
  unfold SampledRun.check at h
  cases hc : SampledRun.coinsReason (held.bytes SampledRun.EVIDENCE) (held.bytes SampledRun.COINS_AT) with
  | some why => simp [hc, throw, throwThe, MonadExceptOf.throw, bind, Except.bind] at h
  | none =>
  refine ⟨rfl, ?_⟩
  simp only [hc] at h
  cases hu : Core.Protocol.unframe (held.bytes SampledRun.BLOBS) with
  | error _ => simp [hu, bind, Except.bind] at h
  | ok bs =>
  simp only [hu, bind, Except.bind] at h
  exact ⟨bs, Policy.accepted_ok h⟩

/-- **An accepting walk of SPOT's run read the record, the device's answer and the evidence at their places**, the
evidence's coins are the answer, and SPOT's answer on them and some blobs accepts. -/
theorem walk_accept {pp : ByteArray} {x : Json} {M : Log} {d : Capabilities} {q : Nat}
    (h : build SampledRun.spec pp .verifier x () M d = .output [] q (.ok ())) :
    ∃ r c e : Entry, M.message SampledRun.RECORD = some r ∧ M.message SampledRun.COINS_AT = some c ∧
      M.message SampledRun.EVIDENCE = some e ∧ SampledRun.coinsReason e.bytes c.bytes = none ∧
      ∃ bs, (Sampled.protocol.answer pp r.bytes e.bytes bs).verdict = .accept := by
  simp only [build, SampledRun.spec, SampledRun.order] at h
  obtain ⟨-, r, hr, h⟩ := walk_read h rfl rfl
  simp only [Option.getD_some] at h
  cases ha : SampledRun.asked r.bytes with
  | error why => rw [ha] at h; exact absurd h (last_throw (fun _ => rfl))
  | ok a =>
  rw [ha] at h
  obtain ⟨-, c, hc, h⟩ := walk_read h rfl rfl
  obtain ⟨-, e, he, h⟩ := walk_read h rfl rfl
  obtain ⟨-, b, -, h⟩ := walk_read h rfl rfl
  obtain ⟨-, hchk⟩ := last_ok h
  obtain ⟨hco, bs, hv⟩ := check_ok hchk
  simp only [Array.size_push, List.size_toArray, List.length_nil] at hc he
  simp (disch := decide) only [message_without_ne] at hc he
  refine ⟨r, c, e, hr, hc, he, ?_, bs, ?_⟩
  · simpa [Held.bytes, SampledRun.EVIDENCE, SampledRun.COINS_AT] using hco
  · simpa [Held.bytes, SampledRun.RECORD, SampledRun.EVIDENCE] using hv

/-- SPOT's answer accepts only on parameters that are a text's UTF-8 and decode with the record and the evidence to
a case SPOT's check accepts on the blobs. -/
theorem answer_decoded {pp r e : ByteArray} {bs : Array ByteArray}
    (h : (Sampled.protocol.answer pp r e bs).verdict = .accept) :
    pp = ((String.fromUTF8? pp).getD "").toUTF8 ∧
      Properties.Composition.DecodedAccepted (Sampled.protocol.onBlobs (Blobs.ofArray bs)) pp r e := by
  have hd := (Properties.Composition.answer_accepts_iff _ _ _ _).mp h
  refine ⟨?_, hd⟩
  obtain ⟨p, -, -, hp, -⟩ := hd
  cases hj : canonicalJson pp with
  | error _ => rw [hj] at hp; cases hp
  | ok j =>
  obtain ⟨s, rfl, -, -⟩ := Verity.CanonicalJson.canonicalJson_ok hj
  rw [Verity.CanonicalJson.fromUTF8?_eq_some_iff.2 rfl]
  rfl

/-- An accepting last move of SPOT's run, on a run's log up to its bit, gives `RunHeld` of the run, where the caller's
check finds nothing only where the record keeps the caller's facts. -/
theorem runHeld_of_accepted (hm : CallerCheckSound) {pp : ByteArray} {x : Json} {log : Log}
    (hA : Accepted SampledRun.spec pp x (resultOf log).log) : RunHeld pp (resultOf log) := by
  obtain ⟨held, d, place, τ, rfl, h⟩ := hA
  obtain ⟨r, c, e, hr, hc, he, hco, bs, hv⟩ := walk_accept h
  obtain ⟨r', hr', hrb⟩ := message_held hr
  obtain ⟨c', hc', hcb⟩ := message_held hc
  obtain ⟨e', he', heb⟩ := message_held he
  rw [← hrb, ← heb] at hv
  rw [← heb, ← hcb] at hco
  obtain ⟨hpp, hd⟩ := answer_decoded hv
  rw [hpp] at hd
  exact ⟨r', c', e', hr', hc', he', hco, SecurityProofs.stage_held hm (n := ⟨Sampled.PROTOCOL, _⟩) rfl hd⟩

theorem holds (hm : CallerCheckSound) : Holds := fun pp x =>
  soundOfAccepted SampledRun.spec pp x (RunHeld pp) fun _ => runHeld_of_accepted hm

end Properties.Remote.Sampled
