module

public import Properties.Remote.Policy
public import Proofs.Properties.Spec.Held
public import Proofs.Properties.Spec.Entry
public import Proofs.Properties.Composition
public import Proofs.Properties.Remote

/-!
# The inference-only policy's spec is sound: the proofs

The verifier's walk of the policy's spec accepts only where it read the commitment and the evidence at places 0 and 1
and the policy's answer on them accepts (`walk_accept`), so the policy's check accepts what they decode to
(`Properties.Composition.answer_accepts_iff`) and `PolicyHeld` holds of it (`Properties.Remote.SecurityProofs.policyHeld`).
What the verifier held then is what it holds of the run's log up to its bit but that bit, its times aside
(`Core.Spec.Accepted`), so it has the same messages at those places (`message_held`). That is `holds`, by
`Core.Spec.soundOfAccepted`; the entry's last round holds the spec's check and more (`Core.Spec.alsoAccepted`), on
the statement's outputs, in any list (`entryHoldsOf`) and in remote's (`entryHolds`).
-/

@[expose] public section

namespace Properties.Remote.Policy

open Core Core.Spec Properties.Spec.Loop
open Lean (Json)

/-- **At a round of the prover's message to the verifier, an output of the run itself read it**: the log holds the
round's message, and the walk goes on from it. -/
theorem walk_sent {W : Type} {compute : W → Flock.V ByteArray} {next : Option ByteArray → Order W} {d : Capabilities}
    {id : String} {M : Log} {hh : Held} {place : Nat} {r : Flock.V Unit}
    (h : (Order.round (Protocol.sent compute) next).walk .verifier d id [.prover, .verifier] () M hh none =
      .output [] place r) :
    ∃ e, M.message hh.size = some e ∧ (next (some e.bytes)).walk .verifier d id [.prover, .verifier] ()
      (M.without hh.size) (hh.push (some ⟨e.bytes, e.time⟩)) none = .output [] place r := by
  rw [walk_round] at h
  simp only [Message.holds, Protocol.sent, List.contains_cons, List.contains_nil, Bool.or_false,
    BEq.rfl, Bool.or_true, Bool.not_true, Bool.false_eq_true, ite_false] at h
  split at h
  · rename_i mv hs
    subst h
    cases hmsg : M.message hh.size with
    | none => rcases step_move_none hmsg hs with ⟨_, _, h1⟩ | ⟨_, h1⟩ | ⟨_, h1⟩ | ⟨_, _, h1⟩ <;> cases h1
    | some e => obtain ⟨_, h1⟩ := step_move_some hmsg hs; cases h1
  · rename_i rd L' h' hs
    obtain ⟨e, he, rfl, rfl, rfl⟩ := step_on hs
    exact ⟨e, he, h⟩

/-- A last round's check that accepts read an accepted answer. -/
theorem accepted_ok {a : Answer} {x : Json} (h : Protocol.accepted a x = .ok ()) : a.verdict = .accept := by
  unfold Protocol.accepted at h
  rcases hv : a.verdict with _ | _ | _
  · rfl
  all_goals (rw [hv] at h; cases h)

theorem walk_accept {pp : ByteArray} {x : Json} {held : Log} {d : Capabilities} {place : Nat}
    (h : build spec pp .verifier x () held d = .output [] place (.ok ())) :
    ∃ c e : Entry, held.message 0 = some c ∧ (held.without 0).message 1 = some e ∧ ∃ bs : Array ByteArray,
      ((InferenceOnlyVerifier.Protocol.protocol : BlobProtocol).answer pp c.bytes e.bytes bs).verdict = .accept := by
  simp only [build, spec, Protocol.checked] at h
  obtain ⟨c, hc, h⟩ := walk_sent h
  obtain ⟨e, he, h⟩ := walk_sent h
  simp only [Protocol.ending, ite_true] at h
  obtain ⟨b, -, h⟩ := walk_sent h
  rw [walk_last, lastMove_verifier] at h
  simp only [Array.size_push, List.size_toArray, List.length_nil] at hc he h
  refine ⟨c, e, hc, he, ?_⟩
  split at h
  · cases h
  simp only [Move.output.injEq, true_and] at h
  obtain ⟨-, h⟩ := h
  split at h
  · cases h
  simp only [Option.getD_some] at h
  cases hu : Protocol.unframe b.bytes with
  | error _ => rw [hu] at h; cases h
  | ok bs =>
    rw [hu] at h
    refine ⟨bs, ?_⟩
    exact accepted_ok h

/-- An accepting last move of the policy's spec, on a run's log up to its bit, gives `RunHeld` of the run. -/
theorem runHeld_of_accepted {pp : ByteArray} {x : Json} {log : Log} (hA : Accepted spec pp x (resultOf log).log) :
    RunHeld pp (resultOf log) := by
  obtain ⟨held, d, place, τ, rfl, h⟩ := hA
  obtain ⟨c, e, hc, he, bs, hv⟩ := walk_accept h
  rw [message_without_ne (by decide)] at he
  obtain ⟨c', hc', hcb⟩ := message_held hc
  obtain ⟨e', he', heb⟩ := message_held he
  rw [← hcb, ← heb] at hv
  obtain ⟨p, cc, ee, hp, hcc, hee, pub, prof, hch⟩ :=
    (Properties.Composition.answer_accepts_iff _ _ _ _).mp hv
  exact ⟨c', e', hc', he', p, cc, ee, hp, hcc, hee, Properties.Remote.SecurityProofs.policyHeld hch⟩

theorem holds : Holds := fun pp x =>
  soundOfAccepted spec pp x (RunHeld pp) fun _ => runHeld_of_accepted

/-- **The policy's entry in remote's list**, its spec on the statement the list gives it. -/
abbrev entry : Spec :=
  (Composition.Entry.ofCheck Remote.V1.tied Remote.V1.ties InferenceOnlyVerifier.Protocol.protocol).hosted.spec

/-- **The policy's entry is sound at 0** for `RunHeld` of its run up to its bit, on every device family and for every
fuel. -/
def EntryHolds : Prop :=
  ∀ (pp : ByteArray) (x : Composition.Stated) (device : Party → Nat → Capabilities) (fuel : Nat),
    entry.SoundFor pp x device fuel (fun run => RunHeld pp (resultOf run.log)) 0

/-- An accepting last move of a subprotocol's spec in a list is one of the subprotocol's own spec, on the outputs
the list's statement gives it. -/
theorem entry_accepted (S : Spec) (outputs : Json → S.Statement) (case : S.Params → Held → Flock.V Composition.Case)
    (readers : List Composition.Reader) (pp : S.Params) (x : Composition.Stated) (log : Log)
    (h : Accepted (Composition.entry S outputs case readers) pp x log) : Accepted S pp (outputs x.outputs) log :=
  alsoAccepted (S.on S.id fun x : Composition.Stated => outputs x.outputs) _ pp x log h

/-- **The policy's entry in a list whose subprotocols `same` commit to one record and which `ties` tie is sound at 0**
for `RunHeld` of its run up to its bit, on every device family and for every fuel. -/
theorem entryHoldsOf (same : List String) (ties : List Composition.Tie) :
    ∀ (pp : ByteArray) (x : Composition.Stated) (device : Party → Nat → Capabilities) (fuel : Nat),
      (Composition.Entry.ofCheck same ties InferenceOnlyVerifier.Protocol.protocol).hosted.spec.SoundFor pp x device
        fuel (fun run => RunHeld pp (resultOf run.log)) 0 := fun pp x =>
  soundOfAccepted (Composition.Entry.ofCheck same ties InferenceOnlyVerifier.Protocol.protocol).hosted.spec pp x
    (RunHeld pp) fun _ hA => by
      simp only [Composition.Entry.ofCheck] at hA
      exact runHeld_of_accepted (entry_accepted spec _root_.id _ _ pp x _ hA)

theorem entryHolds : EntryHolds := entryHoldsOf Remote.V1.tied Remote.V1.ties

end Properties.Remote.Policy
