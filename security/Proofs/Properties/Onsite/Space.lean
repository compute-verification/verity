module

public import CoreOnsite
public import Properties.Onsite.Space
public import Proofs.Properties.Spec.Rounds
public import Proofs.Properties.Remote.Policy
public import Proofs.Properties.Pous.Component

/-!
# PoUS's spec is sound: the proofs

PoUS's order is the session id the verifier flips, the attester's coins and its opening, which the verifier is no party
to, the warm-ups and the timed exchanges, which it is no party to either (`lastHeld_exchanges`, by
`Core.Spec.lastHeld_foldr`), the record and its signature, the evidence the prover relays to it and the last round. So a
walk of the verifier's that reaches the last round read the session id at place 0 and the evidence at `recordAt + 2`,
and holds those two there (`lastHeld_space`). The last round's late refusal is before the check (`accepts_of_check`),
and where the check accepts the case it reads off them, `Pous.Component.SecurityProofs.runAccepts` gives `RunHeld` of
what it decodes to (`runHeld_of_accepted`), and that is `holds`, by `Core.Spec.soundOfAccepted`; the entry's last round
holds the spec's check and more (`Properties.Remote.Policy.entry_accepted`), which is `entryHolds`.
-/

@[expose] public section

namespace Properties.Onsite.Space

open Core Core.Spec Properties.Spec.Loop
open Lean (Json)
open PousVerifier

/-- **A fold of exchanges**: the verifier is no party to either round of one, so the fold adds two entries to what it
holds for each exchange and leaves the log as it was. -/
theorem lastHeld_exchanges {d : Capabilities} {id : String} {parties : List Party} {pp : RunSpec.Params} {count : Nat}
    {index : Nat → Held → ByteArray} {next : Order Unit} {M : Log} {h : Held}
    {w : Option Waits} {h' : Held}
    (hl : LastHeld d (RunSpec.exchanges pp count index next) id parties M h w h') :
    ∃ h₀ : Held, h₀.size = h.size + 2 * count ∧ LastHeld d next id parties M h₀ w h' := by
  rw [RunSpec.exchanges] at hl
  obtain ⟨h₀, hs, hl⟩ := lastHeld_foldr (fun i rest => RunSpec.exchange pp (index i) rest) 2
    (fun _ _ _ _ _ _ hl => ⟨_, by simp, lastHeld_skip (lastHeld_skip hl (by rfl)) (by rfl)⟩) next _ M h w h' hl
  exact ⟨h₀, by simpa using hs, hl⟩

/-- **The verifier's walk of PoUS's order that reaches its last round** read the session id at place 0 and the
evidence at `recordAt pp + 2`, holds their bytes there, and the check accepts what it holds. -/
theorem lastHeld_space {P : Protocol} {pp : RunSpec.Params} {x : Json} {d : Capabilities} {id : String}
    {parties : List Party} {M : Log} {h' : Held} (hl : LastHeld d (RunSpec.order P pp x) id parties M #[] none h') :
    ∃ s e : Entry, M.message RunSpec.SESSION_AT = some s ∧
      (M.without RunSpec.SESSION_AT).message (RunSpec.recordAt pp + 2) = some e ∧
      h'.bytes RunSpec.SESSION_AT = s.bytes ∧ h'.bytes (RunSpec.recordAt pp + 2) = e.bytes ∧
      RunSpec.check P pp x h' = .ok () := by
  rw [RunSpec.order, LastHeld, if_pos (by rfl)] at hl
  obtain ⟨-, s, hs, hl⟩ := hl
  have h0 := lastHeld_bytes d _ _ _ _ _ _ _ hl 0 (by simp)
  obtain ⟨h₁, hs₁, hl⟩ := lastHeld_exchanges (lastHeld_skip (lastHeld_skip hl (by rfl)) (by rfl))
  obtain ⟨h₀, hs₀, hl⟩ := lastHeld_exchanges hl
  have hl := lastHeld_skip (lastHeld_skip hl (by rfl)) (by rfl)
  rw [LastHeld, if_pos (by rfl)] at hl
  obtain ⟨-, e, he, hl⟩ := hl
  rw [LastHeld] at hl
  obtain ⟨-, rfl, hc⟩ := hl
  have hsz : ((h₀.push none).push none).size = RunSpec.recordAt pp + 2 := by
    simp only [Array.size_push, hs₀, hs₁, RunSpec.recordAt, RunSpec.exchangeAt, List.size_toArray,
      List.length_nil]
    omega
  refine ⟨s, e, hs, hsz ▸ he, ?_, hsz ▸ bytes_push_size _ _, hc⟩
  rw [show RunSpec.SESSION_AT = 0 from rfl, h0]
  simp [Held.bytes]

/-- **The last round accepts** only where the check accepts: the late refusal (`RunSpec.onTime`) is before it. -/
theorem accepts_of_check {P : Protocol} {pp : RunSpec.Params} {x : Json} {h : Held}
    (hc : RunSpec.check P pp x h = .ok ()) : RunSpec.accepts P pp x h = .ok () := by
  unfold RunSpec.check at hc
  cases ho : RunSpec.onTime (h.bytes (RunSpec.recordAt pp + 2)) with
  | error _ => simp [ho, bind, Except.bind] at hc
  | ok _ => simpa [ho, bind, Except.bind] using hc

/-- An accepting last move of PoUS's spec, on a run's log up to its bit, gives `RunHeld` of the run. -/
theorem runHeld_of_accepted {pp : RunSpec.Params} {x : Json} {log : Log}
    (hA : Accepted spec pp x (resultOf log).log) : RunHeld pp (resultOf log) := by
  obtain ⟨held, d, place, τ, rfl, h⟩ := hA
  obtain ⟨h', hl⟩ := walk_lastHeld d h
  obtain ⟨s, e, hs, he, hb0, hbe, hc⟩ := lastHeld_space hl
  rw [message_without_ne (by simp [RunSpec.recordAt, RunSpec.exchangeAt, RunSpec.SESSION_AT])] at he
  obtain ⟨s', hs', hsb⟩ := message_held hs
  obtain ⟨e', he', heb⟩ := message_held he
  have hc := accepts_of_check hc
  simp only [RunSpec.accepts, RunSpec.case, RunSpec.sessionOf, hb0, hbe] at hc
  cases htp : RunSpec.text (RunProtocol.Params.toJson ⟨pp.point, s.bytes, pp.trusted⟩) with
  | error _ => simp [htp, bind, Except.bind] at hc
  | ok params =>
    cases htc : RunSpec.text pp.setup.toJson with
    | error _ => simp [htp, htc, bind, Except.bind] at hc
    | ok setup =>
      simp only [htp, htc, bind, Except.bind, pure, Except.pure] at hc
      obtain ⟨p, pub, ev, hp, hpub, hev, out, prof, hch⟩ :=
        (Properties.Composition.answer_accepts_iff _ _ _ _).mp (Properties.Remote.Policy.accepted_ok hc)
      obtain ⟨hacc, -, -⟩ := Pous.Component.SecurityProofs.runAccepts p pub ev out prof hch
      exact ⟨s', e', hs', he', params, setup, hsb ▸ htp, htc, p, pub, ev, hp, hpub, heb ▸ hev, hacc⟩

theorem holds : Holds := fun pp x =>
  soundOfAccepted spec pp x (RunHeld pp) fun _ => runHeld_of_accepted

/-- **PoUS's entry in on site's list**, its spec on the statement the list gives it. -/
abbrev entry : Spec := Core.Onsite.space.hosted.spec

/-- **PoUS's entry is sound at 0** for `RunHeld` of its run up to its bit, on every device family and for every
fuel. -/
def EntryHolds : Prop :=
  ∀ (pp : RunSpec.Params) (x : Composition.Stated) (device : Party → Nat → Capabilities) (fuel : Nat),
    entry.SoundFor pp x device fuel (fun run => RunHeld pp (resultOf run.log)) 0

theorem entryHolds : EntryHolds := fun pp x =>
  soundOfAccepted entry pp x (RunHeld pp) fun _ hA => by
    simp only [entry, Core.Onsite.space, Composition.Entry.ofRun] at hA
    exact runHeld_of_accepted (Properties.Remote.Policy.entry_accepted spec _root_.id _ _ pp x _ hA)

end Properties.Onsite.Space
