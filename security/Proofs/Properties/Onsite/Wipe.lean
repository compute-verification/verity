module

public import CoreOnsite
public import Properties.Onsite.Wipe
public import Proofs.Properties.Spec.Rounds
public import Proofs.Properties.Remote.Policy
public import Proofs.Properties.Pous.Component

/-!
# The wipe's spec is sound: the proofs

The wipe's order is the session id the verifier flips, the attester's secret, the fill's chunks, the ack and the coins,
which it is no party to (the chunks by `Core.Spec.lastHeld_foldr`), the attester's commitment to its coins, the `k`
reads, which it is no party to (`Core.Spec.lastHeld_foldr`), two more, the evidence the prover relays
to it, the attester's openings and the last round. So a walk of the verifier's that reaches the last round read the
session id at place 0 and the evidence at `recordAt + 2`, and holds those two there (`lastHeld_wipe`); the case the
last round reads depends on those bytes alone (`case_bytes`). The last round's late and coin refusals are before the
check (`accepts_of_check`), and where the check accepts that case, `Pous.Component.SecurityProofs.wipeAccepts` gives
`RunHeld` of what it decodes to (`runHeld_of_accepted`), and that is `holds`, by `Core.Spec.soundOfAccepted`; the
entry's last round holds the spec's check and more (`Properties.Remote.Policy.entry_accepted`), which is `entryHolds`.
-/

@[expose] public section

namespace Properties.Onsite.Wipe

open Core Core.Spec Properties.Spec.Loop
open Lean (Json)
open MemoryAttester

/-- **The case depends only on the bytes at the two places.** -/
theorem case_bytes (pp : WipeSpec.Params) {h h' : Held}
    (h0 : h.bytes WipeSpec.SESSION_AT = h'.bytes WipeSpec.SESSION_AT)
    (he : h.bytes (WipeSpec.recordAt pp + 2) = h'.bytes (WipeSpec.recordAt pp + 2)) :
    WipeSpec.case pp h = WipeSpec.case pp h' := by
  simp only [WipeSpec.case, h0, he]

/-- **The verifier's walk of the wipe's order that reaches its last round** read the session id at place 0 and the
evidence at `recordAt pp + 2`, holds their bytes there, and the check accepts what it holds. -/
theorem lastHeld_wipe {P : Protocol} {pp : WipeSpec.Params} {x : Json} {d : Capabilities} {id : String}
    {parties : List Party} {M : Log} {h' : Held} (hl : LastHeld d (WipeSpec.order P pp x) id parties M #[] none h') :
    ∃ s e : Entry, M.message WipeSpec.SESSION_AT = some s ∧
      (M.without WipeSpec.SESSION_AT).message (WipeSpec.recordAt pp + 2) = some e ∧
      h'.bytes WipeSpec.SESSION_AT = s.bytes ∧ h'.bytes (WipeSpec.recordAt pp + 2) = e.bytes ∧
      WipeSpec.check P pp x h' = .ok () := by
  rw [WipeSpec.order, LastHeld, if_pos (by rfl)] at hl
  obtain ⟨-, s, hs, hl⟩ := hl
  have h0 := lastHeld_bytes d _ _ _ _ _ _ _ hl 0 (by simp)
  have hl := lastHeld_skip hl (by rfl)
  obtain ⟨h₁, hs₁, hl⟩ := lastHeld_foldr (WipeSpec.fillChunk pp) 1
    (fun _ _ _ h _ _ hl => ⟨_, by simp, lastHeld_skip hl (by rfl)⟩) _ _ _ _ _ _ hl
  have hl := lastHeld_skip (lastHeld_skip hl (by rfl)) (by rfl)
  rw [LastHeld, if_pos (by rfl)] at hl
  obtain ⟨-, _, -, hl⟩ := hl
  obtain ⟨h₀, hs₀, hl⟩ := lastHeld_foldr (WipeSpec.read pp) 2
    (fun _ _ _ h _ _ hl => ⟨_, by simp, lastHeld_skip (lastHeld_skip hl (by rfl)) (by rfl)⟩) _ _ _ _ _ _ hl
  have hl := lastHeld_skip (lastHeld_skip hl (by rfl)) (by rfl)
  rw [LastHeld, if_pos (by rfl)] at hl
  obtain ⟨-, e, he, hl⟩ := hl
  have hsz : ((h₀.push none).push none).size = WipeSpec.recordAt pp + 2 := by
    simp [hs₀, hs₁, WipeSpec.recordAt, WipeSpec.readAt, WipeSpec.ackAt, WipeSpec.FILL_AT]
  have hbe := lastHeld_bytes d _ _ _ _ _ _ _ hl (WipeSpec.recordAt pp + 2) (by rw [Array.size_push, hsz]; omega)
  rw [LastHeld, if_pos (by rfl)] at hl
  obtain ⟨-, _, -, hl⟩ := hl
  rw [LastHeld] at hl
  obtain ⟨-, rfl, hc⟩ := hl
  refine ⟨s, e, hs, ?_, ?_, ?_, hc⟩
  · rw [hsz, message_without_ne (by
      simp [hs₁, WipeSpec.recordAt, WipeSpec.readAt, WipeSpec.ackAt, WipeSpec.FILL_AT]; omega)] at he
    exact he
  · rw [show WipeSpec.SESSION_AT = 0 from rfl, h0]
    simp [Held.bytes]
  · rw [hbe, ← hsz]
    exact bytes_push_size _ _

/-- **The last round accepts** only where the check accepts: the late refusal (`WipeSpec.onTime`) and the coins'
(`WipeSpec.coinsOpened`) are before it. -/
theorem accepts_of_check {P : Protocol} {pp : WipeSpec.Params} {x : Json} {h : Held}
    (hc : WipeSpec.check P pp x h = .ok ()) : WipeSpec.accepts P pp x h = .ok () := by
  unfold WipeSpec.check at hc
  cases ho : WipeSpec.onTime (h.bytes (WipeSpec.recordAt pp + 2)) with
  | error _ => simp [ho, bind, Except.bind] at hc
  | ok _ =>
    cases hk : WipeSpec.coinsOpened pp h with
    | error _ => simp [ho, hk, bind, Except.bind] at hc
    | ok _ => simpa [ho, hk, bind, Except.bind] using hc

/-- An accepting last move of the wipe's spec, on a run's log up to its bit, gives `RunHeld` of the run. -/
theorem runHeld_of_accepted {pp : WipeSpec.Params} {x : Json} {log : Log}
    (hA : Accepted spec pp x (resultOf log).log) : RunHeld pp (resultOf log) := by
  obtain ⟨held, d, place, τ, rfl, h⟩ := hA
  obtain ⟨h', hl⟩ := walk_lastHeld d h
  obtain ⟨s, e, hs, he, hb0, hbe, hc⟩ := lastHeld_wipe hl
  rw [message_without_ne (by simp [WipeSpec.recordAt, WipeSpec.readAt, WipeSpec.ackAt, WipeSpec.SESSION_AT])] at he
  obtain ⟨s', hs', hsb⟩ := message_held hs
  obtain ⟨e', he', heb⟩ := message_held he
  have hc := accepts_of_check hc
  simp only [WipeSpec.accepts, WipeSpec.case, hb0, hbe] at hc
  cases htp : WipeSpec.text (WipeProtocol.Params.toJson ⟨pp.server, s.bytes, pp.trusted⟩) with
  | error _ => simp [htp, bind, Except.bind] at hc
  | ok params =>
    cases htc : WipeSpec.text (WipeSpec.commitment pp s.bytes).toJson with
    | error _ => simp [htp, htc, bind, Except.bind] at hc
    | ok committed =>
      simp only [htp, htc, bind, Except.bind, pure, Except.pure] at hc
      obtain ⟨p, c, ev, hp, hcc, hee, pub, prof, hch⟩ :=
        (Properties.Composition.answer_accepts_iff _ _ _ _).mp (Properties.Remote.Policy.accepted_ok hc)
      obtain ⟨hserver, hsession, signed, hsigned, hchecked, -, -⟩ :=
        Pous.Component.SecurityProofs.wipeAccepts p c ev pub prof hch
      exact ⟨s', e', hs', he', params, committed, hsb ▸ htp, hsb ▸ htc, p, c, ev, hp, hcc, heb ▸ hee, hserver,
        hsession, signed, hsigned, hchecked⟩

theorem holds : Holds := fun pp x =>
  soundOfAccepted spec pp x (RunHeld pp) fun _ => runHeld_of_accepted

/-- **The wipe's entry in on site's list**, its spec on the statement the list gives it. -/
abbrev entry : Spec := Core.Onsite.wiped.hosted.spec

/-- **The wipe's entry is sound at 0** for `RunHeld` of its run up to its bit, on every device family and for every
fuel. -/
def EntryHolds : Prop :=
  ∀ (pp : WipeSpec.Params) (x : Composition.Stated) (device : Party → Nat → Capabilities) (fuel : Nat),
    entry.SoundFor pp x device fuel (fun run => RunHeld pp (resultOf run.log)) 0

theorem entryHolds : EntryHolds := fun pp x =>
  soundOfAccepted entry pp x (RunHeld pp) fun _ hA => by
    simp only [entry, Core.Onsite.wiped, Composition.Entry.ofRun] at hA
    exact runHeld_of_accepted (Properties.Remote.Policy.entry_accepted spec _root_.id _ _ pp x _ hA)

end Properties.Onsite.Wipe
