module

public import CoreOnsite
public import Properties.Onsite.Bandwidth
public import Proofs.Properties.Spec.Rounds
public import Proofs.Properties.Remote.Policy
public import Proofs.Properties.Composition

/-!
# PoUB's spec is sound: the proofs

PoUB's order is a fold of rounds, one for each place of its layout (`Poub.P2RunSpec.layout`), and the last round
(`Core.Spec.lastHeld_rounds_from`). The verifier is a party to the round at a place exactly where that place is the
run's id, the evidence or the memory attester's commitment to its coins or openings of them (`verifierAt_iff`), so a
walk of the verifier's that reaches the last round read the log's message at each of its places and holds its bytes
there, and holds no bytes at the others (`lastHeld_bandwidth`). What it holds then has the bytes of what it holds of the
run's log (`heldOf`), so the case it reads is that one (`case_of_bytes`); the last round accepts only where PoUB's
answer on that case accepts and `within` holds of what it publishes (`check_ok`), and the answer's acceptance is the
check's acceptance of what the case decodes to (`Properties.Composition.answer_accepts_iff`): `runHeld_of_accepted`, and
so `holds`, by `Core.Spec.soundOfAccepted`; the entry's last round holds the spec's check and more
(`Properties.Remote.Policy.entry_accepted`), which is `entryHolds`.
-/

@[expose] public section

namespace Properties.Onsite.Bandwidth

open Core Core.Spec Properties.Spec.Loop
open Lean (Json)
open _root_.Poub

/-- A place of the order is the verifier's exactly where the verifier is a party to the round there. -/
theorem verifierAt_iff {pp : P2RunSpec.Params} {k : Nat} {kind : P2RunSpec.Kind}
    (hk : (P2RunSpec.layout pp.auditor)[k]? = some kind) :
    VerifierAt pp k ↔ (P2RunSpec.message pp kind).holds .verifier = true := by
  cases kind <;> simp [VerifierAt, hk, P2RunSpec.message, P2RunSpec.fromAttester, P2RunSpec.ATTESTER, Message.holds,
    Message.random]

theorem verifierAt_lt {pp : P2RunSpec.Params} {k : Nat} (hk : VerifierAt pp k) :
    k < (P2RunSpec.layout pp.auditor).size := by
  by_contra hn
  have hnone : (P2RunSpec.layout pp.auditor)[k]? = none := Array.getElem?_eq_none (by omega)
  simp [VerifierAt, hnone] at hk

theorem heldOf_bytes_of_at {pp : P2RunSpec.Params} {L : Log} {k : Nat} {e : Core.Entry} (hk : VerifierAt pp k)
    (he : L.message k = some e) : (heldOf pp L).bytes k = e.bytes := by
  have hlt := verifierAt_lt hk
  simp [heldOf, Held.bytes, hk, he, hlt]

theorem heldOf_bytes_of_not {pp : P2RunSpec.Params} {L : Log} {k : Nat} (hk : ¬ VerifierAt pp k) :
    (heldOf pp L).bytes k = .empty := by
  simp only [heldOf, Held.bytes, Array.getElem?_map, Array.getElem?_range]
  split <;> simp [hk]

/-- **The verifier's walk of PoUB's order that reaches its last round** read the log's message at each of its places
and holds its bytes there, holds no bytes at the others, and the last round's check accepts what it holds. -/
theorem lastHeld_bandwidth {P : Core.Protocol} {pp : P2RunSpec.Params} {x : Json} {d : Capabilities} {id : String}
    {parties : List Party} {M : Log} {h' : Held} (hl : LastHeld d (P2RunSpec.order P pp x) id parties M #[] none h') :
    (∀ k, VerifierAt pp k → ∃ e, M.message k = some e ∧ h'.bytes k = e.bytes) ∧
      (∀ k, ¬ VerifierAt pp k → h'.bytes k = .empty) ∧ P2RunSpec.check P pp x h' = .ok () := by
  have hfold : P2RunSpec.order P pp x =
      ((P2RunSpec.layout pp.auditor).toList.map (P2RunSpec.message pp)).foldr
        (fun m rest => .round m fun _ => rest) (.last fun view => P2RunSpec.check P pp x view.held) := by
    rw [P2RunSpec.order, ← Array.foldr_toList, List.foldr_map]
  rw [hfold] at hl
  obtain ⟨M', h₀, hs, -, hl, hG⟩ := lastHeld_rounds_from (M₀ := M) _ _ M #[] (fun _ _ => rfl) hl
  rw [LastHeld] at hl
  obtain ⟨-, hh, hc⟩ := hl
  rw [← hh] at hc
  have hsz : h'.size = (P2RunSpec.layout pp.auditor).size := by rw [hh, hs]; simp
  have hat : ∀ k kind, (P2RunSpec.layout pp.auditor)[k]? = some kind →
      ((P2RunSpec.layout pp.auditor).toList.map (P2RunSpec.message pp))[k]? = some (P2RunSpec.message pp kind) :=
    fun k kind hk => by rw [List.getElem?_map, Array.getElem?_toList, hk]; rfl
  refine ⟨fun k hk => ?_, fun k hk => ?_, hc⟩
  · cases hkk : (P2RunSpec.layout pp.auditor)[k]? with
    | none => simp [VerifierAt, hkk] at hk
    | some kind => simpa using (hG k _ (hat k kind hkk)).1 ((verifierAt_iff hkk).mp hk)
  · cases hkk : (P2RunSpec.layout pp.auditor)[k]? with
    | none =>
      have hle : (P2RunSpec.layout pp.auditor).size ≤ k := Array.getElem?_eq_none_iff.mp hkk
      rw [Held.bytes, Array.getElem?_eq_none (by omega)]
      rfl
    | some kind =>
      have hf : (P2RunSpec.message pp kind).holds .verifier = false := by
        simpa using mt (verifierAt_iff hkk).mpr hk
      simpa using (hG k _ (hat k kind hkk)).2 hf

/-- The case the last round reads is a function of the bytes the verifier holds. -/
theorem case_of_bytes {pp : P2RunSpec.Params} {h₁ h₂ : Held} (hb : Held.bytes h₁ = Held.bytes h₂) :
    P2RunSpec.case pp h₁ = P2RunSpec.case pp h₂ := by
  unfold P2RunSpec.case
  rw [hb]

/-- **The last round accepts** only where it reads a case, `P`'s answer on that case accepts, and what the answer
publishes is the statement at a span within the statement's: the coins' refusal (`P2RunSpec.coinsOpened`) is before
it. -/
theorem check_ok {P : Core.Protocol} {pp : P2RunSpec.Params} {x : Json} {held : Held}
    (h : P2RunSpec.check P pp x held = .ok ()) :
    ∃ params registration evidence : ByteArray,
      P2RunSpec.case pp held = .ok (params, registration, evidence) ∧
      (P.answer params registration evidence).verdict = .accept ∧
      P2RunSpec.within (P.answer params registration evidence).protocol
        (Core.Protocol.outputs (P.answer params registration evidence)) x = .ok () := by
  unfold P2RunSpec.check at h
  cases hk : P2RunSpec.coinsOpened pp held with
  | error e => simp [hk, bind, Except.bind] at h
  | ok _ =>
  cases hcase : P2RunSpec.case pp held with
  | error e => simp [hk, hcase, bind, Except.bind] at h
  | ok t =>
    obtain ⟨params, registration, evidence⟩ := t
    simp only [hk, hcase, bind, Except.bind] at h
    refine ⟨params, registration, evidence, rfl, ?_⟩
    cases hv : (P.answer params registration evidence).verdict with
    | accept => exact ⟨rfl, by rw [hv] at h; exact h⟩
    | reject => rw [hv] at h; cases h
    | undecided => rw [hv] at h; cases h

/-- An accepting last move of PoUB's spec, on a run's log up to its bit, gives `RunHeld` of the run. -/
theorem runHeld_of_accepted {pp : P2RunSpec.Params} {x : Json} {log : Log}
    (hA : Accepted spec pp x (resultOf log).log) : RunHeld pp x (resultOf log) := by
  obtain ⟨held, d, place, τ, rfl, h⟩ := hA
  obtain ⟨h', hl⟩ := walk_lastHeld d h
  obtain ⟨hv, hn, hc⟩ := lastHeld_bandwidth hl
  have hm : ∀ k, VerifierAt pp k →
      ∃ c, ((resultOf log).log.of .verifier).message k = some c ∧ h'.bytes k = c.bytes := fun k hk => by
    obtain ⟨e, he, hb⟩ := hv k hk
    obtain ⟨c, hc, hcb⟩ := message_held he
    exact ⟨c, hc, hb.trans hcb.symm⟩
  have hb : Held.bytes h' = Held.bytes (heldOf pp ((resultOf log).log.of .verifier)) := funext fun k => by
    by_cases hk : VerifierAt pp k
    · obtain ⟨c, hc, hb⟩ := hm k hk
      rw [hb, heldOf_bytes_of_at hk hc]
    · rw [hn k hk, heldOf_bytes_of_not hk]
  refine ⟨fun k hk => (hm k hk).imp fun _ h => h.1, ?_⟩
  obtain ⟨params, registration, evidence, hcase, hacc, hw⟩ := check_ok hc
  rw [case_of_bytes hb] at hcase
  exact ⟨params, registration, evidence, hcase,
    (Properties.Composition.answer_accepts_iff _ _ _ _).mp hacc, hw⟩

theorem holds : Holds := fun pp x =>
  soundOfAccepted spec pp x (RunHeld pp x) fun _ => runHeld_of_accepted

/-- **PoUB's entry in on site's list**, its spec on the statement the list gives it. -/
abbrev entry : Spec := Core.Onsite.bandwidth.hosted.spec

/-- **PoUB's entry is sound at 0** for `RunHeld` of its run up to its bit, on the outputs its statement states, on
every device family and for every fuel. -/
def EntryHolds : Prop :=
  ∀ (pp : P2RunSpec.Params) (x : Composition.Stated) (device : Party → Nat → Capabilities) (fuel : Nat),
    entry.SoundFor pp x device fuel (fun run => RunHeld pp x.outputs (resultOf run.log)) 0

theorem entryHolds : EntryHolds := fun pp x =>
  soundOfAccepted entry pp x (RunHeld pp x.outputs) fun _ hA => by
    simp only [entry, Core.Onsite.bandwidth, Composition.Entry.ofRun] at hA
    exact runHeld_of_accepted (Properties.Remote.Policy.entry_accepted spec _root_.id _ _ pp x _ hA)

end Properties.Onsite.Bandwidth
