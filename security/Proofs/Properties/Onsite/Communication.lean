module

public import CoreOnsite
public import Properties.Onsite.Communication
public import Proofs.Properties.Spec.Rounds
public import Proofs.Properties.Remote.Policy

/-!
# Network attestation's spec is sound: the proofs

Network attestation's order is the attester's starts to the verifier, ten rounds an epoch, the first five to the prover
and the last five to the verifier (`lastHeld_epoch`, by `Core.Spec.lastHeld_rounds_from`), folded over the period's
epochs (`Core.Spec.lastHeld_foldr_from`), the prover's commitment and evidence, and the last round. So a walk of the
verifier's that reaches the last round read the log's message at each of its places and holds its bytes there, and
holds no bytes at the others (`lastHeld_communication`). What it holds then has the bytes of what it holds of the run's
log (`heldOf`), so the case it reads is that one (`case_of_bytes`), and the check's acceptance of it is the period
check's acceptance of what it decodes to (`Properties.Composition.answer_accepts_iff`): `runHeld_of_accepted`, and so
`holds`, by `Core.Spec.soundOfAccepted`; the entry's last round holds the spec's check and more
(`Properties.Remote.Policy.entry_accepted`), which is `entryHolds`.
-/

@[expose] public section

namespace Properties.Onsite.Communication

open Core Core.Spec Properties.Spec.Loop
open Lean (Json)
open NetworkVerifier

theorem verifierAt_le {pp : RunSpec.Params} {k : Nat} (hk : VerifierAt pp k) : k ≤ RunSpec.evidenceAt pp := by
  rcases hk with rfl | ⟨i, hi, j, hj, -, rfl⟩ | rfl | rfl <;>
    simp only [RunSpec.START_AT, RunSpec.EPOCH, RunSpec.epochAt, RunSpec.commitmentAt, RunSpec.evidenceAt] at * <;>
    omega

/-- A place of the order that is none of the verifier's, up to the evidence's, is one of an epoch's first five. -/
theorem prover_at {pp : RunSpec.Params} {k : Nat} (hk : ¬ VerifierAt pp k) (hle : k ≤ RunSpec.evidenceAt pp) :
    ∃ i < pp.checked.windows, ∃ j < RunSpec.OUT_RECORD_IN, k = RunSpec.epochAt i + j := by
  simp only [VerifierAt, RunSpec.START_AT, RunSpec.EPOCH, RunSpec.OUT_RECORD_IN, RunSpec.epochAt,
    RunSpec.commitmentAt, RunSpec.evidenceAt, not_or, not_exists, not_and] at hk hle ⊢
  obtain ⟨h0, hE, hC, hV⟩ := hk
  refine ⟨(k - 1) / 10, by omega, (k - 1) % 10, ?_, by omega⟩
  by_contra hj
  exact hE ((k - 1) / 10) (by omega) ((k - 1) % 10) (by omega) (by omega) (by omega)

theorem heldOf_bytes_of_at {pp : RunSpec.Params} {L : Log} {k : Nat} {e : Core.Entry} (hk : VerifierAt pp k)
    (he : L.message k = some e) : (heldOf pp L).bytes k = e.bytes := by
  have hle := verifierAt_le hk
  simp [heldOf, Held.bytes, hk, he, Nat.lt_succ_of_le hle]

theorem heldOf_bytes_of_not {pp : RunSpec.Params} {L : Log} {k : Nat} (hk : ¬ VerifierAt pp k) :
    (heldOf pp L).bytes k = .empty := by
  simp only [heldOf, Held.bytes, Array.getElem?_map, Array.getElem?_range]
  split <;> simp [hk]

/-- **An epoch**: ten rounds, the verifier a party to the last five, the output record, the three certificates and
the registrations. -/
theorem lastHeld_epoch {d : Capabilities} {id : String} {parties : List Party} {M₀ : Log} {h' : Held}
    {pp : RunSpec.Params} {i : Nat} {O : Order Unit} {M : Log} {h : Held}
    (hM : ∀ k, h.size ≤ k → M.message k = M₀.message k)
    (hl : LastHeld d (RunSpec.epoch pp i O) id parties M h none h') :
    ∃ (M' : Log) (h₀ : Held), h₀.size = h.size + RunSpec.EPOCH ∧
      (∀ k, h₀.size ≤ k → M'.message k = M₀.message k) ∧ LastHeld d O id parties M' h₀ none h' ∧
      ∀ j < RunSpec.EPOCH,
        (RunSpec.OUT_RECORD_IN ≤ j → ∃ e, M₀.message (h.size + j) = some e ∧ h'.bytes (h.size + j) = e.bytes) ∧
        (j < RunSpec.OUT_RECORD_IN → h'.bytes (h.size + j) = .empty) := by
  rw [RunSpec.epoch] at hl
  obtain ⟨M', h₀, hs, hM', hl, hG⟩ := lastHeld_rounds_from O _ M h hM hl
  refine ⟨M', h₀, hs, hM', hl, fun j hj => ?_⟩
  have hs' : h₀.size = h.size + RunSpec.EPOCH := hs
  obtain ⟨hT, hF⟩ := hG j _ (List.getElem?_eq_getElem (by omega))
  refine ⟨fun hj' => hT ?_, fun hj' => hF ?_⟩ <;>
    simp only [RunSpec.EPOCH, RunSpec.OUT_RECORD_IN] at hj hj' <;>
    (obtain rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl :
      j = 0 ∨ j = 1 ∨ j = 2 ∨ j = 3 ∨ j = 4 ∨ j = 5 ∨ j = 6 ∨ j = 7 ∨ j = 8 ∨ j = 9 := (by omega)) <;>
    first | omega | rfl

/-- **The verifier's walk of network attestation's order that reaches its last round** read the log's message at each
of its places and holds its bytes there, holds no bytes at the others, and the check accepts what it holds. -/
theorem lastHeld_communication {pp : RunSpec.Params} {x : Json} {d : Capabilities} {id : String} {parties : List Party}
    {M : Log} {h' : Held} (hl : LastHeld d (RunSpec.order pp x) id parties M #[] none h') :
    (∀ k, VerifierAt pp k → ∃ e, M.message k = some e ∧ h'.bytes k = e.bytes) ∧
      (∀ k, ¬ VerifierAt pp k → h'.bytes k = .empty) ∧ RunSpec.check pp x h' = .ok () := by
  rw [RunSpec.order] at hl
  obtain ⟨M₁, h₁, hs₁, hM₁, hl, hS, -⟩ := lastHeld_round_from (M₀ := M) (fun _ _ => rfl) hl
  obtain ⟨M₂, h₂, hs₂, hM₂, hl, hE⟩ := lastHeld_foldr_from (M₀ := M) (h' := h') (RunSpec.epoch pp) RunSpec.EPOCH
    (fun _ s => ∀ j < RunSpec.EPOCH,
      (RunSpec.OUT_RECORD_IN ≤ j → ∃ e, M.message (s + j) = some e ∧ h'.bytes (s + j) = e.bytes) ∧
      (j < RunSpec.OUT_RECORD_IN → h'.bytes (s + j) = .empty))
    (fun _ _ _ _ hM hl => by
      obtain ⟨M', h₀, hs, hM', hl, hG⟩ := lastHeld_epoch hM hl
      exact ⟨M', h₀, hs, hM', hl, hG⟩) _ _ M₁ h₁ hM₁ hl
  obtain ⟨M₃, h₃, hs₃, hM₃, hl, hC, -⟩ := lastHeld_round_from hM₂ hl
  obtain ⟨M₄, h₄, hs₄, -, hl, hV, -⟩ := lastHeld_round_from hM₃ hl
  rw [LastHeld] at hl
  obtain ⟨-, hh, hc⟩ := hl
  rw [← hh] at hc
  have hs₁' : h₁.size = 1 := by simpa using hs₁
  have hs₂' : h₂.size = RunSpec.commitmentAt pp := by rw [hs₂, hs₁', List.length_range]; rfl
  have hs₃' : h₃.size = RunSpec.evidenceAt pp := by rw [hs₃, hs₂']; rfl
  have hepoch : ∀ i, h₁.size + RunSpec.EPOCH * i = RunSpec.epochAt i := fun i => by rw [hs₁']; rfl
  have hE' : ∀ i < pp.checked.windows, ∀ j < RunSpec.EPOCH,
      (RunSpec.OUT_RECORD_IN ≤ j →
        ∃ e, M.message (RunSpec.epochAt i + j) = some e ∧ h'.bytes (RunSpec.epochAt i + j) = e.bytes) ∧
      (j < RunSpec.OUT_RECORD_IN → h'.bytes (RunSpec.epochAt i + j) = .empty) := fun i hi => by
    have := hE i i (by simp [hi])
    rwa [hepoch] at this
  refine ⟨fun k hk => ?_, fun k hk => ?_, hc⟩
  · rcases hk with rfl | ⟨i, hi, j, hj, hj', rfl⟩ | rfl | rfl
    · simpa [RunSpec.START_AT] using hS rfl
    · exact (hE' i hi j hj).1 hj'
    · rw [← hs₂']
      exact hC rfl
    · rw [← hs₃']
      exact hV rfl
  · by_cases hle : k ≤ RunSpec.evidenceAt pp
    · obtain ⟨i, hi, j, hj, rfl⟩ := prover_at hk hle
      exact (hE' i hi j (by simp only [RunSpec.OUT_RECORD_IN, RunSpec.EPOCH] at hj ⊢; omega)).2 hj
    · have hsz : h'.size = RunSpec.evidenceAt pp + 1 := by rw [hh, hs₄, hs₃']
      rw [Held.bytes, Array.getElem?_eq_none (by omega)]
      rfl

/-- The case the last round reads is a function of the bytes the verifier holds. -/
theorem case_of_bytes {pp : RunSpec.Params} {h₁ h₂ : Held} (hb : Held.bytes h₁ = Held.bytes h₂) :
    RunSpec.case pp h₁ = RunSpec.case pp h₂ := by
  unfold RunSpec.case RunSpec.evidence RunSpec.heldArr RunSpec.heldJson
  rw [hb]

/-- An accepting last move of network attestation's spec, on a run's log up to its bit, gives `RunHeld` of the run. -/
theorem runHeld_of_accepted {pp : RunSpec.Params} {x : Json} {log : Log}
    (hA : Accepted RunSpec.spec pp x (resultOf log).log) : RunHeld pp (resultOf log) := by
  obtain ⟨held, d, place, τ, rfl, h⟩ := hA
  obtain ⟨h', hl⟩ := walk_lastHeld d h
  obtain ⟨hv, hn, hc⟩ := lastHeld_communication hl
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
  simp only [RunSpec.check] at hc
  rw [case_of_bytes hb] at hc
  cases hcase : RunSpec.case pp (heldOf pp ((resultOf log).log.of .verifier)) with
  | error _ => simp [hcase, bind, Except.bind] at hc
  | ok t =>
    obtain ⟨params, commitment, evidence⟩ := t
    simp only [hcase, bind, Except.bind] at hc
    obtain ⟨p, c, ev, hp, hc', he, pub, prof, hch⟩ :=
      (Properties.Composition.answer_accepts_iff _ _ _ _).mp (Properties.Remote.Policy.accepted_ok hc)
    exact ⟨params, commitment, evidence, rfl, p, c, ev, pub, prof, hp, hc', he, hch⟩

theorem holds : Holds := fun pp x =>
  soundOfAccepted RunSpec.spec pp x (RunHeld pp) fun _ => runHeld_of_accepted

/-- **Network attestation's entry in on site's list**, its spec on the statement the list gives it. -/
abbrev entry : Spec := Core.Onsite.communication.hosted.spec

/-- **Network attestation's entry is sound at 0** for `RunHeld` of its run up to its bit, on every device family and
for every fuel. -/
def EntryHolds : Prop :=
  ∀ (pp : RunSpec.Params) (x : Composition.Stated) (device : Party → Nat → Capabilities) (fuel : Nat),
    entry.SoundFor pp x device fuel (fun run => RunHeld pp (resultOf run.log)) 0

theorem entryHolds : EntryHolds := fun pp x =>
  soundOfAccepted entry pp x (RunHeld pp) fun _ hA => by
    simp only [entry, Core.Onsite.communication, Composition.Entry.ofRun] at hA
    exact runHeld_of_accepted (Properties.Remote.Policy.entry_accepted RunSpec.spec _root_.id _ _ pp x _ hA)

end Properties.Onsite.Communication
