import Proofs.Properties.Certifier.Records.Accept
import Proofs.Properties.NetworkPeriod

/-!
# Network accounting: the deployed checks

Two executables, over different inputs. No composition of their verdicts is in Lean.

* `recordsCheck` (`network-records`, `verity/network-records/v3`) compares every egress record with the declared
  schedule. The relay's own audit runs it (`lean_audit.py`); no configuration's list does.
* `periodCheck` (`network-period`, `verity/certifier/v0`) is the communication entry of onsite's list
  (`Core.Onsite.communication`). It compares registrations, certificates and one-stage answers, and publishes `K`.
-/

set_option autoImplicit false

namespace Verity.Constructions.Network

/-- The records check, as deployed. -/
def recordsCheck := NetworkVerifier.Records.protocol.check

/-- The period check, as deployed. -/
def periodCheck := NetworkVerifier.Period.protocol.check

/-- **The records check accepts exactly the units whose records are the declared program's.** -/
theorem records_accepts_iff {p : NetworkVerifier.Check.Params} {c : NetworkVerifier.Records.Commitment}
    {e : NetworkVerifier.Records.ByteEvidence} :
    (∃ pub prof, recordsCheck p c e = .accept pub prof) ↔ Properties.NetworkRecords.ProgramRecords p c e.toEvidence :=
  Properties.NetworkRecords.acceptMeans_iff

section Period

open NetworkVerifier.Period Properties.NetworkPeriod

variable {p : NetworkVerifier.Period.Params} {c : NetworkVerifier.Period.Commitment} {e : NetworkVerifier.Period.Evidence}

/-- **What the period check holds of an accepted period.** Every clause but the first two is a deployed predicate over
the registrations, the answers and the published terms. -/
structure PeriodFacts (p : Params) (c : Commitment) (e : Evidence) (pub : Public) : Prop where
  /-- as many registrations and answers as the parameters name -/
  sizes : c.windows.size = p.windows ∧ c.audits.size = p.audits.size ∧ e.windows.size = c.windows.size ∧
    e.audits.size = c.audits.size
  /-- a period is at most one execution phase -/
  one : p.windows ≤ 1
  /-- each scan reads its Programs' rows from a compute audit's slot entries -/
  wired : RowsProgWiredAt p c
  /-- and its state from that audit's -/
  state : RowsStateTiedAt p c
  /-- from the empty state, in the run's first period -/
  start : RowsStateEmptyAt p c
  /-- and charged at full width in every other -/
  charged : StartCharged p pub
  tied : RowsTiedInputWiredAt p c e
  circuit : RowsCircuitHeldAt p c
  ok : RowsOkHeldAt p c
  /-- each answer is of its registered sample, and counts at least that sample's incorrect blocks -/
  sample : AnswersAt SampleHeld p c pub ∧ AnswersAt SampleCharged p c pub
  partly : RowsTiedChargedAt p c e pub
  cap : CapPublished p pub

/-- The three signed records of execution phase `i` and its two rows registrations are of listed keys, under the
period's schedule, and the scan's registration holds both; its answer is an accepting one-stage answer whose digest is
its registration's, over `2T + 1` units. -/
def Attested (p : Params) (c : Commitment) (e : Evidence) : Prop :=
  ∀ (s : Schedule) (sd : ByteArray) (scan : Scan), p.form = .rows s sd scan →
    ∀ (i : ℕ) (reg : Lean.Json) (x : ExecutionPhase), c.windows[i]? = some reg → e.windows[i]? = some x →
      ((x.certificates.zip (records p.link)).all fun (k, l, d) => certifiesOn p l d (p.first + i) k) = true ∧
        x.certificates.size = 3 ∧
        x.registrations.all (holds reg) = true ∧ x.registrations.size = 2 ∧
        ∃ prof pub f, answered s!"window {p.first + i}" reg x.answer = .ok (prof, pub) ∧
          factsOf s!"window {p.first + i}" reg prof pub = .ok f ∧ f.units = 2 * s.window + 1

theorem phases_getElem? {s : Schedule} {sd : ByteArray} {i : ℕ} {reg : Lean.Json} {x : ExecutionPhase}
    (hreg : c.windows[i]? = some reg) (hx : e.windows[i]? = some x) :
    (rowsExecutionPhases p c e s sd)[i]? = some (some <$> rowsExecutionPhaseCheck p s sd c.audits (p.first + i) reg x) := by
  have hz : (c.windows.zip e.windows)[i]? = some (reg, x) := Array.getElem?_zip_eq_some.mpr ⟨hreg, hx⟩
  simp [rowsExecutionPhases, Array.getElem?_zipIdx, hz]

theorem attested_of_accept {pub : Public} {prof : Profile} (h : periodCheck p c e = .accept pub prof) :
    Attested p c e := by
  intro s sd scan hform i reg x hreg hx
  obtain ⟨-, -, -, hws, -, -⟩ := check_rows hform h
  obtain ⟨u, hu⟩ := rowsExecutionPhases_ok hws _ (Array.mem_of_getElem? (phases_getElem? hreg hx))
  cases hr : rowsExecutionPhaseCheck p s sd c.audits (p.first + i) reg x with
  | error r => rw [hr] at hu; cases hu
  | ok v =>
    clear hu hws
    unfold rowsExecutionPhaseCheck at hr
    simp only [bind, Except.bind, pure, Except.pure, refuse] at hr
    repeat' split at hr
    all_goals cases hr
    all_goals
      rename_i hcert hrows _ _ _ hhold _ _ va hans _ vf hfacts hunits
      simp only [Bool.and_eq_true, beq_iff_eq] at hcert hrows hunits
      exact ⟨hcert.2, hcert.1, hhold, hrows, va.1, va.2, vf, hans, hfacts, hunits⟩

theorem windows_le_one {pub : Public} {prof : Profile} (h : periodCheck p c e = .accept pub prof) :
    c.windows.size ≤ 1 := by
  by_contra hn
  obtain ⟨s, sd, scan, hform⟩ : ∃ s sd scan, p.form = .rows s sd scan := by
    cases hf : p.form with | rows s sd scan => exact ⟨s, sd, scan, rfl⟩
  have hreg : c.windows[1]? = some (c.windows[1]'(by omega)) := Array.getElem?_eq_getElem (by omega)
  have := scanStartCheck_of_accept h hform hreg
  simp [scanStartCheck] at this

/-- **An accepted period has all of `PeriodFacts`, and its records are attested.** -/
theorem period_facts {pub : Public} {prof : Profile} (h : periodCheck p c e = .accept pub prof) :
    PeriodFacts p c e pub ∧ Attested p c e := by
  have hw : c.windows.size = p.windows := by
    by_contra hn
    have h' := h
    unfold periodCheck NetworkVerifier.Period.protocol check at h'
    simp only [ne_eq, hn, not_false_eq_true, ↓reduceIte] at h'
    cases h'
  obtain ⟨s, sd, scan, hform⟩ : ∃ s sd scan, p.form = .rows s sd scan := by
    cases hf : p.form with | rows s sd scan => exact ⟨s, sd, scan, rfl⟩
  obtain ⟨ha, hew, hea, -, -, -⟩ := check_rows hform h
  exact ⟨{ sizes := ⟨hw, ha, hew, hea⟩
           one := hw ▸ windows_le_one h
           wired := rowsProgWired _ _ _ _ _ h
           state := rowsStateTied _ _ _ _ _ h
           start := rowsStateEmpty _ _ _ _ _ h
           charged := rowsStartCharged _ _ _ _ _ h
           tied := rowsTiedInputWired _ _ _ _ _ h
           circuit := rowsCircuitHeld _ _ _ _ _ h
           ok := rowsOkHeld _ _ _ _ _ h
           sample := ⟨registeredSampleHeld _ _ _ _ _ h, sampleBoundCharged _ _ _ _ _ h⟩
           partly := rowsTiedCharged _ _ _ _ _ h
           cap := rowsCapPublished _ _ _ _ _ h }, attested_of_accept h⟩

end Period

end Verity.Constructions.Network
