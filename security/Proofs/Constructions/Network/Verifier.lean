import NetworkVerifier.RowsAudit
import Proofs.Properties.Certifier.Records.Accept
import Proofs.Properties.NetworkPeriod

/-!
# Network accounting: the deployed checks

Four executables. No composition of their verdicts is in Lean.

* `recordsCheck` (`network-records`, `verity/network-records/v3`) compares every egress record with the declared
  schedule. Its launcher is `lean_audit.Audit`, which only tests call; no configuration's list has it.
* the rows check (`network-rows`, `verity/network-rows/v1`), which the relay's check launches, is in `Rows.lean`. The clause
  it shares with the records check, `Certifies`, is here, with the signature clause under it, `Authentic`.
* the span check (`network-span`, `verity/certifier/span/v0`), which `onsite-counted` composes, is in `Span.lean`.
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

/-- A loop that only throws ends exactly when no step threw. -/
theorem forIn_iff {α : Type} {f : α → Except String (ForInStep PUnit)} (yields : ∀ a x, f a = .ok x → x = .yield ⟨⟩) :
    ∀ {l : List α} {u : PUnit}, (forIn l PUnit.unit fun a _ => f a) = .ok u ↔ ∀ a ∈ l, f a = .ok (.yield ⟨⟩)
  | [], _ => by simp [pure, Except.pure]
  | b :: l, u => by
    rw [List.forIn_cons, List.forall_mem_cons, ← forIn_iff yields (u := u)]
    cases hb : f b with
    | error _ => simp [bind, Except.bind]
    | ok x => obtain rfl := yields b x hb; simp [bind, Except.bind]

/-- **The clause the records and rows checks share: `r` certifies a grid.** Its certificate is the key's over the digest of
the head `record_head` makes of that grid and status. -/
def Certifies (q : NetworkVerifier.Check.Params) (d : NetworkVerifier.Direction) (l : String) (w : ℕ)
    (g : NetworkVerifier.Check.Grid) (par : ByteArray) (grid : NetworkVerifier.Records.RawGrid) (st : Option String)
    (r : NetworkVerifier.Check.Certified) : Prop :=
  ∃ dg H, Properties.NetworkRecords.CertificateVerifies q d l w r dg ∧
    NetworkVerifier.recordHead l d w grid st g par true = .ok H ∧ H.digest = .ok dg

/-- **The signature clause every check here shares**: the certificate is the key's, and its signature verifies over its own
fields' message in the session. -/
def Authentic (q : NetworkVerifier.Check.Params) (c : NetworkVerifier.Check.Certificate) : Prop :=
  c.keyId = q.key.extract 0 16 ∧ ∃ m, NetworkVerifier.certificateMessage c.keyId q.session c.link c.direction c.window c.digest = .ok m ∧
    Properties.Certifier.LmsVerifies q m c.signature

theorem signs_iff {q : NetworkVerifier.Check.Params} {c : NetworkVerifier.Check.Certificate} :
    c.signs q.lms q.key q.session = true ↔ Authentic q c := by
  unfold NetworkVerifier.Check.Certificate.signs Authentic Properties.Certifier.LmsVerifies
  rw [Bool.and_eq_true, Properties.Certifier.CheckProofs.ba_beq]
  refine and_congr_right fun _ => ?_
  cases NetworkVerifier.certificateMessage c.keyId q.session c.link c.direction c.window c.digest with
  | error _ => simp
  | ok m =>
    cases Lms.Signature.decode q.lms c.signature with
    | error _ => simp
    | ok s => simp only [Except.ok.injEq, exists_eq_left']; exact Properties.Certifier.CheckProofs.toOption_true

/-- `Certifies`' certificate is authentic: the clause is its last part. -/
theorem authentic_of_verifies {q : NetworkVerifier.Check.Params} {d : NetworkVerifier.Direction} {l : String} {w : ℕ}
    {r : NetworkVerifier.Check.Certified} {dg : ByteArray} (h : Properties.NetworkRecords.CertificateVerifies q d l w r dg) :
    Authentic q r.certificate := by
  obtain ⟨-, hd, hk, hl, hdir, hw, m, hm, hs⟩ := h
  exact ⟨hk, m, by rw [hk, hl, hdir, hw, hd]; exact hm, hs⟩

/-- What `records_accepts_iff` asks of a certified egress record is that it certifies the declared program's grid. -/
theorem certifiesProgram_iff {q : NetworkVerifier.Check.Params} {eg : ByteArray} {l : String} {w : ℕ}
    {r : NetworkVerifier.Check.Certified} {P : NetworkVerifier.Records.RawGrid} :
    Properties.NetworkRecords.CertifiesProgram q eg l w r P ↔ Certifies q .egress l w q.grid eg P none r :=
  ⟨fun ⟨dg, H, hc, hh, hd, _⟩ => ⟨dg, H, hc, hh, hd⟩,
    fun ⟨dg, H, hc, hh, hd⟩ => ⟨dg, H, hc, hh, hd, Properties.NetworkRecords.CheckProofs.head_or hc.1 hd⟩⟩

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

/-- What the period check holds of execution phase `i`'s signed records, its registrations and its answer. -/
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

theorem form_rows (p : Params) : ∃ s sd scan, p.form = .rows s sd scan := by
  cases p.form; exact ⟨_, _, _, rfl⟩

/-- What the period check holds of one execution phase `w`, the clauses the library reads. -/
structure WindowFacts (p : Params) (s : Schedule) (sd : ByteArray) (w : ℕ) (reg : Lean.Json) (x : ExecutionPhase) :
    Prop where
  certificates : ∃ k0 k1 k2, x.certificates = #[k0, k1, k2] ∧ certifiesOn p p.link .ingress w k0 = true ∧
    certifiesOn p p.link .egress w k1 = true ∧ certifiesOn p (p.link ++ "-fails") .egress w k2 = true
  rows : ∃ r0 r1, x.registrations = #[r0, r1] ∧ rowsCheck p s sd w .ingress r0 = .ok () ∧
    rowsCheck p s sd w .egress r1 = .ok ()
  holds : x.registrations.all (holds reg) = true
  answer : ∃ prof pub f, answered s!"window {w}" reg x.answer = .ok (prof, pub) ∧
    factsOf s!"window {w}" reg prof pub = .ok f ∧ f.units = 2 * s.window + 1

theorem windowFacts {s : Schedule} {sd : ByteArray} {scan : Scan} {pub : Public} {prof : Profile} (hform : p.form = .rows s sd scan)
    (h : periodCheck p c e = .accept pub prof) {i : ℕ} {reg : Lean.Json} {x : ExecutionPhase}
    (hreg : c.windows[i]? = some reg) (hx : e.windows[i]? = some x) : WindowFacts p s sd (p.first + i) reg x := by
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
      rename_i hcert hrows u1 u2 hloop hhold u3 u4 va hans u5 vf hfacts hunits
      simp only [Bool.and_eq_true, beq_iff_eq] at hcert hrows hunits
      obtain ⟨k0, k1, k2, hk⟩ : ∃ k0 k1 k2, x.certificates = #[k0, k1, k2] := by
        rcases hc : x.certificates with ⟨l⟩
        rw [hc] at hcert
        match l, hcert.1 with
        | [a, b, d], _ => exact ⟨a, b, d, rfl⟩
      obtain ⟨r0, r1, hr⟩ : ∃ r0 r1, x.registrations = #[r0, r1] := by
        rcases hc : x.registrations with ⟨l⟩
        rw [hc] at hrows
        match l, hrows with
        | [a, b], _ => exact ⟨a, b, rfl⟩
      rw [hr] at hloop
      rw [hk] at hcert
      simp [records] at hcert
      have z : #[r0, r1].zip #[NetworkVerifier.Direction.ingress, NetworkVerifier.Direction.egress] =
          [(r0, NetworkVerifier.Direction.ingress), (r1, NetworkVerifier.Direction.egress)].toArray := by simp
      rw [z, List.forIn_toArray] at hloop
      cases h0 : rowsCheck p s sd (p.first + i) .ingress r0 with
      | error er => simp [h0, bind, Except.bind] at hloop
      | ok v0 =>
        cases h1 : rowsCheck p s sd (p.first + i) .egress r1 with
        | error er => simp [h0, h1, bind, Except.bind] at hloop
        | ok v1 =>
          exact ⟨⟨k0, k1, k2, hk, hcert⟩, ⟨r0, r1, hr, h0, h1⟩, hhold, ⟨va.1, va.2, vf, hans, hfacts, hunits⟩⟩

theorem attested_of_accept {pub : Public} {prof : Profile} (h : periodCheck p c e = .accept pub prof) :
    Attested p c e := by
  intro s sd scan hform i reg x hreg hx
  obtain ⟨⟨k0, k1, k2, hk, c0, c1, c2⟩, ⟨r0, r1, hr, -, -⟩, hold, ans⟩ := windowFacts hform h hreg hx
  exact ⟨by rw [hk]; simp [records, c0, c1, c2], by rw [hk]; rfl, hold, by rw [hr]; rfl, ans⟩

theorem windows_le_one {pub : Public} {prof : Profile} (h : periodCheck p c e = .accept pub prof) :
    c.windows.size ≤ 1 := by
  by_contra hn
  obtain ⟨s, sd, scan, hform⟩ : ∃ s sd scan, p.form = .rows s sd scan := form_rows p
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
  obtain ⟨s, sd, scan, hform⟩ : ∃ s sd scan, p.form = .rows s sd scan := form_rows p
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

/-! ### The exact characterisation, and what the verdict does not read -/

/-- Every finding the check looks for, in its order. -/
def findings (p : Params) (c : Commitment) (e : Evidence) : List (Option (Core.Verdict × String)) :=
  match p.form with
  | .rows s sd _ =>
    let ws := rowsExecutionPhases p c e s sd
    let scans := ws.filterMap (·.toOption.join)
    (startChecks p e).toList ++ ws.toList.map findingOf ++
      [scans[0]?.bind fun (f0, _) => (scans.find? (·.1.delta != f0.delta)).map fun (f, _) =>
          (.reject, s!"a scan's δ {f.delta.toString} is not the period's, {f0.delta.toString}"),
        rowsWfCheck p, connectionRowsCheck p] ++ (auditChecks p c e).toList.map findingOf ++ (wiredChecks p c).toList ++
      ((stateChecks p c).toList ++ (tiedInputChecks p e).toList) ++ (scanStartChecks p c).toList ++
      (okChecks p c).toList ++ (heldChecks p c).toList

theorem firstFinding_eq_none {fs : List (Option (Core.Verdict × String))} (h : ∀ f ∈ fs, f = none) :
    firstFinding fs = none := by
  have h1 : (fs.findSome? fun f => f.filter (·.1 == .reject)) = none :=
    List.findSome?_eq_none_iff.mpr fun f hf => by rw [h f hf]; rfl
  simp only [firstFinding, h1]
  exact List.findSome?_eq_none_iff.mpr fun f hf => h f hf

/-- **The period check accepts exactly when the sizes match and it has no finding.** -/
theorem period_accepts_iff : (∃ pub prof, periodCheck p c e = .accept pub prof) ↔
    (c.windows.size = p.windows ∧ c.audits.size = p.audits.size ∧ e.windows.size = c.windows.size ∧
      e.audits.size = c.audits.size) ∧ ∀ f ∈ findings p c e, f = none := by
  obtain ⟨s, sd, scan, hform⟩ : ∃ s sd scan, p.form = .rows s sd scan := form_rows p
  constructor
  · rintro ⟨pub, prof, h⟩
    refine ⟨(period_facts h).1.sizes, ?_⟩
    replace h : check p c e = .accept pub prof := h
    unfold check at h
    split at h
    · cases h
    split at h
    · cases h
    split at h
    · cases h
    split at h
    · cases h
    simp only [hform] at h
    split at h
    · cases h
    · cases h
    · rename_i hF
      simp only [findings, hform]
      exact firstFinding_none hF
  · rintro ⟨⟨h1, h2, h3, h4⟩, hf⟩
    have hF := firstFinding_eq_none hf
    simp only [findings, hform] at hF
    change ∃ pub prof, check p c e = .accept pub prof
    unfold check
    simp only [h1, h2, h3, h4, ne_eq, not_true_eq_false, ↓reduceIte, hform]
    split
    · rename_i hG; exact absurd (hF.symm.trans hG) (by simp)
    · rename_i hG; exact absurd (hF.symm.trans hG) (by simp)
    · exact ⟨_, _, rfl⟩

/-- **The verdict does not read the jitter bound**, from which `K` takes its jitter term: whatever bound the caller names,
the same runs are accepted. -/
theorem jitter_unread (J : ℕ) (h : ∃ pub prof, periodCheck p c e = .accept pub prof) :
    ∃ pub prof, periodCheck { p with jitter := J } c e = .accept pub prof := by
  rw [period_accepts_iff] at h ⊢
  exact h

/-- An answer with a reason, which one-stage's verifier gives with no accept. -/
def marked (x : Core.Answer) : Core.Answer := if x.verdict = .accept then { x with reason := some (x.reason.getD "") } else x

theorem answered_marked (what : String) (reg : Lean.Json) (x : Core.Answer) :
    answered what reg (marked x) = answered what reg x := by
  unfold marked
  split
  · simp only [answered, Option.getD_some]
  · rfl

/-- The evidence with every accepting answer marked. -/
def markedEvidence (e : Evidence) : Evidence :=
  { e with audits := e.audits.map marked, windows := e.windows.map fun x => { x with answer := marked x.answer } }

theorem findings_marked : findings p c (markedEvidence e) = findings p c e := by
  have h1 : ∀ s sd, rowsExecutionPhases p c (markedEvidence e) s sd = rowsExecutionPhases p c e s sd := by
    intro s sd
    simp only [rowsExecutionPhases, markedEvidence, Array.zip_map_right, Array.zipIdx_map, Array.map_map]
    congr 1
    funext ⟨⟨reg, x⟩, i⟩
    simp [rowsExecutionPhaseCheck, answered_marked]
  have h2 : auditChecks p c (markedEvidence e) = auditChecks p c e := by
    simp only [auditChecks, markedEvidence, Array.zip_map_right, Array.zipIdx_map, Array.map_map]
    congr 1
    funext ⟨⟨⟨a, reg⟩, x⟩, i⟩
    simp [auditCheck, answered_marked]
  have h3 : tiedInputChecks p (markedEvidence e) = tiedInputChecks p e := by
    unfold tiedInputChecks
    split
    simp only [markedEvidence, Array.zipIdx_map, Array.map_map]
    congr 1
    funext ⟨x, i⟩
    simp only [Function.comp_def, Prod.map, id, tiedInputCheck, tiedInputWired, tiedUnheld, marked]
    split <;> rfl
  simp only [findings, h1, h2, h3]
  rfl

theorem answered_ok {what : String} {reg : Lean.Json} {x : Core.Answer} {y : Core.Integrity × Lean.Json}
    (h : answered what reg x = .ok y) : x.verdict = .accept ∧ x.digest = (Flock.WindowRecord.digest reg).toOption := by
  unfold answered at h
  repeat' split at h
  all_goals first | cases h; done | simp_all

/-- **The check does not verify the answers it reads**: the deployed `AnswersVerified` holds only if no accepted period has one. -/
theorem answersVerified_vacuous (verified : AnswersVerified) {pub : Public} {prof : Profile}
    (h : periodCheck p c e = .accept pub prof) : answersRead e = #[] := by
  obtain ⟨pub', prof', h'⟩ : ∃ pub prof, periodCheck p c (markedEvidence e) = .accept pub prof := by
    have := period_accepts_iff.mp ⟨pub, prof, h⟩
    rw [period_accepts_iff, findings_marked]
    simpa [markedEvidence] using this
  have never : ∀ x ∈ answersRead e, x.verdict ≠ .accept := by
    intro x hx hv
    have hm : marked x ∈ answersRead (markedEvidence e) := by
      have : answersRead (markedEvidence e) = (answersRead e).map marked := by
        simp [answersRead, markedEvidence, Function.comp_def]
      rw [this]; exact Array.mem_map_of_mem hx
    obtain ⟨a, b, d, hans⟩ := verified _ _ _ _ _ h' _ hm
    have hr : (marked x).reason.isSome = true ∧ (marked x).verdict = .accept := by simp [marked, hv]
    rw [← hans] at hr
    unfold Core.Protocol.answer at hr
    repeat' split at hr
    all_goals simp at hr
  obtain ⟨⟨-, h2, h3, h4⟩, -⟩ := period_accepts_iff.mp ⟨pub, prof, h⟩
  obtain ⟨s, sd, scan, hform⟩ : ∃ s sd scan, p.form = .rows s sd scan := form_rows p
  have hw : e.windows = #[] := by
    by_contra hn
    have h0 : 0 < e.windows.size := Array.size_pos_iff.mpr hn
    have hx := Array.getElem?_eq_getElem h0
    obtain ⟨-, -, -, -, _, _, _, ha, -⟩ := (period_facts h).2 s sd scan hform 0 _ _
      (Array.getElem?_eq_getElem (h3 ▸ h0)) hx
    exact never _ (Array.mem_append_right _ (Array.mem_map_of_mem (Array.getElem_mem h0))) (answered_ok ha).1
  have ha : e.audits = #[] := by
    by_contra hn
    have h0 : 0 < e.audits.size := Array.size_pos_iff.mpr hn
    obtain ⟨-, -, -, -, has, -⟩ := check_rows hform h
    obtain ⟨f, hf⟩ := findingOf_none (has _ (Array.mem_of_getElem? (auditChecks_getElem?
      (Array.getElem?_eq_getElem (show 0 < p.audits.size by omega)) (Array.getElem?_eq_getElem (show 0 < c.audits.size by omega))
      (Array.getElem?_eq_getElem h0))))
    obtain ⟨_, _, hans, -⟩ := auditCheck_facts hf
    exact never _ (Array.mem_append_left _ (Array.getElem_mem h0)) (answered_ok hans).1
  simp [answersRead, hw, ha]

end Period

end Verity.Constructions.Network
