import constructions.Network.Protocol
import constructions.Network.Count
import Proofs.Constructions.Network.Verifier

/-!
# Network accounting: the deployed period check refines the library's

The library (`experimental/constructions/Network`) states the period check over a `Scheme` of primitives. Here the scheme
is the deployed one (`deployed`: LMS over the certificate message, the cells head's tagged SHA-512, the rows' frame-v3
domain, one-stage's registration digest) and the messages are the deployed check's values, read by `params`,
`declaration`, `phase` and `answers`. `refines`: where the deployed check accepts, the library's accepts. `published_K`:
the `K` it then publishes is the library's `K` of the cells' caps, the period's start and each scan's terms.

The converse does not hold. The deployed check also refuses on clauses the library does not carry: the scan's Program
(`NetworkVerifier.ScanOk.named "program"`), the rows registrations' format fields and their signer's listing, the certificates' key
identifiers, the scan's wiring to the compute audits (`wired`, `progTied`), its state and start, its ok bits, the class
circuit (`held`), the sessions' signed starts, each answer's protocol and profile, one δ a period, the frames' and the
connection rows' findings.
-/

set_option autoImplicit false

namespace Verity.Constructions.Network

open NetworkVerifier.Period Properties.NetworkPeriod
open NetworkVerifier (Direction)
open _root_.Constructions.Network (Scheme Stamp End)

namespace Refines

/-- The link and direction of the record an end names: the requests', the responses', the fails'. -/
def linkOf (link : String) : End → String × Direction
  | .ingress => (link, .ingress)
  | .egress => (link, .egress)
  | .fails => (link ++ "-fails", .egress)

/-- **The deployed primitives**, for one link under one schedule. A word is a byte string. `commit` is the attester's
commitment to a window's rows, which no check computes: any function. -/
@[reducible] def deployed (lms : Lms.Params) (link : String) (s : Schedule) (commit : List (List Bool) → ByteArray) : Scheme where
  Word := ByteArray
  Key := ByteArray
  Sig := ByteArray
  Reg := Lean.Json
  verify key st dg sig :=
    ({ keyId := key.extract 0 16, link := (linkOf link st.end).1, direction := (linkOf link st.end).2,
       window := st.window, digest := dg, signature := sig } : NetworkVerifier.Check.Certificate).signs lms key st.session
  head st sd wiring root :=
    match rowsDomain s sd st.session link (linkOf link st.end).2 st.window with
    | .ok dom =>
      (headDigest link (linkOf link st.end).2 st.window sd s wiring dom root).toOption.getD .empty
    | .error _ => .empty
  domain st sd := (rowsDomain s sd st.session link (linkOf link st.end).2 st.window).toOption.getD .empty
  commit := commit
  id reg := (Flock.WindowRecord.digest reg).toOption.getD .empty
  names reg root dom :=
    let entries := fun (k : String) => match reg.getObjValD k with | .arr xs => xs | _ => #[]
    (entries "roots" ++ entries "registered").any fun e =>
      NetworkVerifier.ScanOk.named "root" (Flock.hexOf root) e && NetworkVerifier.ScanOk.named "domain" (Flock.hexOf dom) e

open _root_.Constructions.Network (Entry Declaration Certificate Rows Answer Answers windowsFrom accepts)

variable (commit : List (List Bool) → ByteArray)

/-! ## The messages as the deployed values -/

/-- The library's parameters of the deployed ones, under the schedule `s` of digest `sd`. -/
def params (p : Params) (s : Schedule) (sd : ByteArray)  : _root_.Constructions.Network.Params (deployed p.lms p.link s commit) :=
  ⟨p.entries.toList.map fun e => ⟨e.key, e.session, e.start⟩, p.first, p.windows, sd, 2 * s.window + 1⟩

def declaration (p : Params) (s : Schedule) (c : Commitment) : Declaration (deployed p.lms p.link s commit) :=
  ⟨c.windows.toList, c.audits.toList⟩

def phase (p : Params) (s : Schedule) (x : ExecutionPhase) :
    _root_.Constructions.Network.ExecutionPhase (deployed p.lms p.link s commit) :=
  ⟨x.certificates.toList.map fun k => ⟨k.digest, k.signature⟩,
    x.registrations.toList.map fun r => ⟨r.root, r.wiring, r.signature⟩⟩

/-- An answer as the library reads it: the digest it is for, whether its verdict is an accept, and the units the
deployed check reads of its profile (`factsOf`), 0 where it reads none. -/
def answerOf (p : Params) (s : Schedule) (what : String) (reg : Lean.Json) (a : Core.Answer) :
    Answer (deployed p.lms p.link s commit) :=
  ⟨a.digest.getD .empty, (match a.verdict with | .accept => true | _ => false),
    match NetworkVerifier.Period.answered what reg a with
    | .ok (prof, pub) => (match factsOf what reg prof pub with | .ok f => f.units | .error _ => 0)
    | .error _ => 0⟩

/-- The windows' answers, the first window's number `w`. -/
def windowAnswers (p : Params) (s : Schedule) : ℕ → List Lean.Json → List ExecutionPhase →
    List (Answer (deployed p.lms p.link s commit))
  | w, reg :: regs, x :: xs => answerOf commit p s s!"window {w}" reg x.answer :: windowAnswers p s (w + 1) regs xs
  | _, _, _ => []

/-- The audits' answers, the first audit's number `i`. -/
def auditAnswers (p : Params) (s : Schedule) : ℕ → List Lean.Json → List Core.Answer →
    List (Answer (deployed p.lms p.link s commit))
  | i, reg :: regs, x :: xs => answerOf commit p s s!"audit {i}" reg x :: auditAnswers p s (i + 1) regs xs
  | _, _, _ => []

def answers (p : Params) (s : Schedule) (c : Commitment) (e : Evidence) : Answers (deployed p.lms p.link s commit) :=
  ⟨windowAnswers commit p s p.first c.windows.toList e.windows.toList,
    auditAnswers commit p s 0 c.audits.toList e.audits.toList⟩

/-! ## The clauses -/

variable {commit} {p : Params} {s : Schedule} {sd : ByteArray}

theorem entryAt_params (w : ℕ) :
    _root_.Constructions.Network.entryAt (params commit p s sd) w =
      (NetworkVerifier.Period.entryAt p w).map fun e => ⟨e.key, e.session, e.start⟩ := by
  simp [_root_.Constructions.Network.entryAt, params, NetworkVerifier.Period.entryAt, Array.back?,
    List.getLast?_eq_getElem?, List.filter_map, Function.comp_def]
  rw [← Array.toList_filter, Array.getElem?_toList, Array.length_toList]

/-- A certificate the deployed check holds to an end and a window verifies in the library's scheme. -/
theorem verify_of_certifiesOn {e : NetworkVerifier.Period.Entry} {w : ℕ} {d : End} {k : NetworkVerifier.Check.Certificate}
    (at_ : NetworkVerifier.Period.entryAt p w = some e)
    (ok : certifiesOn p (Refines.linkOf p.link d).1 (Refines.linkOf p.link d).2 w k = true) :
    (deployed p.lms p.link s commit).verify e.key ⟨e.session, d, w - e.start⟩ k.digest k.signature = true := by
  simp only [certifiesOn, at_, Option.any_some, Bool.and_eq_true, beq_iff_eq] at ok
  obtain ⟨⟨⟨hd, hl⟩, hw⟩, signs⟩ := ok
  have key : k.keyId = e.key.extract 0 16 := by
    simp only [NetworkVerifier.Check.Certificate.signs, Bool.and_eq_true] at signs
    exact Properties.Certifier.CheckProofs.ba_beq.mp signs.1
  have eq : k = (⟨e.key.extract 0 16, (Refines.linkOf p.link d).1, (Refines.linkOf p.link d).2, w - e.start, k.digest,
      k.signature⟩ : NetworkVerifier.Check.Certificate) := by
    cases k; simp_all
  show NetworkVerifier.Check.Certificate.signs p.lms e.key e.session ⟨e.key.extract 0 16, (Refines.linkOf p.link d).1,
    (Refines.linkOf p.link d).2, w - e.start, k.digest, k.signature⟩ = true
  rw [← eq]
  exact signs

/-- What the deployed check holds of one window, the clauses the library reads. -/
structure WindowFacts (p : Params) (s : Schedule) (sd : ByteArray) (w : ℕ) (reg : Lean.Json) (x : ExecutionPhase) :
    Prop where
  certificates : ∃ k0 k1 k2, x.certificates = #[k0, k1, k2] ∧ certifiesOn p p.link .ingress w k0 = true ∧
    certifiesOn p p.link .egress w k1 = true ∧ certifiesOn p (p.link ++ "-fails") .egress w k2 = true
  rows : ∃ r0 r1, x.registrations = #[r0, r1] ∧ rowsCheck p s sd w .ingress r0 = .ok () ∧
    rowsCheck p s sd w .egress r1 = .ok ()
  holds : x.registrations.all (holds reg) = true
  answer : ∃ prof pub f, NetworkVerifier.Period.answered s!"window {w}" reg x.answer = .ok (prof, pub) ∧
    factsOf s!"window {w}" reg prof pub = .ok f ∧ f.units = 2 * s.window + 1

variable {c : Commitment} {e : Evidence} {scan : Scan}

theorem windowFacts {pub : Public} {prof : Profile} (hform : p.form = .rows s sd scan)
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
      have z : #[r0, r1].zip #[Direction.ingress, Direction.egress] =
          [(r0, Direction.ingress), (r1, Direction.egress)].toArray := by simp
      rw [z, List.forIn_toArray] at hloop
      cases h0 : rowsCheck p s sd (p.first + i) .ingress r0 with
      | error er => simp [h0, bind, Except.bind] at hloop
      | ok v0 =>
        cases h1 : rowsCheck p s sd (p.first + i) .egress r1 with
        | error er => simp [h0, h1, bind, Except.bind] at hloop
        | ok v1 =>
          exact ⟨⟨k0, k1, k2, hk, hcert⟩, ⟨r0, r1, hr, h0, h1⟩, hhold, ⟨va.1, va.2, vf, hans, hfacts, hunits⟩⟩

/-- **The rows clause.** A rows registration the deployed check accepts for a direction and a window, and which the
window's registration holds, passes the library's `held` under the entry the window picks. -/
theorem held_of_rowsCheck {w : ℕ} {dir : End} (hdir : dir = .ingress ∨ dir = .egress) {r : NetworkVerifier.Period.Rows}
    {reg : Lean.Json} (h : rowsCheck p s sd w (Refines.linkOf p.link dir).2 r = .ok ()) (hh : holds reg r = true) :
    ∃ e, NetworkVerifier.Period.entryAt p w = some e ∧
      _root_.Constructions.Network.held (params commit p s sd) ⟨e.key, e.session, e.start⟩ w reg dir ⟨r.root, r.wiring, r.signature⟩ = true := by
  have hl : (Refines.linkOf p.link dir).1 = p.link := by rcases hdir with rfl | rfl <;> rfl
  unfold rowsCheck at h
  simp only [bind, Except.bind, pure, Except.pure, refuse] at h
  repeat' split at h
  all_goals try cases h
  rename_i _ e he _ _ _ _ _ dom hdom hdomeq _ hd hhead hdig hcert
  refine ⟨e, he, ?_⟩
  have signed := verify_of_certifiesOn (commit := commit) (s := s) (d := dir) he (by rw [hl]; exact hcert)
  have head : (deployed p.lms p.link s commit).head ⟨e.session, dir, w - e.start⟩ sd r.wiring r.root = r.digest := by
    simp only [deployed, hdom, hhead, Except.toOption, Option.getD]
    exact (Properties.Certifier.CheckProofs.ba_beq.mp hdig).symm
  have named : (deployed p.lms p.link s commit).names reg r.root
      ((deployed p.lms p.link s commit).domain ⟨e.session, dir, w - e.start⟩ sd) = true := by
    simp only [hdom, Except.toOption, Option.getD, ← beq_iff_eq.mp hdomeq]
    exact hh
  show ((deployed p.lms p.link s commit).verify e.key ⟨e.session, dir, w - e.start⟩
      ((deployed p.lms p.link s commit).head ⟨e.session, dir, w - e.start⟩ sd r.wiring r.root) r.signature &&
    (deployed p.lms p.link s commit).names reg r.root
      ((deployed p.lms p.link s commit).domain ⟨e.session, dir, w - e.start⟩ sd)) = true
  rw [head, signed, named]
  rfl

theorem answered_digest {what : String} {reg : Lean.Json} {a : Core.Answer} {y : Core.Integrity × Lean.Json}
    (h : NetworkVerifier.Period.answered what reg a = .ok y) : a.digest = (Flock.WindowRecord.digest reg).toOption := by
  unfold NetworkVerifier.Period.answered at h
  split at h
  · cases h
  split at h
  · cases h
  · rename_i hne
    simp at hne
    exact hne.2

/-- **The answer clause.** An answer the deployed check reads as accepted for a registration passes the library's
`answered`, with the units the deployed check reads where the library asks for them. -/
theorem answered_of {what : String} {reg : Lean.Json} {a : Core.Answer} {prof : Core.Integrity} {pub : Lean.Json}
    {f : Facts} (hans : NetworkVerifier.Period.answered what reg a = .ok (prof, pub))
    (hfacts : factsOf what reg prof pub = .ok f) :
    _root_.Constructions.Network.answered reg (some f.units) (answerOf commit p s what reg a) = true ∧
      _root_.Constructions.Network.answered reg none (answerOf commit p s what reg a) = true := by
  have dg := answered_digest hans
  have acc := answered_accept hans
  simp [_root_.Constructions.Network.answered, answerOf, hans, hfacts, dg, acc]

theorem window_of_facts {w : ℕ} {reg : Lean.Json} {x : ExecutionPhase} (F : WindowFacts p s sd w reg x) :
    _root_.Constructions.Network.window (params commit p s sd) w reg (phase commit p s x)
      (answerOf commit p s s!"window {w}" reg x.answer) = true := by
  obtain ⟨k0, k1, k2, hk, c0, c1, c2⟩ := F.certificates
  obtain ⟨r0, r1, hr, h0, h1⟩ := F.rows
  obtain ⟨prof, pub, f, hans, hfacts, hunits⟩ := F.answer
  have hold := F.holds
  rw [hr] at hold
  simp at hold
  obtain ⟨e, he, held0⟩ := held_of_rowsCheck (commit := commit) (dir := .ingress) (.inl rfl) h0 hold.1
  obtain ⟨e', he', held1⟩ := held_of_rowsCheck (commit := commit) (dir := .egress) (.inr rfl) h1 hold.2
  obtain rfl : e' = e := Option.some.inj (he'.symm.trans he)
  have v0 := verify_of_certifiesOn (commit := commit) (s := s) (d := .ingress) he c0
  have v1 := verify_of_certifiesOn (commit := commit) (s := s) (d := .egress) he c1
  have v2 := verify_of_certifiesOn (commit := commit) (s := s) (d := .fails) he c2
  have ans := (answered_of (commit := commit) (p := p) (s := s) hans hfacts).1
  rw [hunits] at ans
  simp only [_root_.Constructions.Network.window, entryAt_params, he, Option.map_some, Option.any_some, phase, hk, hr,
    List.map_cons, List.map_nil, Bool.and_eq_true]
  exact ⟨⟨⟨⟨v0, v1⟩, v2⟩, held0, held1⟩, ans⟩

theorem windows_of_facts : ∀ (regs : List Lean.Json) (xs : List ExecutionPhase) (w : ℕ), regs.length = xs.length →
    (∀ i reg x, regs[i]? = some reg → xs[i]? = some x → WindowFacts p s sd (w + i) reg x) →
      windowsFrom (params commit p s sd) w regs (xs.map (phase commit p s)) (windowAnswers commit p s w regs xs) = true
  | [], [], _, _, _ => rfl
  | [], _ :: _, _, len, _ => by cases len
  | _ :: _, [], _, len, _ => by cases len
  | reg :: regs, x :: xs, w, len, facts => by
    simp only [List.map_cons, windowAnswers, windowsFrom, Bool.and_eq_true]
    refine ⟨window_of_facts (by simpa using facts 0 reg x rfl rfl),
      windows_of_facts regs xs (w + 1) (by simpa using len) fun i r y hr hy => ?_⟩
    have := facts (i + 1) r y (by simpa using hr) (by simpa using hy)
    rwa [show w + (i + 1) = w + 1 + i by omega] at this

theorem audits_of_facts : ∀ (regs : List Lean.Json) (xs : List Core.Answer) (i : ℕ), regs.length = xs.length →
    (∀ j reg x, regs[j]? = some reg → xs[j]? = some x → ∃ f, AuditFacts (i + j) reg x f) →
      _root_.Constructions.Network.audits regs (auditAnswers commit p s i regs xs) = true
  | [], [], _, _, _ => rfl
  | [], _ :: _, _, len, _ => by cases len
  | _ :: _, [], _, len, _ => by cases len
  | reg :: regs, x :: xs, i, len, facts => by
    obtain ⟨f, prof, pub, hans, hfacts⟩ := facts 0 reg x rfl rfl
    simp only [auditAnswers, _root_.Constructions.Network.audits, Bool.and_eq_true]
    refine ⟨(answered_of (commit := commit) (p := p) (s := s) hans hfacts).2,
      audits_of_facts regs xs (i + 1) (by simpa using len) fun j r y hr hy => ?_⟩
    have := facts (j + 1) r y (by simpa using hr) (by simpa using hy)
    rwa [show i + (j + 1) = i + 1 + j by omega] at this

/-- **The deployed period check refines the library's.** Where the deployed check accepts, the library's check accepts
the decoded parameters, declaration, report and answers, under the deployed primitives. -/
theorem refines {pub : Public} {prof : Profile} (hform : p.form = .rows s sd scan)
    (h : periodCheck p c e = .accept pub prof) :
    accepts (params commit p s sd) (declaration commit p s c) (e.windows.toList.map (phase commit p s))
      (answers commit p s c e) = true := by
  obtain ⟨⟨hw, ha, hew, hea⟩, -⟩ := period_accepts_iff.mp ⟨pub, prof, h⟩
  obtain ⟨-, -, -, -, has, -⟩ := check_rows hform h
  simp only [accepts, declaration, answers, params, Bool.and_eq_true, beq_iff_eq, Array.length_toList]
  refine ⟨⟨hw, windows_of_facts _ _ _ (by simp [hew]) fun i reg x hreg hx => ?_⟩,
    audits_of_facts _ _ 0 (by simp [hea]) fun j reg x hreg hx => ?_⟩
  · exact windowFacts hform h (by simpa using hreg) (by simpa using hx)
  · have hreg' : c.audits[j]? = some reg := by simpa using hreg
    have hx' : e.audits[j]? = some x := by simpa using hx
    have lt : j < p.audits.size := by
      have := (Array.getElem?_eq_some_iff.mp hreg').1
      omega
    obtain ⟨f, hf⟩ := findingOf_none (has _ (Array.mem_of_getElem? (auditChecks_getElem?
      (Array.getElem?_eq_getElem lt) hreg' hx')))
    exact ⟨f, by simpa using auditCheck_facts hf⟩

/-! ## The published count -/

/-- A scan's terms in the library: the deployed ones with the counts whose logarithms those are, the sets of incorrect
proof blocks and the jitter patterns. The triple is the scan's facts, its tied audits' free inputs and the entry bits. -/
def termsOf (scan : Scan) (jitter : ℕ) (x : Facts × ℕ × ℕ) : _root_.Constructions.Network.Terms :=
  ⟨scan.free + x.2.1, atMost x.1.units x.1.wrong, x.1.wrong * max scan.ingress scan.egress, jitter ^ scan.steps, x.2.2⟩

theorem rowsTerms_K (facts : Array Facts) (scan : Scan) (scans : Array (Facts × ℕ × ℕ)) (cells : Array ℕ)
    (jitter windows : ℕ) (charged : Array Facts) (start : ℕ) :
    (rowsTerms facts scan scans cells jitter windows charged start).units =
        scans.map (fun x => scan.terms x.1 x.2.1 x.2.2 jitter) ∧
      (rowsTerms facts scan scans cells jitter windows charged start).K = _root_.Constructions.Network.K cells.toList start (scans.toList.map (termsOf scan jitter)) := by
  refine ⟨rfl, ?_⟩
  have sum : ∀ xs : Array ℕ, xs.foldl (· + ·) 0 = xs.toList.sum := fun xs => by
    rw [← Array.foldl_toList, List.sum_eq_foldl]
  simp only [Public.K, rowsTerms, capsTerm, sum, _root_.Constructions.Network.K, _root_.Constructions.Network.capsTerm,
    Array.toList_map, List.map_map]
  rfl

/-- **The `K` an accepted period publishes is the library's**, of the cells' caps, the scan's start where the period is
not the run's first, and one scan's terms for each unit it publishes. -/
theorem published_K {pub : Public} {prof : Profile} (hform : p.form = .rows s sd scan)
    (h : periodCheck p c e = .accept pub prof) :
    ∃ scans : Array (Facts × ℕ × ℕ), pub.units = scans.map (fun x => scan.terms x.1 x.2.1 x.2.2 p.jitter) ∧
      pub.K = _root_.Constructions.Network.K p.cells.toList (if p.first = 0 then 0 else scan.start)
        (scans.toList.map (termsOf scan p.jitter)) := by
  replace h : check p c e = .accept pub prof := h
  unfold check at h
  simp only [hform] at h
  repeat' split at h
  all_goals cases h
  exact ⟨_, rowsTerms_K ((auditChecks p c e).filterMap (·.toOption)) scan _ p.cells p.jitter p.windows
    ((Array.range (auditChecks p c e).size).filterMap (chargedOf p c (auditChecks p c e))) _⟩

end Refines

end Verity.Constructions.Network
