import constructions.Network.Protocol
import Proofs.Constructions.Network.Verifier

/-!
# Network accounting: the deployed period check refines the library's

The library (`experimental/constructions/Network`) states the period check over a `Scheme` of primitives. Here the scheme
is the deployed one (`deployed`: LMS over the certificate message, the cells head's tagged SHA-512, the rows' frame-v3
domain, one-stage's registration digest) and the messages are the deployed check's values, read by `params`,
`declaration`, `report` and `answers`. `refines`: where the deployed check accepts, the library's accepts.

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
def deployed (lms : Lms.Params) (link : String) (s : Schedule) (commit : List (List Bool) → ByteArray) : Scheme where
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

open _root_.Constructions.Network (Entry Declaration Certificate Rows Phase Answer Answers certified held answered
  window windowsFrom audits accepts)

variable (commit : List (List Bool) → ByteArray)

/-! ## The messages as the deployed values -/

/-- The library's parameters of the deployed ones, under the schedule `s` of digest `sd`. -/
def params (p : Params) (s : Schedule) (sd : ByteArray)  : _root_.Constructions.Network.Params (deployed p.lms p.link s commit) :=
  ⟨p.entries.toList.map fun e => ⟨e.key, e.session, e.start⟩, p.first, p.windows, sd, 2 * s.window + 1⟩

def declaration (p : Params) (s : Schedule) (c : Commitment) : Declaration (deployed p.lms p.link s commit) :=
  ⟨c.windows.toList, c.audits.toList⟩

def phase (p : Params) (s : Schedule) (x : ExecutionPhase) : Phase (deployed p.lms p.link s commit) :=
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

end Refines

end Verity.Constructions.Network
