import NetworkVerifier.Span
import Proofs.Constructions.Network.Sound
import Proofs.Properties.Pous.WipeCount

/-!
# Network accounting: the span check

`spanCheck` (`network-span`, `verity/certifier/span/v0`): its accept (`span_accepts_iff`), and what the counted wipe takes
from it (`span_countRan`, `wipe_of_span`). It reads certificates and no frame or record head.
-/

set_option autoImplicit false

namespace Verity.Constructions.Network

open NetworkVerifier (Direction certificateMessage)
open NetworkVerifier.Check (Certificate)
open NetworkVerifier.Period (Rows rowsDomain headDigest rowsFormat rowSchema outBits)
open NetworkVerifier.Span (Mark Phase Count marksLink failsLink markDigest tail capacityBits phaseCheck phasesCheck)
open Properties.Certifier hiding Decodes recordsOf

/-- The span check, as deployed. -/
def spanCheck := NetworkVerifier.Span.protocol.check

/-- One of the link's two egress records as a unit of the records check, over `W` execution phases: the responses' on the
link, or the fails' on its fails link name. -/
def strand (p : NetworkVerifier.Span.Params) (W : ℕ) (fails : Bool) : NetworkVerifier.Check.Params :=
  unitOf #[if fails then failsLink p.link else p.link] #[] W (NetworkVerifier.RowsAudit.gridOf p.schedule fails) p.lms p.key
    p.session

variable {p : NetworkVerifier.Span.Params} {c : NetworkVerifier.Span.Commitment} {e : NetworkVerifier.Span.Evidence}

/-- An authentic egress certificate of link name `l` at execution phase `w`. -/
def CertAt (p : NetworkVerifier.Span.Params) (l : String) (w : ℕ) (c : Certificate) : Prop :=
  c.direction = .egress ∧ c.link = l ∧ c.window = w ∧ Authentic (strand p 0 false) c

/-- A mark opens and is the link's. -/
def MarkHeld (p : NetworkVerifier.Span.Params) (m : Mark) : Prop :=
  m.certificate.link = marksLink p.link ∧ m.certificate.direction = .egress ∧
    m.certificate.digest = markDigest m.salt m.mark ∧ Authentic (strand p 0 false) m.certificate

theorem refusal_none {m : Mark} : m.refusal p = none ↔ MarkHeld p m := by
  have hs := signs_iff (q := strand p 0 false) (c := m.certificate)
  change m.certificate.signs p.lms p.key p.session = true ↔ _ at hs
  unfold NetworkVerifier.Span.Mark.refusal MarkHeld
  rw [← hs]
  have hk : m.certificate.signs p.lms p.key p.session = true → m.certificate.keyId = p.key.extract 0 16 := fun h =>
    (hs.mp h).1
  simp only [bne, Bool.not_eq_true', ← Bool.not_eq_true, beq_iff_eq]
  split_ifs <;> simp_all

/-- The signed head of the execution phase's egress cells is the link's, under the schedule. -/
def HeadHeld (p : NetworkVerifier.Span.Params) (w : ℕ) (r : Rows) : Prop :=
  r.parameters = Flock.hexOf p.scheduleDigest ∧
  (r.format = rowsFormat ∧ r.value = s!"{p.link}/{Direction.egress.value}/{w}" ∧ r.link = p.link ∧
    r.direction = Direction.egress.value ∧ r.window = w) ∧
  (r.cellBytes = p.schedule.cellBytes ∧ r.rows = p.schedule.window ∧
    r.words = p.schedule.allocation * p.schedule.cellBytes / 2 ∧ r.wordBits = outBits ∧ r.rowSchema = rowSchema ∧
    r.layout.buckets = p.schedule.window ∧ r.layout.slots = p.schedule.allocation ∧
    r.layout.connectionSlots = p.schedule.slots ∧ r.layout.firstBucket = w * p.schedule.window) ∧
  ∃ dom, rowsDomain p.schedule p.scheduleDigest p.session p.link .egress w = .ok dom ∧ r.domain = Flock.hexOf dom ∧
    headDigest p.link .egress w p.scheduleDigest p.schedule r.wiring dom r.root = .ok r.digest ∧
    Authentic (strand p 0 false) ⟨r.key, p.link, .egress, w, r.digest, r.signature⟩

/-- **An execution phase is certified under the schedule**: its responses' and fails' certificates, and its cells' head. -/
def PhaseHeld (p : NetworkVerifier.Span.Params) (w : ℕ) (x : Phase) : Prop :=
  (∃ a b, x.certificates = #[a, b] ∧ CertAt p p.link w a ∧ CertAt p (failsLink p.link) w b) ∧ HeadHeld p w x.registration

theorem phaseCheck_iff {w : ℕ} {x : Phase} : phaseCheck p w x = .ok () ↔ PhaseHeld p w x := by
  have hs := fun c => signs_iff (q := strand p 0 false) (c := c)
  change ∀ c : Certificate, c.signs p.lms p.key p.session = true ↔ _ at hs
  unfold phaseCheck PhaseHeld HeadHeld CertAt
  simp only [← hs]
  by_cases hsz : x.certificates.size = 2
  · obtain ⟨a, b, hab⟩ : ∃ a b, x.certificates = #[a, b] := by
      match hx : x.certificates, hsz with
      | ⟨[a, b]⟩, _ => exact ⟨a, b, rfl⟩
    simp only [hab, NetworkVerifier.Span.records]
    simp [bind, Except.bind, pure, Except.pure, throw, throwThe, MonadExceptOf.throw]
    constructor
    · intro h
      repeat' split at h
      all_goals first | (cases h; done) | skip
      all_goals simp_all
      all_goals (split_ifs at *; simp_all)
    · rintro ⟨⟨⟨h1, h2, h3, h4⟩, h5, h6, h7, h8⟩, h9, ⟨g1, g2, g3, g4, g5⟩, ⟨k1, k2, k3, k4, k5, k6, k7, k8, k9⟩, dom, m1, m2, m3, m4⟩
      simp only [h1, h2, h3, h4, h5, h6, h7, h8, ↓reduceIte, h9, g1, g2, g3, g4, g5, k1, k2, k3, k4, k5, k6, k7, k8, k9,
        and_self, m1, m2, m3, m4]
  · refine ⟨fun h => ?_, fun ⟨⟨a, b, h, _⟩, _⟩ => absurd (by rw [h]; rfl) hsz⟩
    simp only [NetworkVerifier.Span.records, List.size_toArray, List.length_cons, List.length_nil] at h
    rw [ite_eq_right (by simpa using hsz)] at h
    cases h

theorem phasesCheck_iff {first last : ℕ} (hle : first ≤ last) : phasesCheck p first last e = .ok () ↔
    e.size = last - first + 1 ∧ ∀ i (hi : i < e.size), e[i].phase = first + i ∧ PhaseHeld p (first + i) e[i] := by
  unfold phasesCheck
  simp only [bind, Except.bind, pure, Except.pure, throw, throwThe, MonadExceptOf.throw]
  rw [← Array.forIn_toList]
  have step : ∀ x : Phase × ℕ, (if (decide (first ≤ x.1.phase) && decide (x.1.phase ≤ last)) = true then
      if x.1.phase < first + x.2 then Except.error "an execution phase is shown twice"
      else if x.1.phase > first + x.2 then Except.error NetworkVerifier.Span.missing
      else match phaseCheck p (first + x.2) x.1 with
        | Except.error why => Except.error (toString "an execution phase shown: " ++ toString why)
        | Except.ok PUnit.unit => Except.ok (ForInStep.yield PUnit.unit)
      else Except.error "an execution phase shown is outside the span and its tail") = Except.ok (ForInStep.yield PUnit.unit) ↔
      x.1.phase ≤ last ∧ x.1.phase = first + x.2 ∧ PhaseHeld p (first + x.2) x.1 := by
    intro x
    rw [← phaseCheck_iff]
    simp only [Bool.and_eq_true, decide_eq_true_eq]
    split_ifs with h1 h2 h3
    · simp; omega
    · simp; omega
    · cases h : phaseCheck p (first + x.2) x.1 <;> simp; omega
    · simp; omega
  constructor
  · intro h
    split at h
    · cases h
    rename_i hloop
    split at h
    · cases h
    rename_i hsz
    have hall := (forIn_iff (fun a x h => by
      repeat' split at h
      all_goals cases h
      rfl)).mp hloop
    have each : ∀ i (hi : i < e.size), e[i].phase ≤ last ∧ e[i].phase = first + i ∧ PhaseHeld p (first + i) e[i] := fun i hi =>
      (step (e[i], i)).mp (hall _ (Array.mem_toList_iff.mpr
        (Array.mk_mem_zipIdx_iff_getElem?.mpr (Array.getElem?_eq_getElem hi))))
    refine ⟨?_, fun i hi => (each i hi).2⟩
    by_contra hne
    have := each (e.size - 1) (by omega)
    omega
  · rintro ⟨hsz, h⟩
    have hloop := (forIn_iff (u := PUnit.unit) (l := (Array.zipIdx e).toList) (fun a x h => by
      repeat' split at h
      all_goals cases h
      rfl)).mpr fun x hx => (step x).mpr (by
        obtain ⟨y, i⟩ := x
        have hx := Array.mk_mem_zipIdx_iff_getElem?.mp (Array.mem_toList_iff.mp hx)
        obtain ⟨hi, rfl⟩ := Array.getElem?_eq_some_iff.mp hx
        exact ⟨by have := (h i hi).1; dsimp only; omega, h i hi⟩)
    split
    · rename_i h; cases h.symm.trans hloop
    · exact ite_eq_right (by omega)

/-- **What an accepted span is**: two marks of the link, in order, and every execution phase from the start mark's to the
end mark's plus the tail, each shown once and certified. -/
structure SpanHeld (p : NetworkVerifier.Span.Params) (c : NetworkVerifier.Span.Commitment) (e : NetworkVerifier.Span.Evidence) :
    Prop where
  start : MarkHeld p c.startMark
  stop : MarkHeld p c.endMark
  order : c.startMark.certificate.window ≤ c.endMark.certificate.window
  size : e.size = c.endMark.certificate.window + tail p.schedule - c.startMark.certificate.window + 1
  phases : ∀ i (hi : i < e.size), e[i].phase = c.startMark.certificate.window + i ∧
    PhaseHeld p (c.startMark.certificate.window + i) e[i]

theorem SpanHeld.marks (h : SpanHeld p c e) : ∀ x ∈ [c.startMark, c.endMark], MarkHeld p x :=
  List.forall_mem_cons.2 ⟨h.start, List.forall_mem_singleton.2 h.stop⟩

/-- What the check publishes of a span, a function of the marks' phases and the schedule alone. -/
def countOf (p : NetworkVerifier.Span.Params) (c : NetworkVerifier.Span.Commitment) : Count :=
  let (first, last) := (c.startMark.certificate.window, c.endMark.certificate.window)
  ⟨first, last, tail p.schedule, last + tail p.schedule - first + 1, capacityBits p.schedule⟩

/-- **The span check accepts exactly the spans held, and publishes their count.** -/
theorem span_accepts_iff {n : Count} : (∃ prof, spanCheck p c e = .accept n prof) ↔ SpanHeld p c e ∧ n = countOf p c := by
  change (∃ prof, NetworkVerifier.Span.check p c e = .accept n prof) ↔ _
  unfold NetworkVerifier.Span.check
  cases h1 : c.startMark.refusal p with
  | some _ =>
    refine iff_of_false (by simp) ?_
    rintro ⟨h, -⟩; have := refusal_none.mpr h.start; rw [h1] at this; cases this
  | none =>
  cases h2 : c.endMark.refusal p with
  | some _ =>
    refine iff_of_false (by simp) ?_
    rintro ⟨h, -⟩; have := refusal_none.mpr h.stop; rw [h2] at this; cases this
  | none =>
  dsimp only
  split
  · refine iff_of_false (by simp) ?_; rintro ⟨h, -⟩; have := h.order; omega
  rename_i hle
  have key := phasesCheck_iff (p := p) (e := e) (show c.startMark.certificate.window ≤
    c.endMark.certificate.window + tail p.schedule by omega)
  cases h3 : phasesCheck p c.startMark.certificate.window (c.endMark.certificate.window + tail p.schedule) e with
  | error _ =>
    refine iff_of_false (by simp) ?_
    rintro ⟨h, -⟩; have := key.mpr ⟨h.size, h.phases⟩; rw [h3] at this; cases this
  | ok _ =>
    obtain ⟨hs, hp⟩ := key.mp h3
    simp only [Core.Outcome.accept.injEq, exists_and_left, exists_eq', and_true]
    exact ⟨fun h => ⟨⟨refusal_none.mp h1, refusal_none.mp h2, by omega, hs, hp⟩, h.symm⟩, fun h => h.2.symm⟩

/-- **What is published reads no certificate of a phase and no row head**: two accepted spans whose marks name the same phases
publish one count. -/
theorem count_marks_only {c' : NetworkVerifier.Span.Commitment} {e' : NetworkVerifier.Span.Evidence} {n n' : Count}
    {prof prof' : NetworkVerifier.Span.Profile} (h : spanCheck p c e = .accept n prof) (h' : spanCheck p c' e' = .accept n' prof')
    (start : c.startMark.certificate.window = c'.startMark.certificate.window)
    (stop : c.endMark.certificate.window = c'.endMark.certificate.window) : n = n' := by
  rw [(span_accepts_iff.mp ⟨prof, h⟩).2, (span_accepts_iff.mp ⟨prof', h'⟩).2]
  simp only [countOf, start, stop]

/-! ## The marks: what the wipe's theorem asks of a count -/

open MemoryAttester.Properties (MarkDevice SpanCount CountRan)

/-- A commitment as `commitmentOf` reads one: each mark's salt and message are 64 bytes, and its certificate's link name fits
the certificate's two-byte length. -/
def Sized (c : NetworkVerifier.Span.Commitment) : Prop :=
  ∀ m ∈ [c.startMark, c.endMark], m.salt.size = 64 ∧ m.mark.size = 64 ∧ m.certificate.link.toUTF8.size < 2 ^ 16

/-! What the reader's steps give, down to `sized_of_commitmentOf`. -/

theorem marks_size (l : String) : (marksLink l).toUTF8.size = l.toUTF8.size + 6 := by
  simp [marksLink, String.toUTF8, String.toByteArray_append]; rfl

theorem fails_size (l : String) : (failsLink l).toUTF8.size = l.toUTF8.size + 6 := by
  simp [failsLink, String.toUTF8, String.toByteArray_append]; rfl

theorem run_bind {α β : Type} {m : Flock.Reader.M α} {f : α → Flock.Reader.M β} {s s' : Flock.Reader} {b : β} (h : (m >>= f) s = .ok (b, s')) :
    ∃ a t, m s = .ok (a, t) ∧ f a t = .ok (b, s') := by
  change (m s >>= fun x => f x.1 x.2) = _ at h
  cases hm : m s with
  | error _ => rw [hm] at h; cases h
  | ok x => rw [hm] at h; exact ⟨x.1, x.2, rfl, h⟩

theorem bytes_size {n : ℕ} {s s' : Flock.Reader} {b : ByteArray} (h : Flock.Reader.bytes n s = .ok (b, s')) : b.size = n := by
  obtain ⟨_, t, h1, h⟩ := run_bind h
  obtain ⟨r, t', h2, h⟩ := run_bind h
  obtain ⟨_, t'', h3, h⟩ := run_bind h
  cases h2; cases h3; cases h
  obtain ⟨r, t', h4, h1⟩ := run_bind h1
  cases h4
  split at h1
  · cases h1
  · cases h1
    rw [ByteArray.size_extract]
    omega

theorem be_lt {n : ℕ} {s s' : Flock.Reader} {v : ℕ} (h : NetworkVerifier.Span.Read.be n s = .ok (v, s')) : v < 256 ^ n := by
  obtain ⟨b, t, h1, h⟩ := run_bind h
  cases h
  rw [← bytes_size h1, Properties.NetworkRecords.Bytes.foldl_eq]
  have : ∀ (l : List UInt8) (a : ℕ), l.foldl (fun a x => a * 256 + x.toNat) a < (a + 1) * 256 ^ l.length := by
    intro l
    induction l with
    | nil => intro a; simp
    | cons x l ih =>
      intro a
      refine (ih _).trans_le ?_
      rw [List.length_cons, pow_succ', ← mul_assoc]
      exact Nat.mul_le_mul_right _ (by have := x.toNat_lt; dsimp only; omega)
  simpa using this b.data.toList 0

theorem mark_sized {s s' : Flock.Reader} {m : Mark} (h : NetworkVerifier.Span.Read.mark s = .ok (m, s')) :
    m.salt.size = 64 ∧ m.mark.size = 64 ∧ m.certificate.link.toUTF8.size < 2 ^ 16 := by
  obtain ⟨_, _, -, h⟩ := run_bind h
  obtain ⟨cb, _, -, h⟩ := run_bind h
  obtain ⟨c, _, hc, h⟩ := run_bind h
  obtain ⟨salt, _, hs, h⟩ := run_bind h
  obtain ⟨mk, _, hm, h⟩ := run_bind h
  cases h
  refine ⟨bytes_size hs, bytes_size hm, ?_⟩
  cases hr : NetworkVerifier.Span.Read.certificateOfBytes cb with
  | error _ => rw [hr] at hc; cases hc
  | ok c' =>
    rw [hr] at hc; cases hc
    unfold NetworkVerifier.Span.Read.certificateOfBytes at hr
    cases hq : NetworkVerifier.Span.Read.certificate.run ⟨cb, 0⟩ with
    | error _ => rw [hq] at hr; cases hr
    | ok x =>
      rw [hq] at hr
      obtain ⟨c'', r⟩ := x
      have hcc : c'' = c := by
        simp only [bind, Except.bind] at hr
        split at hr
        · cases hr
        · exact Except.ok.inj hr
      subst hcc
      obtain ⟨_, _, -, h⟩ := run_bind (show NetworkVerifier.Span.Read.certificate _ = .ok (c'', r) from hq)
      obtain ⟨_, _, -, h⟩ := run_bind h
      obtain ⟨k, _, hk, h⟩ := run_bind h
      obtain ⟨name, _, hn, h⟩ := run_bind h
      iterate 5 obtain ⟨_, _, -, h⟩ := run_bind h
      cases hu : String.fromUTF8? name with
      | none => rw [hu] at h; cases h
      | some l =>
        rw [hu] at h
        cases h
        have hl : l.toUTF8 = name := by
          unfold String.fromUTF8? at hu
          split at hu
          · cases hu; rfl
          · cases hu
        dsimp only
        rw [hl, bytes_size hn]
        exact be_lt hk

/-- **Every commitment the check decodes is `Sized`.** -/
theorem sized_of_commitmentOf {b : ByteArray} (h : NetworkVerifier.Span.commitmentOf b = .ok c) : Sized c := by
  unfold NetworkVerifier.Span.commitmentOf at h
  obtain ⟨⟨⟨s, t⟩, r⟩, hr, h⟩ := Properties.Certifier.CheckProofs.bind_ok h
  dsimp only at h
  split at h
  · cases h
  cases h
  obtain ⟨_, _, h1, hr⟩ := run_bind hr
  obtain ⟨_, _, h2, hr⟩ := run_bind hr
  cases hr
  exact List.forall_mem_cons.2 ⟨mark_sized h1, List.forall_mem_singleton.2 (mark_sized h2)⟩

/-- **A link whose marks name is too long for a certificate has no accepted span**: `paramsOf` admits a link name of up to
65,535 bytes, and `-marks` adds six. -/
theorem long_link_refused {b : ByteArray} (h : NetworkVerifier.Span.commitmentOf b = .ok c)
    (long : 2 ^ 16 ≤ p.link.toUTF8.size + 6) : ¬ ∃ n prof, spanCheck p c e = .accept n prof := by
  rintro ⟨n, prof, ok⟩
  have held := (span_accepts_iff.mp ⟨prof, ok⟩).1.start
  have := (sized_of_commitmentOf h c.startMark List.mem_cons_self).2.2
  rw [held.1, marks_size] at this
  omega

/-- The span check with its accept read as the span the deployed `WipeCountTied` names: the check's count, with what
`Span.named` reads off the marks. -/
def spanCount (p : NetworkVerifier.Span.Params) (c : {c // Sized c}) (e : NetworkVerifier.Span.Evidence) :
    Core.Outcome SpanCount NetworkVerifier.Span.Profile :=
  match spanCheck p c.1 e with
  | .accept n prof =>
    let k := NetworkVerifier.Span.named p c.1
    .accept ⟨k.startMark, k.startMessage, k.endMessage, n.startPhase, n.endPhase, n.tail, n.capacityBits⟩ prof
  | .reject why => .reject why
  | .undecided why => .undecided why

/-- The attester `d` runs under the check's parameters, and its marks' salts are `salt`, each 64 bytes over a 64-byte message. -/
structure Agrees {κ : Type} (p : NetworkVerifier.Span.Params) (d : MarkDevice κ) (salt : MemoryAttester.Properties.Mark → ByteArray) :
    Prop where
  schedule : d.schedule.D = p.schedule.delay ∧ d.schedule.r = p.schedule.slots ∧ d.cellCap = p.schedule.egressCells ∧
    d.phaseBuckets = p.schedule.window
  capacity : d.capacityBits = capacityBits p.schedule
  sizes : ∀ a ∈ d.marks, (salt a).size = 64 ∧ a.message.size = 64

/-- `m` is the message the attester signed for its mark `a`. -/
def MarkMessage {κ : Type} (p : NetworkVerifier.Span.Params) (d : MarkDevice κ) (salt : MemoryAttester.Properties.Mark → ByteArray)
    (a : MemoryAttester.Properties.Mark) (m : ByteArray) : Prop :=
  certificateMessage (p.key.extract 0 16) p.session (marksLink p.link) .egress (d.stamp a.bucket)
    (markDigest (salt a) a.message) = .ok m

/-- **A forgery the span shows**: one of its marks verifies on a message the attester signed for no mark. -/
def Forged {κ : Type} (p : NetworkVerifier.Span.Params) (d : MarkDevice κ) (salt : MemoryAttester.Properties.Mark → ByteArray)
    (c : NetworkVerifier.Span.Commitment) : Prop :=
  ∃ x ∈ [c.startMark, c.endMark], ∃ m, certificateMessage x.certificate.keyId p.session x.certificate.link
    x.certificate.direction x.certificate.window x.certificate.digest = .ok m ∧
    LmsVerifies (strand p 0 false) m x.certificate.signature ∧ ∀ a ∈ d.marks, ¬ MarkMessage p d salt a m

/-- Marks the attester made, each over that message, under that salt and at that phase, are no forgery. -/
theorem not_forged {κ : Type} {d : MarkDevice κ} {salt : MemoryAttester.Properties.Mark → ByteArray} (held : SpanHeld p c e)
    (made : ∀ x ∈ [c.startMark, c.endMark], ∃ a ∈ d.marks,
      a.message = x.mark ∧ salt a = x.salt ∧ d.stamp a.bucket = x.certificate.window) : ¬ Forged p d salt c := by
  rintro ⟨x, hx, m, hm, -, none⟩
  obtain ⟨hl, hd, hg, hk, -⟩ := held.marks x hx
  obtain ⟨a, ha, e₁, e₂, e₃⟩ := made x hx
  refine none a ha ?_
  rw [hk, hl, hd, hg] at hm
  rw [MarkMessage, e₁, e₂, e₃]
  exact hm

/-- The strings the span's marks and the attester's hash. -/
def MarkString {κ : Type} (p : NetworkVerifier.Span.Params) (d : MarkDevice κ) (salt : MemoryAttester.Properties.Mark → ByteArray)
    (c : NetworkVerifier.Span.Commitment) (x : ByteArray) : Prop :=
  (∃ y ∈ [c.startMark, c.endMark], x = NetworkVerifier.Span.markInput y.salt y.mark ∨
    NetworkVerifier.messageInput y.certificate.keyId p.session y.certificate.link y.certificate.direction
      y.certificate.window y.certificate.digest = .ok x) ∨
  ∃ a ∈ d.marks, x = NetworkVerifier.Span.markInput (salt a) a.message ∨
    NetworkVerifier.messageInput (p.key.extract 0 16) p.session (marksLink p.link) .egress (d.stamp a.bucket)
      (markDigest (salt a) a.message) = .ok x

theorem markInput_inj {s s' m m' : ByteArray} (h : s.size = s'.size)
    (e : NetworkVerifier.Span.markInput s m = NetworkVerifier.Span.markInput s' m') : m = m' := by
  have e := congrArg (·.data.toList) e
  simp only [NetworkVerifier.Span.markInput, ByteArray.data_append, Array.toList_append, List.append_assoc,
    List.append_cancel_left_eq] at e
  exact ByteArray.ext (Array.toList_inj.mp (List.append_inj e (by simpa using h)).2)

/-- A held mark is one the attester made, over that message, at the phase it stamped, or the span shows a forgery or a
collision. -/
theorem mark_made {κ : Type} {d : MarkDevice κ} {salt : MemoryAttester.Properties.Mark → ByteArray} (agree : Agrees p d salt)
    (sized : Sized c) {x : Mark} (hx : x ∈ [c.startMark, c.endMark]) (held : MarkHeld p x) :
    (∃ a ∈ d.marks, a.message = x.mark ∧ x.certificate.window = d.stamp a.bucket) ∨
      Collides (MarkString p d salt c) (MarkString p d salt c) ∨ Forged p d salt c := by
  obtain ⟨hl, hd, hdg, hk, m, hm, hs⟩ := held
  by_cases hf : Forged p d salt c
  · exact .inr (.inr hf)
  by_cases hc : Collides (MarkString p d salt c) (MarkString p d salt c)
  · exact .inr (.inl hc)
  have cf := collisionFree hc
  obtain ⟨a, ha, ham⟩ : ∃ a ∈ d.marks, MarkMessage p d salt a m := by
    by_contra hn
    push Not at hn
    exact hf ⟨x, hx, m, hm, hs, hn⟩
  obtain ⟨y, hy, rfl⟩ := certificateMessage_ok hm
  obtain ⟨y', hy', hyy⟩ := certificateMessage_ok ham
  obtain rfl := cf _ _ (.inl ⟨x, hx, .inr hy⟩) (.inr ⟨a, ha, .inr hy'⟩) hyy
  obtain ⟨-, -, -, -, hw, hdd⟩ := Bytes.messageInput_inj hy hy' (sized x hx).2.2 (hl ▸ (sized x hx).2.2)
  rw [hdg] at hdd
  have := cf _ _ (.inl ⟨x, hx, .inl rfl⟩) (.inr ⟨a, ha, .inl rfl⟩) hdd
  exact .inl ⟨a, ha, (markInput_inj ((sized x hx).1.trans (agree.sizes a ha).1.symm) this).symm, by exact_mod_cast hw⟩

/-- **`CountRan`, for the deployed count.** The deployed wipe theorem takes this as an antecedent "until the count's check is
in the tree". Its break is an explicit collision or an explicit forgery. -/
theorem span_countRan {κ : Type} {d : MarkDevice κ} {salt : MemoryAttester.Properties.Mark → ByteArray} (agree : Agrees p d salt) :
    CountRan spanCount p (fun c _ => Collides (MarkString p d salt c.1) (MarkString p d salt c.1) ∨ Forged p d salt c.1) d := by
  intro ⟨c, sized⟩ e n prof h
  unfold spanCount at h
  split at h <;> [skip; cases h; cases h]
  rename_i k prof' hk
  obtain ⟨held, rfl⟩ := span_accepts_iff.mp ⟨prof', hk⟩
  obtain ⟨rfl, -⟩ := Core.Outcome.accept.inj h
  rcases mark_made agree sized (List.mem_cons_self) held.start with ⟨a, ha, ham, haw⟩ | hbr
  · rcases mark_made agree sized (.tail _ List.mem_cons_self) held.stop with ⟨b, hb, hbm, hbw⟩ | hbr
    · obtain ⟨hD, hr, hE, hT⟩ := agree.schedule
      exact .inl ⟨a, b, ha, hb, ham, hbm, haw, hbw, by rw [hD, hr, hE, hT]; rfl, agree.capacity.symm⟩
    · exact .inr hbr
  · exact .inr hbr

/-- **`SpanCovers`**, the other antecedent: every cell sent from the start mark on, out of what was read by the end mark, is
in the span's phases. -/
theorem spanCovers : NetTiming.Guarantees.SpanCovers := by
  intro κ s E T t₀ t₁ k j hE hj hadm hb
  unfold NetTiming.markPhase NetTiming.spanTail
  refine ⟨Nat.div_le_div_right hb, ?_⟩
  rcases Nat.eq_zero_or_pos T with rfl | hT
  · simp
  have hj : j / s.r ≤ (E - 1) / s.r := Nat.div_le_div_right (by omega)
  have h1 := Nat.div_add_mod t₁ T
  have h2 := Nat.mod_lt t₁ hT
  have h3 := Nat.div_add_mod (s.D + (E - 1) / s.r + T - 1) T
  have h4 := Nat.mod_lt (s.D + (E - 1) / s.r + T - 1) hT
  refine Nat.lt_succ_iff.mp (Nat.div_lt_of_lt_mul ?_)
  rw [Nat.mul_succ, Nat.mul_add, NetTiming.CertifierSchedule.bucket]
  omega

open MemoryAttester MemoryAttester.Properties in
/-- **The deployed wipe theorem on the deployed count** (`wipeCountTied`), with two of its four antecedents gone. The two left,
`SentWithinCapacity` and `MarksOnce`, are the attester's. -/
theorem wipe_of_span {κ : Type} (M : WipeMarks) {d : MarkDevice κ} {salt : MemoryAttester.Properties.Mark → ByteArray}
    (agree : Agrees p d salt) {pw : WipeProtocol.Params} {cw : StreamedWipe.Commitment} {ew : WipeProtocol.Evidence}
    {out : WipeProtocol.Public} {prof : StreamedWipe.Params × Int}
    (wipe : WipeProtocol.protocol.check pw cw ew = .accept out prof)
    (stamp : NetTiming.DeviceIntact d.stamp (NetTiming.markPhase d.phaseBuckets)) {s : StreamedWipe.Signed}
    (signed : ew.signed = some s)
    (started : ∃ a ∈ d.marks, a.message = M.startMessage cw ∧ Flock.Sha512.hash a.certificate = M.startMark s)
    {cn : {c // Sized c}} {n : SpanCount} {profn : NetworkVerifier.Span.Profile} (count : spanCount p cn e = .accept n profn)
    (ties : n.startMark = M.startMark s ∧ n.startMessage = M.startMessage cw ∧ M.endMessage s = .ok n.endMessage ∧
      StreamedWipe.egressUnits n.egressBits ≤ out.egressMib)
    (capacity : SentWithinCapacity d) (once : MarksOnce d) :
    SpanCounted M d cw s n out.egressMib ∨ Collides (MarkString p d salt cn.1) (MarkString p d salt cn.1) ∨ Forged p d salt cn.1 :=
  SecurityProofs.wipeCountTied M spanCount p _ d pw cw ew out prof wipe stamp s cn e n profn signed started count ties.1 ties.2.1
    ties.2.2.1 ties.2.2.2 (span_countRan agree) spanCovers capacity once

end Verity.Constructions.Network
