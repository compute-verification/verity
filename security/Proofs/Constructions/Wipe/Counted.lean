import MemoryAttester.WipeCount
import Proofs.Constructions.Network.Span
import Proofs.Constructions.Wipe.Sound

/-!
# The counted wipe

`verity/wipe/counted/v0` (`WipeProtocol.checkCounted`), the form of the wipe that can certify, which only the development
composite `onsite-counted` runs, beside the network attester's count over the wipe's span.

* `counted_accepts_iff`: its accept is an accept of `check`, with a count and a start mark, publishing `certify` at the count.
* `counted_session_or_break`, `counted_span`: what it establishes alone, and beside an accepted span.
* `counted_erasure`, **conditional** on `Model`: what a certified accept means.
* `egress_saturated`, `survivorBound_misses_counted`: why the deployed theorems on the count do not reach it.
* `informative_iff`, `list_says_nothing`, `measured_bound`, `smallest_informative`: what the published number says.
-/

set_option autoImplicit false

namespace Verity.Constructions.Wipe

open MemoryAttester MemoryAttester.Properties
open _root_.Pous (Bits pr)
open _root_.Pous.StreamedWipe (Prover Keeps prfAdvantage wipeDistinguisher)
open Verity.Constructions.Network (Sized spanCount Agrees MarkString Forged)
open scoped ENNReal

/-- The counted wipe, as `onsite-counted` composes it. -/
abbrev counted : _root_.Core.Protocol := WipeProtocol.mkCounted WipeProtocol.COUNTED_ID SCHEMES

variable {p : WipeProtocol.Params} {c : StreamedWipe.Commitment} {e : WipeProtocol.Evidence} {out : WipeProtocol.Public}
  {prof : StreamedWipe.Params × ℤ}

/-- **The counted wipe accepts exactly** what `check` accepts whose evidence gives a count and whose session signs a start mark
of 64 bytes, and publishes `certify` at that count. -/
theorem counted_accepts_iff : counted.check p c e = .accept out prof ↔
    ∃ s n, WipeProtocol.protocol.check p c e = .accept (WipeProtocol.uncounted c.params) (c.params, n) ∧ e.signed = some s ∧
      e.egressMib = some n ∧ s.startMark.size = StreamedWipe.MARK_BYTES ∧
      out = WipeProtocol.certify c.params n ∧ prof = (c.params, n) := by
  change WipeProtocol.checkCounted SCHEMES p c e = _ ↔ _
  unfold WipeProtocol.checkCounted
  constructor
  · intro h
    cases ok : WipeProtocol.check SCHEMES p c e with
    | reject _ => rw [ok] at h; cases h
    | undecided _ => rw [ok] at h; cases h
    | accept o q =>
    obtain ⟨rfl, rfl⟩ := check_out ok
    simp only [ok] at h
    unfold WipeProtocol.named at h
    cases hs : e.signed with
    | none => simp [hs, pure, Except.pure] at h
    | some s =>
    cases hk : e.egressMib with
    | none => simp [hs, hk, pure, Except.pure] at h
    | some k =>
    cases hm : StreamedWipe.endMessage s with
    | error _ => simp [hs, hk, hm, bind, Except.bind] at h
    | ok m =>
    by_cases size : s.startMark.size = StreamedWipe.MARK_BYTES
    swap
    · simp [hs, hk, hm, size, bind, Except.bind, pure, Except.pure] at h
    simp only [hs, hk, hm, size, bind, Except.bind, pure, Except.pure, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte] at h
    obtain ⟨rfl, rfl⟩ := _root_.Core.Outcome.accept.inj h
    refine ⟨s, k, ?_, rfl, rfl, size, rfl, rfl⟩
    rw [show k = e.egress by simp [WipeProtocol.Evidence.egress, hk]]; exact ok
  · rintro ⟨s, n, ok, signed, count, size, rfl, rfl⟩
    obtain ⟨s', hs', ⟨-, -, -, m, hm, -⟩, -⟩ := SecurityProofs.Wipe.accepted_of ok
    obtain rfl : s = s' := Option.some.inj (signed.symm.trans hs')
    simp only [show WipeProtocol.check SCHEMES p c e = _ from ok, WipeProtocol.named, signed, count, StreamedWipe.endMessage, hm,
      size, bind, Except.bind, pure, Except.pure, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte]
    rfl

/-- **What a certified accept publishes**, and when `certify` certifies. -/
theorem certified_iff {w : StreamedWipe.Params} {n : ℤ} : (WipeProtocol.certify w n).certified = true ↔
    (w.k ≠ 0 ∧ w.k ≤ WipeProtocol.MAX_READS) ∧ 0 ≤ n ∧ n < StreamedWipe.EGRESS_MAX_UNITS := by
  unfold WipeProtocol.certify WipeProtocol.gaps
  by_cases h₀ : w.k = 0
  · simp [h₀]
  by_cases h₁ : w.k > WipeProtocol.MAX_READS
  · simp [h₀, h₁]
  by_cases h₂ : n < 0 ∨ n ≥ StreamedWipe.EGRESS_MAX_UNITS
  · have : ¬ (0 ≤ n ∧ n < StreamedWipe.EGRESS_MAX_UNITS) := by omega
    simp [h₀, h₁, h₂, this]
  · have : 0 ≤ n ∧ n < StreamedWipe.EGRESS_MAX_UNITS := by omega
    simp [h₀, h₁, h₂, this]; omega

theorem certified_eq {w : StreamedWipe.Params} {n : ℤ} (h : (WipeProtocol.certify w n).certified = true) :
    WipeProtocol.certify w n = ⟨true, n, WipeProtocol.EPS,
      WipeProtocol.foreignBits w (WipeProtocol.ratio w.k) + n.toNat * WipeProtocol.UNIT_BITS, w.k, WipeProtocol.memoryBits w,
      WipeProtocol.ratio w.k⟩ := by
  have k := (certified_iff.1 h).1.2
  unfold WipeProtocol.certify at h ⊢
  dsimp only at h ⊢
  split at h
  · rename_i g
    rw [ite_eq_left g, WipeProtocol.ratioOf, ite_eq_left k]
  · cases h

/-- **A counted accept establishes the session, or a break** (`session_or_break`). It gives no `Relation`: the composite runs
the wipe as a check of a case, so nothing opens the attester's coins (`Opened`). -/
theorem counted_session_or_break (ok : counted.check p c e = .accept out prof) (dev : SignedWipeParty) :
    ∃ s, e.signed = some s ∧ (Session dev p.trusted c e s ∨ Break dev p.trusted s) := by
  obtain ⟨_, _, ok, -⟩ := counted_accepts_iff.1 ok
  exact session_or_break ok dev

/-! ## Beside the count over its span -/

/-- The wipe's marks, as the code makes them. -/
def marks : WipeMarks := ⟨(·.startMark), StreamedWipe.startMessage, StreamedWipe.endMessage⟩

/-- A session with a message has an end message of 64 bytes. -/
theorem endMessage_ok {s : StreamedWipe.Signed} {m : ByteArray} (h : s.message = .ok m) :
    ∃ l : ByteArray, l.size = 64 ∧ StreamedWipe.endMessage s = .ok l :=
  ⟨_, SecurityProofs.Tree.hash_size _, by unfold StreamedWipe.endMessage; rw [h]; rfl⟩

/-- **The ties** between a wipe `c` signed as `s`, publishing `egressMib`, and the count `n`. The composite's code enforces each
(`Composite.lean`'s `composite_accepts`). -/
structure Tied (c : StreamedWipe.Commitment) (s : StreamedWipe.Signed) (n : SpanCount) (egressMib : ℤ) : Prop where
  startMark : n.startMark = s.startMark
  startMessage : n.startMessage = StreamedWipe.startMessage c
  endMessage : StreamedWipe.endMessage s = .ok n.endMessage
  egress : StreamedWipe.egressUnits n.egressBits = egressMib

/-- **The network attester's device**, as the count's bound takes it: it runs the check's schedule (`Agrees`) and its code's
stamp, sends at most the link's capacity a phase, and marks a message once. -/
structure Counter {κ : Type} (q : NetworkVerifier.Span.Params) (d : MarkDevice κ) (salt : Mark → ByteArray) : Prop where
  agrees : Agrees q d salt
  intact : NetTiming.DeviceIntact d.stamp (NetTiming.markPhase d.phaseBuckets)
  capacity : SentWithinCapacity d
  once : MarksOnce d

/-- **An accepted counted wipe beside an accepted span, tied**: the published egress is the count over the wipe's own span, or
the span shows a collision or a forgery. `wipe_of_span` is stated on the uncounted check, whose published egress is always the
saturated count, so there its bound in bits says nothing; here it is taken at the count. -/
theorem counted_span {κ : Type} {q : NetworkVerifier.Span.Params} {d : MarkDevice κ} {salt : Mark → ByteArray}
    (counter : Counter q d salt) (ok : counted.check p c e = .accept out prof) {s : StreamedWipe.Signed}
    (signed : e.signed = some s)
    (started : ∃ a ∈ d.marks, a.message = StreamedWipe.startMessage c ∧ Flock.Sha512.hash a.certificate = s.startMark)
    {cn : {c // Sized c}} {en : NetworkVerifier.Span.Evidence} {n : SpanCount} {profn : NetworkVerifier.Span.Profile}
    (count : spanCount q cn en = .accept n profn) (tied : Tied c s n out.egressMib) :
    SpanCounted marks d c s n out.egressMib ∨ Collides (MarkString q d salt cn.1) (MarkString q d salt cn.1) ∨
      Forged q d salt cn.1 := by
  obtain ⟨_, _, ok, -⟩ := counted_accepts_iff.1 ok
  refine (Network.wipe_of_span marks counter.agrees ok counter.intact signed started count
    ⟨tied.startMark, tied.startMessage, tied.endMessage, ?_⟩ counter.capacity counter.once).imp_left ?_
  · rw [uncounted_eq]; exact min_le_right _ _
  · rintro ⟨a, ha, b, hb, h₁, h₂, h₃, -⟩
    exact ⟨a, ha, b, hb, h₁, h₂, h₃, SecurityProofs.bits_le_of_units_le tied.egress.le⟩

/-! ## What a certified accept means -/

/-- What the verifier holds of one counted wipe, parsed: the wipe's evidence, and the span's two marks and phases. -/
structure CountedCase where
  evidence : WipeProtocol.Evidence
  marks : {c // Sized c}
  phases : NetworkVerifier.Span.Evidence

/-- **Both checks accept, tied, and the wipe publishes a certified bound of at most `f` foreign bits.** -/
def Certifies (pp : WipeSpec.Params) (session : ByteArray) (q : NetworkVerifier.Span.Params) (x : CountedCase) (f : ℕ) : Prop :=
  ∃ out prof n profn, counted.check ⟨pp.server, session, pp.trusted⟩ (WipeSpec.commitment pp session) x.evidence =
      .accept out prof ∧ spanCount q x.marks x.phases = .accept n profn ∧
    (∀ s, x.evidence.signed = some s → Tied (WipeSpec.commitment pp session) s n out.egressMib) ∧
    out.certified = true ∧ out.foreignBits ≤ f

/-- **No break**: no collision or forgery in the wipe's data or the span's. -/
def Unbroken {κ : Type} (pp : WipeSpec.Params) (q : NetworkVerifier.Span.Params) (dev : SignedWipeParty) (d : MarkDevice κ)
    (salt : Mark → ByteArray) (x : CountedCase) : Prop :=
  (∀ s, x.evidence.signed = some s → ¬ Break dev pp.trusted s) ∧
    ¬ Collides (MarkString q d salt x.marks.1) (MarkString q d salt x.marks.1) ∧ ¬ Forged q d salt x.marks.1

/-- **Everything the bound assumes of the machines**, on the coins `o`: the memory attesters `dev`, the network attester `d` on
the server's link, and the server `P`, which holds `M` bits when the fill ends and has sent out `E`.

* `counter`: the network attester's device.
* `started`: the start mark a session of this wipe signs is the hash of a certificate that network attester gave for the wipe's
  start message. So the two attesters are the ones on this server's wipe. The composite ties the mark to the span's
  certificate, which is not the device's word.
* `uses`: the memory attester uses the coins' key and reads, which are uniform and which the server does not know.
* `onlyWayOut`, **the bridge from the count to the game**: where the span between the session's marks is counted and the
  device sent at most `E` bits in it, the server's answers are `P`'s, a function of its `M` bits, of `E` bits and of the reads
  so far. The count is of bits one link sent; the game's `E` is all the outside holds. It says: nothing of the prior content
  was outside before the wipe; the fill and reads fall between the two marks; the link is the server's only way out, the
  memory attester's own link relaying nothing; every tier is in `M`; and what the link sent, its timing included, is told in
  as many bits as were sent. -/
structure Model {q κ M E : ℕ} {ι : Type} (pp : WipeSpec.Params) (session : ByteArray) (key : Bits κ → ByteArray)
    (sp : NetworkVerifier.Span.Params) (dev : SignedWipeParty) (d : MarkDevice ι) (salt : Mark → ByteArray)
    (P : Prover pp.wipe.labels pp.wipe.k 512 q M E) (o : Coins pp q κ) : Prop where
  counter : Counter sp d salt
  started : ∀ pk ∈ pp.trusted, ∀ r ∈ dev.wipes pk, r.commitment = WipeSpec.commitment pp session →
    r.startMark.size = StreamedWipe.MARK_BYTES → ∃ a ∈ d.marks,
      a.message = StreamedWipe.startMessage (WipeSpec.commitment pp session) ∧ Flock.Sha512.hash a.certificate = r.startMark
  uses : ∀ pk ∈ pp.trusted, ∀ r ∈ dev.wipes pk, r.commitment = WipeSpec.commitment pp session →
    ∃ t, r = runOf pp session key o t
  onlyWayOut : ∀ s t n mib, s.publicKey ∈ pp.trusted → runOf pp session key o t ∈ dev.wipes s.publicKey →
    s.startMark = t.startMark → s.batches = (runOf pp session key o t).recorded.batches →
    SpanCounted marks d (WipeSpec.commitment pp session) s n mib → n.sentBits d ≤ E → (runOf pp session key o t).Plays P o.1.1

/-- **What a certified accept means.** Under `Model` on every coin, the probability that both checks accept, tied, with a
certified bound of at most `foreignBits + E` published and no break, while the server still recovers all `q` bits of its uniform
prior content, is at most `2^-128` plus the labels' PRF advantage, once `q` is at least that bound. So at `E` the published
egress, content past the published `foreign_bits` survives with no more than that probability. It is one wipe's. -/
theorem counted_erasure {pp : WipeSpec.Params} {session : ByteArray} {q κ M E : ℕ} {ι : Type} {key : Bits κ → ByteArray}
    {sp : NetworkVerifier.Span.Params} {dev : Coins pp q κ → SignedWipeParty} {d : Coins pp q κ → MarkDevice ι}
    {salt : Coins pp q κ → Mark → ByteArray} {P : Prover pp.wipe.labels pp.wipe.k 512 q M E}
    (model : ∀ o, Model pp session key sp (dev o) (d o) (salt o) P o) (valid : pp.wipe.check = .ok ())
    (tiers : M = pp.wipe.labels * 512 + WipeProtocol.outsideBits pp.wipe)
    (kept : WipeProtocol.foreignBits pp.wipe (WipeProtocol.ratio pp.wipe.k) + E ≤ q) (x : Coins pp q κ → CountedCase) :
    pr (fun o => (Certifies pp session sp (x o) (WipeProtocol.foreignBits pp.wipe (WipeProtocol.ratio pp.wipe.k) + E) ∧
        Unbroken pp sp (dev o) (d o) (salt o) (x o)) ∧ Keeps P o.1.1 (labels pp key o.2) o.1.2) ≤
      (2⁻¹ : ℝ≥0∞) ^ 128 + prfAdvantage (labels pp key) (wipeDistinguisher P) := by
  refine keeps_le (session := session) valid tiers kept fun o ⟨⟨out, prof, n, profn, ok, count, tied, certified, most⟩,
    unbroken, whole, unforged⟩ => ?_
  have m := model o
  obtain ⟨s, k, -, signed, -, size, rfl, -⟩ := counted_accepts_iff.1 ok
  obtain ⟨s', hs', holds⟩ := counted_session_or_break ok (dev o)
  obtain rfl : s = s' := Option.some.inj (signed.symm.trans hs')
  obtain ⟨-, trusted, -, r, hr, hc, mark, -, -, batches, accepted⟩ := holds.resolve_right (unbroken s signed)
  have started := m.started _ trusted r hr hc (by rw [mark]; exact size)
  rw [mark] at started
  have spanned := ((counted_span m.counter ok signed started count (tied s signed)).resolve_right
    (not_or.2 ⟨whole, unforged⟩))
  obtain ⟨t, rfl⟩ := m.uses _ trusted r hr hc
  refine ⟨t, accepted, m.onlyWayOut s t n _ trusted hr mark.symm batches.symm spanned ?_⟩
  obtain ⟨_, -, _, -, -, -, sent, bits⟩ := spanned
  obtain ⟨-, low, high⟩ := certified_iff.1 certified
  rw [certified_eq certified] at most bits
  have bits := bits high
  have unit : StreamedWipe.EGRESS_UNIT_BITS = (WipeProtocol.UNIT_BITS : ℤ) := by decide
  obtain ⟨j, rfl⟩ := Int.eq_ofNat_of_zero_le low
  rw [unit] at bits
  dsimp only [WipeSpec.commitment, Int.toNat_natCast] at most bits
  have : n.egressBits ≤ j * WipeProtocol.UNIT_BITS := by exact_mod_cast bits
  omega

/-! ## Findings: what the published number says -/

/-- **`check` always publishes the saturated count**, whatever the evidence gives. So in the deployed `wipeCountTied`, which takes
an accept of `check`, the tie of the count to the published egress holds of every count, and its bound in bits, which is for an
egress below the saturated one, says nothing. -/
theorem egress_saturated (ok : WipeProtocol.protocol.check p c e = .accept out prof) :
    out.egressMib = StreamedWipe.EGRESS_MAX_UNITS ∧ ¬ out.egressMib < StreamedWipe.EGRESS_MAX_UNITS ∧
      ∀ b : ℤ, StreamedWipe.egressUnits b ≤ out.egressMib := by
  rw [(check_out ok).1, uncounted_eq]
  exact ⟨rfl, lt_irrefl _, fun _ => min_le_right _ _⟩

/-- **The deployed `WipeSurvivorBound` does not cover the counted wipe**: it is about certified accepts of `check`, and what a
certified counted accept publishes, `check` publishes of nothing, under any schemes. -/
theorem survivorBound_misses_counted (certified : out.certified = true) {schemes : Schemes} {p' : WipeProtocol.Params}
    {c' : StreamedWipe.Commitment} {e' : WipeProtocol.Evidence} {prof' : StreamedWipe.Params × ℤ} :
    WipeProtocol.check schemes p' c' e' ≠ .accept out prof' := by
  intro ok
  rw [(check_out_any ok).1, uncounted_eq] at certified
  cases certified

/-- **When a certified bound says anything**, for a wipe whose tiers hold its fill: exactly when the labels a server can miss
unseen and the egress come to less than the fill. Memory past the fill is on both sides. -/
theorem informative_iff {w : StreamedWipe.Params} {n : ℤ} (fits : WipeProtocol.fillBits w ≤ WipeProtocol.memoryBits w)
    (certified : (WipeProtocol.certify w n).certified = true) :
    (WipeProtocol.certify w n).foreignBits < (WipeProtocol.certify w n).memoryBits ↔
      512 * ((w.labels + WipeProtocol.ratio w.k - 1) / WipeProtocol.ratio w.k - 1) + w.labels + Nat.log2 w.k + 130 +
        n.toNat * WipeProtocol.UNIT_BITS < 512 * w.labels := by
  rw [certified_eq certified]
  simp only [WipeProtocol.foreignBits, WipeProtocol.outsideBits, WipeProtocol.fillBits, StreamedWipe.LABEL_BYTES] at fits ⊢
  omega

/-- **A certified bound can be more than the memory it is of.** Any count of a bit or more costs a whole MiB, so a wipe of a
MiB or less certifies more foreign bits than it has memory, and the check names no gap. -/
theorem short_wipe_says_nothing {w : StreamedWipe.Params} {n : SpanCount} (some_bits : 0 < n.egressBits)
    (small : WipeProtocol.memoryBits w ≤ WipeProtocol.UNIT_BITS)
    (certified : (WipeProtocol.certify w (StreamedWipe.egressUnits n.egressBits)).certified = true) :
    WipeProtocol.memoryBits w < (WipeProtocol.certify w (StreamedWipe.egressUnits n.egressBits)).foreignBits := by
  obtain ⟨-, low, high⟩ := certified_iff.1 certified
  rw [certified_eq certified]
  have bits := SecurityProofs.bits_le_of_units_le (le_refl (StreamedWipe.egressUnits n.egressBits)) high
  obtain ⟨j, hj⟩ := Int.eq_ofNat_of_zero_le low
  rw [hj] at bits ⊢
  have : 0 < j := by
    rcases Nat.eq_zero_or_pos j with rfl | h
    · simp only [Nat.cast_zero, zero_mul] at bits; omega
    · exact h
  have : WipeProtocol.UNIT_BITS ≤ j * WipeProtocol.UNIT_BITS := Nat.le_mul_of_pos_left _ this
  simp only [WipeProtocol.foreignBits, Int.toNat_natCast]
  omega

/-- The shortest span's count under a schedule: both marks in one execution phase, and the tail. -/
def shortest (s : NetworkVerifier.Period.Schedule) : ℕ := (NetworkVerifier.Span.tail s + 1) * NetworkVerifier.Span.capacityBits s

/-- No configuration runs the counted wipe. **At the wipe and the network schedule `tools/verity/configurations/onsite_list.toml`
sets** (lines 51 to 58 and 16 to 27) the shortest span is certified, at 8,390,279 foreign bits of a memory of 2,048. -/
theorem list_says_nothing :
    let w : StreamedWipe.Params := ⟨4, 3, 1, 3000000, #[("gpu", 256)]⟩
    let s : NetworkVerifier.Period.Schedule := {
      bucketMs := 49, cellBytes := 11, delay := 4, egressCells := 5, every := 2, ingressBuckets := 1,
      ingressCells := 5, lanes := 1, queue := 1, slots := 1, window := 2 }
    let x := WipeProtocol.certify w (StreamedWipe.egressUnits (shortest s))
    shortest s = 1760 ∧ x.certified = true ∧ x.foreignBits = 8390279 ∧ x.memoryBits = 2048 := by
  decide +kernel

/-- **At the network attester's default schedule** (`defaultSchedule`, phases of a minute) the shortest span, three phases,
costs 36 MiB. The measured wipe of 1 GiB then certifies 676,680,845 of 8,589,934,592 bits, about 8%, and an H200's 141 GiB at
2,906 reads 39,370,025,101 of 1,211,180,777,472, about 3%. -/
theorem measured_bound :
    let s := NetworkVerifier.Period.defaultSchedule
    let x := WipeProtocol.certify measuredParams (StreamedWipe.egressUnits (shortest s))
    let y := WipeProtocol.certify ⟨2365587456, 2906, 1, 20000000, #[("gpu-hbm", 151397597184)]⟩
      (StreamedWipe.egressUnits (shortest s))
    shortest s = 294912000 ∧ x.certified = true ∧ x.foreignBits = 676680845 ∧ x.memoryBits = 8589934592 ∧
      y.certified = true ∧ y.foreignBits = 39370025101 ∧ y.memoryBits = 1211180777472 := by
  decide +kernel

/-- **The smallest wipe a certified bound says anything of**, at that schedule's shortest span and the measured 2,152 reads:
616,725 labels, 39,470,400 bytes. -/
theorem smallest_informative {w : StreamedWipe.Params} (reads : w.k = 2152)
    (fits : WipeProtocol.fillBits w ≤ WipeProtocol.memoryBits w) :
    let x := WipeProtocol.certify w (StreamedWipe.egressUnits (shortest NetworkVerifier.Period.defaultSchedule))
    (x.foreignBits < x.memoryBits → 616725 ≤ w.labels) ∧ (w.labels = 616725 → x.foreignBits < x.memoryBits) := by
  have units : StreamedWipe.egressUnits (shortest NetworkVerifier.Period.defaultSchedule) = 36 := by decide +kernel
  have ratio : WipeProtocol.ratio 2152 = 24 := by decide +kernel
  have log : Nat.log2 2152 = 11 := by decide +kernel
  have certified : (WipeProtocol.certify w 36).certified = true :=
    certified_iff.2 ⟨⟨by omega, by rw [reads]; decide⟩, by decide, by decide⟩
  intro x
  simp only [x, units, informative_iff fits certified, reads, ratio, log, WipeProtocol.UNIT_BITS, show (36 : ℤ).toNat = 36 from rfl]
  constructor <;> intro h <;> omega

end Verity.Constructions.Wipe
