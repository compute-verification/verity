import Proofs.Constructions.Wipe.Complete
import Proofs.Constructions.Wipe.Counted
import Proofs.Constructions.Wipe.SpanRows

/-!
# The counted wipe: its bound's premises hold together with both accepts

* `model_holds`: honest attesters and an honest server meet `Model` on every coin, where the counted wipe and the span over its
own two marks both accept, tied, and certify.
* `memory_unheld`: the check holds a wipe's declared memory to nothing.
* `started_unchecked`: nothing ties the start mark the session signs to the network attester's own certificate.
-/

set_option autoImplicit false

namespace Verity.Constructions.Wipe

open MemoryAttester MemoryAttester.Properties
open _root_.Pous (Bits)
open _root_.Pous.StreamedWipe (Prover)
open NetworkVerifier (Direction)
open NetworkVerifier.Span (Phase markDigest)
open Verity.Constructions.Network (Sized spanCheck spanCount Agrees Forged SpanHeld PhaseHeld MarkHeld Authentic countOf
  span_accepts_iff authentic_exists headDigest_size)
open Verity.Constructions.Network.Runs (sched dig spanParams)

open private check_accepts measured_values measured_size measured_batch from Proofs.Properties.Pous.WipeSigned

/-- What a wipe records does not depend on its start mark. -/
theorem recorded_mark (r : WipeRun) (m : ByteArray) : ({ r with startMark := m } : WipeRun).recorded = r.recorded := rfl

/-- The measured wipe's commitment, declaring the tiers `ts`. -/
def tiered (ts : Array (String × ℕ)) : StreamedWipe.Commitment :=
  ⟨MEASURED_SERVER, MEASURED_SESSION, { measuredParams with tiers := ts }⟩

/-- The measured session, of the tiers `ts` and with the start mark `m`. -/
def markedWipe (ts : Array (String × ℕ)) (m : ByteArray) (digest : ℕ → ByteArray) (pk sig : ByteArray) : StreamedWipe.Signed :=
  { measuredWipe digest pk sig with commitment := tiered ts, startMark := m }

/-- `check` accepts the measured wipe signed with a start mark, whatever count in range the evidence gives beside it. -/
theorem marked_accepts (ts : Array (String × ℕ)) (m : ByteArray) (digest : ℕ → ByteArray) {I seed : ByteArray} {k : Lms.PrivateKey}
    (hk : Lms.key Lms.deployed I seed = .ok k) : ∃ sig, ∀ n : ℤ, 0 ≤ n → n ≤ StreamedWipe.EGRESS_MAX_UNITS →
      WipeProtocol.protocol.check (measuredWipeParams k.publicKey) (tiered ts)
        ⟨some (markedWipe ts m digest k.publicKey sig), some n⟩ =
          .accept (WipeProtocol.uncounted (tiered ts).params) ((tiered ts).params, n) := by
  obtain ⟨-, hIk, -, hIs, -, -, -⟩ := _root_.Properties.CertifierDevice.Proofs.Lms.key_spec hk
  subst hIk
  have hroot : (k.tree[1]!).size = Lms.deployed.N :=
    _root_.Properties.CertifierDevice.Proofs.Lms.node_size hk (by decide) 1 le_rfl (by decide)
  have hpub : k.publicKey.size = 16 + Lms.deployed.N := by
    simp only [Lms.PrivateKey.publicKey, ByteArray.size_append, hIs, hroot]
  have hI : k.publicKey.extract 0 16 = k.I := ByteArray.extract_append_eq_left hIs.symm
  obtain ⟨msg, hm⟩ : ∃ msg, (markedWipe ts m digest k.publicKey .empty).message = .ok msg := by
    obtain ⟨vs, hvs⟩ := measured_values digest
    have hvs' : (markedWipe ts m digest k.publicKey .empty).batches.mapM StreamedWipe.Batch.value = .ok vs := hvs
    unfold StreamedWipe.Signed.message StreamedWipe.message StreamedWipe.recordsRoot
    rw [hvs']
    exact ⟨_, rfl⟩
  obtain ⟨M, hM⟩ : ∃ M, memoryAttesterMessage k.I MEASURED_SESSION msg = .ok M := by
    unfold memoryAttesterMessage
    simp [hIs]
    exact ⟨_, rfl⟩
  obtain ⟨sig, hsig⟩ :=
    _root_.Properties.CertifierDevice.Proofs.Lms.lmsSigns 64 1 20 false Lms.deployed k.I seed k 0 M rfl hk (by decide)
  obtain ⟨hver, hdec⟩ :=
    _root_.Properties.CertifierDevice.Proofs.Lms.lmsCorrect 64 1 20 false Lms.deployed k.I seed k 0 M sig rfl hk hsig
  have hlms : lmsVerify Lms.deployed k.publicKey MEASURED_SESSION msg sig.encode = .ok true := by
    unfold lmsVerify
    simp only [hpub, ne_eq, not_true_eq_false, ↓reduceIte, hdec, hI, hM, hver, bind, Except.bind]
  exact ⟨sig.encode, fun n h₀ h₁ => check_accepts _ _ ⟨some (markedWipe ts m digest k.publicKey sig.encode), some n⟩
    (markedWipe ts m digest k.publicKey sig.encode) rfl rfl rfl h₀ h₁
    ⟨Lms.deployed, rfl, List.mem_singleton.2 rfl, msg, hm, hlms⟩ rfl rfl rfl (measured_size digest k.publicKey .empty)
    (measured_batch digest k.publicKey .empty)⟩

/-- **The wipe's size is no parameter of the verifier's**: under one server, session and key, two counted wipes are accepted and
certified that declare different memory. The attester signed both; the check compares neither with what the auditor asked for. -/
theorem memory_unheld : ∃ p c c' e e' out out' prof prof', counted.check p c e = .accept out prof ∧
    counted.check p c' e' = .accept out' prof' ∧ out.certified = true ∧ out'.certified = true ∧
    out.memoryBits ≠ out'.memoryBits := by
  obtain ⟨k, -, I, hk⟩ := SecurityProofs.Wipe.honest_keygen
  let m := Flock.Sha512.hash .empty
  have hm : m.size = 64 := SecurityProofs.Tree.hash_size _
  obtain ⟨σ, a⟩ := marked_accepts #[("host-dram", 2 ^ 30)] m (fun _ => .empty) hk
  obtain ⟨σ', a'⟩ := marked_accepts #[("host-dram", 2 ^ 31)] m (fun _ => .empty) hk
  exact ⟨_, _, _, _, _, _, _, _, _, counted_accepts_iff.2 ⟨_, 0, a 0 (by decide) (by decide), rfl, rfl, hm, rfl, rfl⟩,
    counted_accepts_iff.2 ⟨_, 0, a' 0 (by decide) (by decide), rfl, rfl, hm, rfl, rfl⟩, by decide +kernel, by decide +kernel,
    by decide +kernel⟩

/-! ## A span over any two messages -/

/-- Under one key, a span is accepted over any two messages of 64 bytes: both marks in phase 0, and a phase of tail. -/
theorem span_over : ∃ key, ∀ m₁ m₂ : ByteArray, m₁.size = 64 → m₂.size = 64 → ∃ c e prof,
    spanCheck (spanParams key) c e = .accept (countOf (spanParams key) c) prof ∧ Sized c ∧
      (c.startMark.mark = m₁ ∧ c.endMark.mark = m₂) ∧ c.startMark.certificateBytes = .empty ∧
      ∀ x ∈ [c.startMark, c.endMark], x.certificate.window = 0 ∧ x.salt = dig := by
  have hI : (⟨Array.replicate 16 0⟩ : ByteArray).size = 16 := rfl
  obtain ⟨K, hK⟩ := _root_.Properties.CertifierDevice.Proofs.Lms.key_ok Lms.deployed hI .empty
  obtain ⟨-, hKI, -⟩ := _root_.Properties.CertifierDevice.Proofs.Lms.key_spec hK
  rw [← hKI] at hK
  have sign : ∀ (l : String) (w : Fin 2) (g : ByteArray), g.size = 64 →
      ∃ sig, Authentic (Network.wire (Network.Runs.params K.publicKey)) ⟨K.I, l, .egress, w, g, sig⟩ := fun l w g hg =>
    authentic_exists (q := 0) hK (by decide) rfl rfl rfl (w := w) (by omega) .egress l hg
  refine ⟨K.publicKey, fun m₁ m₂ h₁ h₂ => ?_⟩
  obtain ⟨σ₁, a₁⟩ := sign "warden-marks" 0 (markDigest dig m₁) (SecurityProofs.Tree.hash_size _)
  obtain ⟨σ₂, a₂⟩ := sign "warden-marks" 0 (markDigest dig m₂) (SecurityProofs.Tree.hash_size _)
  let mark (m σ : ByteArray) : NetworkVerifier.Span.Mark := ⟨⟨K.I, "warden-marks", .egress, 0, markDigest dig m, σ⟩, .empty, dig, m⟩
  have phase : ∀ w : Fin 2, ∃ x : Phase, x.phase = w ∧ PhaseHeld (spanParams K.publicKey) w x := fun w => by
    obtain ⟨dom, dg, hd, hg⟩ := rows_form w w.2
    obtain ⟨σa, a⟩ := sign "warden" w dig rfl
    obtain ⟨σb, b⟩ := sign "warden-fails" w dig rfl
    obtain ⟨σh, h⟩ := sign "warden" w dg (headDigest_size hg)
    exact ⟨⟨w, #[⟨K.I, "warden", .egress, w, dig, σa⟩, ⟨K.I, "warden-fails", .egress, w, dig, σb⟩],
      { format := NetworkVerifier.Period.rowsFormat, value := s!"{"warden"}/{Direction.egress.value}/{w.1}", link := "warden",
        direction := Direction.egress.value, window := w, parameters := Flock.hexOf dig, cellBytes := 10, rows := 2,
        words := 5, wordBits := NetworkVerifier.Period.outBits, rowSchema := NetworkVerifier.Period.rowSchema,
        domain := Flock.hexOf dom, wiring := dig, root := dig,
        layout := { buckets := 2, slots := 1, connectionSlots := 1, firstBucket := w * 2 }, key := K.I, digest := dg,
        signature := σh }⟩, rfl, ⟨_, _, rfl, ⟨rfl, rfl, rfl, a⟩, rfl, rfl, rfl, b⟩, by simp only [spanParams],
      ⟨rfl, rfl, rfl, rfl, rfl⟩,
      ⟨rfl, rfl, (by decide : (5 : ℕ) = sched.allocation * 10 / 2), rfl, rfl, rfl, rfl, rfl, rfl⟩, dom, hd, rfl, hg, h⟩
  choose x hx held using phase
  obtain ⟨prof, ok⟩ := span_accepts_iff.2 ⟨(⟨⟨rfl, rfl, rfl, a₁⟩, ⟨rfl, rfl, rfl, a₂⟩, le_rfl,
    (by decide : (2 : ℕ) = 0 + NetworkVerifier.Span.tail sched - 0 + 1), fun i hi => by
      have : i = 0 ∨ i = 1 := by simp at hi; omega
      rcases this with rfl | rfl
      · exact ⟨hx 0, held 0⟩
      · exact ⟨hx 1, held 1⟩⟩ :
    SpanHeld (spanParams K.publicKey) ⟨mark m₁ σ₁, mark m₂ σ₂, .empty⟩ #[x 0, x 1]), rfl⟩
  refine ⟨_, _, prof, ok, fun y hy => ?_, ⟨rfl, rfl⟩, rfl, fun y hy => ?_⟩
  · have short : "warden-marks".toUTF8.size < 2 ^ 16 := by decide +kernel
    rcases List.mem_cons.1 hy with rfl | hy
    · exact ⟨rfl, h₁, short⟩
    · obtain rfl := List.mem_singleton.1 hy
      exact ⟨rfl, h₂, short⟩
  · rcases List.mem_cons.1 hy with rfl | hy
    · exact ⟨rfl, rfl⟩
    · obtain rfl := List.mem_singleton.1 hy
      exact ⟨rfl, rfl⟩

/-- The network attester that made the two marks, both in bucket 0, and sent its link's whole capacity in every phase. -/
def countingDevice (key m₁ m₂ : ByteArray) : MarkDevice Unit :=
  { Network.Runs.markDevice key fun _ => NetworkVerifier.Span.capacityBits sched with marks := [⟨m₁, 0, .empty⟩, ⟨m₂, 0, .empty⟩] }

theorem counting_counter {key m₁ m₂ : ByteArray} (h₁ : m₁.size = 64) (h₂ : m₂.size = 64) :
    Counter (spanParams key) (countingDevice key m₁ m₂) (fun _ => dig) := by
  refine ⟨⟨⟨rfl, rfl, rfl, rfl⟩, rfl, fun a ha => ?_⟩, fun _ => rfl, fun _ => le_rfl, fun a ha b hb _ => ?_⟩
  · simp only [countingDevice, List.mem_cons, List.not_mem_nil, or_false] at ha
    rcases ha with rfl | rfl
    exacts [⟨rfl, h₁⟩, ⟨rfl, h₂⟩]
  · simp only [countingDevice, List.mem_cons, List.not_mem_nil, or_false] at ha hb
    rcases ha with rfl | rfl <;> rcases hb with rfl | rfl <;> exact ⟨rfl, rfl⟩

/-- The honest server, sending `E` bits of no use. -/
def padded (N k b q E : ℕ) : Prover N k b q (N * b) E :=
  let P := PousStreamedWipe.honest N k b q
  ⟨fun z L => ((P.fill z L).1, fun _ => false), fun σ _ => P.answer σ fun _ => false, fun σ _ => P.keep σ fun _ => false⟩

/-- A session with a message has an end message of 64 bytes. -/
theorem endMessage_ok {s : StreamedWipe.Signed} {m : ByteArray} (h : s.message = .ok m) :
    ∃ l : ByteArray, l.size = 64 ∧ StreamedWipe.endMessage s = .ok l :=
  ⟨_, SecurityProofs.Tree.hash_size _, by unfold StreamedWipe.endMessage; rw [h]; rfl⟩

theorem runOf_inj {pp : WipeSpec.Params} {session : ByteArray} {q κ : ℕ} {key : Bits κ → ByteArray} {o : Coins pp q κ}
    {t t' : Trace} (h : runOf pp session key o t = runOf pp session key o t') : t = t' := by
  have h₁ := congrArg WipeRun.salt h
  have h₂ := congrArg WipeRun.startMark h
  have h₃ := congrArg WipeRun.fillStartNs h
  have h₄ := congrArg WipeRun.fillEndNs h
  have h₅ := congrArg WipeRun.observed h
  cases t; cases t'
  dsimp only [runOf] at h₁ h₂ h₃ h₄ h₅
  subst h₁ h₂ h₃ h₄ h₅
  rfl

theorem toy_count : StreamedWipe.egressUnits ↑((0 + NetworkVerifier.Span.tail sched + 1 - 0) *
    NetworkVerifier.Span.capacityBits sched) = 1 := by decide +kernel

theorem toy_certified : (WipeProtocol.certify measuredParams 1).certified = true ∧
    (WipeProtocol.certify measuredParams 1).foreignBits ≤
      WipeProtocol.foreignBits measuredParams (WipeProtocol.ratio measuredParams.k) + WipeProtocol.UNIT_BITS := by
  decide +kernel

/-- **`counted_erasure`'s premises hold together with both accepts**: for every key
derivation and amount of prior content, honest attesters and an honest server meet `Model` on every coin, both checks accept
over the wipe's own marks, tied, and certify at an egress of 1 MiB, and nothing is forged. The marks' certificate bytes are the
parsed commitment's, which this span does not read back from bytes. -/
theorem model_holds (q κ : ℕ) (key : Bits κ → ByteArray) : ∃ (pp : WipeSpec.Params)
    (sp : NetworkVerifier.Span.Params) (dev : Coins pp q κ → SignedWipeParty) (d : Coins pp q κ → MarkDevice Unit)
    (P : Prover pp.wipe.labels pp.wipe.k 512 q (pp.wipe.labels * 512) WipeProtocol.UNIT_BITS) (x : Coins pp q κ → CountedCase),
    pp.wipe.check = .ok () ∧ WipeProtocol.outsideBits pp.wipe = 0 ∧ ∀ o,
      Model pp MEASURED_SESSION key sp (dev o) (d o) (fun _ => dig) P o ∧
      Certifies pp MEASURED_SESSION sp (x o) (WipeProtocol.foreignBits pp.wipe (WipeProtocol.ratio pp.wipe.k) + WipeProtocol.UNIT_BITS) ∧
      ¬ Forged sp (d o) (fun _ => dig) (x o).marks.1 ∧
      ∃ s, Session (dev o) pp.trusted (WipeSpec.commitment pp MEASURED_SESSION) (x o).evidence s := by
  obtain ⟨k, -, I, hk⟩ := SecurityProofs.Wipe.honest_keygen
  obtain ⟨nk, spans⟩ := span_over
  let pp := honestParams k.publicKey
  -- the digests as values: the kernel is not to compute them
  obtain ⟨m, hm, mark⟩ : ∃ m : ByteArray, m.size = 64 ∧ Flock.Sha512.hash .empty = m :=
    ⟨_, SecurityProofs.Tree.hash_size _, rfl⟩
  obtain ⟨first, h₁, hfirst⟩ : ∃ f : ByteArray, f.size = 64 ∧
      StreamedWipe.startMessage (WipeSpec.commitment pp MEASURED_SESSION) = f := ⟨_, SecurityProofs.Tree.hash_size _, rfl⟩
  let trace (o : Coins pp q κ) : Trace := { honestTrace key o with startMark := m }
  let run (o : Coins pp q κ) : WipeRun := runOf pp MEASURED_SESSION key o (trace o)
  have recorded (o : Coins pp q κ) : (run o).recorded =
      ⟨(measuredWipe (measuredDigest (key o.2) (readOf o)) k.publicKey .empty).batches,
        (Array.range measuredParams.k).map fun j => wipeLabel (key o.2) (readOf o j), some StreamedWipe.COMPLETE⟩ :=
    (recorded_mark (runOf pp MEASURED_SESSION key o (honestTrace key o)) m).trans (honest_recorded key o)
  have each (o : Coins pp q κ) : ∃ (d : MarkDevice Unit) (x : CountedCase),
      Model pp MEASURED_SESSION key (spanParams nk) ⟨⟨fun _ => []⟩, fun _ => [run o]⟩ d (fun _ => dig)
        (padded _ _ _ q WipeProtocol.UNIT_BITS) o ∧
      Certifies pp MEASURED_SESSION (spanParams nk) x
        (WipeProtocol.foreignBits pp.wipe (WipeProtocol.ratio pp.wipe.k) + WipeProtocol.UNIT_BITS) ∧
      ¬ Forged (spanParams nk) d (fun _ => dig) x.marks.1 ∧ ∃ s, Session ⟨⟨fun _ => []⟩, fun _ => [run o]⟩ pp.trusted
        (WipeSpec.commitment pp MEASURED_SESSION) x.evidence s := by
    obtain ⟨sig, check⟩ := marked_accepts measuredParams.tiers m (measuredDigest (key o.2) (readOf o)) hk
    let s := markedWipe measuredParams.tiers m (measuredDigest (key o.2) (readOf o)) k.publicKey sig
    have ok := check 1 (by decide) (by decide)
    obtain ⟨s', hs', ⟨-, -, -, msg, hmsg, -⟩, -, hb, -, hn, hg⟩ := SecurityProofs.Wipe.accepted_of ok
    obtain rfl : s = s' := Option.some.inj hs'
    obtain ⟨last, h₂, hlast⟩ := endMessage_ok hmsg
    obtain ⟨c, e, prof, span, sized, ⟨e₁, e₂⟩, bytes, marked⟩ := spans first last h₁ h₂
    have plays : (run o).Plays (padded _ _ _ q WipeProtocol.UNIT_BITS) o.1.1 := fun j => by
      refine (PousStreamedWipe.honest_accepts o.1.1 (labels pp key o.2) o.1.2 j).trans ?_
      have hj : j.val < measuredParams.k := j.isLt
      show bits512 (wipeLabel (key o.2) (o.1.2 j).val) = bits512 ((run o).recorded.answers[j.val]!)
      rw [recorded o, getElem!_pos _ _ (by simpa using hj)]
      simp [readOf, hj]
      rfl
    have w₁ := (marked _ List.mem_cons_self).1
    have w₂ := (marked _ (.tail _ List.mem_cons_self)).1
    have held := (span_accepts_iff.1 ⟨prof, span⟩).1
    refine ⟨countingDevice nk first last, ⟨⟨some s, some 1⟩, ⟨c, sized⟩, e⟩,
      ⟨counting_counter h₁ h₂, fun pk _ r hr _ _ => ?_, fun pk _ r hr _ => ⟨trace o, List.mem_singleton.1 hr⟩,
        fun s t _ _ _ hr _ _ _ _ => ?_⟩,
      ⟨_, _, _, _, counted_accepts_iff.2 ⟨s, 1, ok, rfl, rfl, hm, rfl, rfl⟩, by unfold spanCount; rw [span]; rfl, ?_, ?_, ?_⟩, ?_,
      s, rfl, by simp [pp, honestParams, s, markedWipe, measuredWipe], rfl, run o, by simp, rfl, rfl, rfl, rfl,
      congrArg WipeRecorded.batches (recorded o),
      SecurityProofs.Wipe.accepted_run (congrArg WipeRecorded.ended (recorded o)) (congrArg WipeRecorded.batches (recorded o)) rfl
        hb hn hg⟩
    · obtain rfl := List.mem_singleton.1 hr
      exact ⟨_, List.mem_cons_self, hfirst.symm, mark⟩
    · obtain rfl := runOf_inj (List.mem_singleton.1 hr)
      exact plays
    · rintro _ ⟨⟩
      refine ⟨?_, e₁.trans hfirst.symm, by rw [hlast, ← e₂]; rfl, ?_⟩
      · show Flock.Sha512.hash c.startMark.certificateBytes = m
        rw [bytes]; exact mark
      · simp only [SpanCount.egressBits, countOf, w₁, w₂]
        exact toy_count
    · exact toy_certified.1
    · exact toy_certified.2
    · rintro ⟨y, hy, z, hz, -, none⟩
      have hh : MarkHeld (spanParams nk) y := by
        rcases List.mem_cons.1 hy with rfl | hy
        · exact held.start
        · exact List.mem_singleton.1 hy ▸ held.stop
      obtain ⟨g₁, g₂⟩ := marked y hy
      have : ∃ a ∈ (countingDevice nk first last).marks, a.message = y.mark ∧ a.bucket = 0 := by
        rcases List.mem_cons.1 hy with rfl | hy
        · exact ⟨_, List.mem_cons_self, e₁.symm, rfl⟩
        · obtain rfl := List.mem_singleton.1 hy
          exact ⟨_, .tail _ List.mem_cons_self, e₂.symm, rfl⟩
      obtain ⟨a, ha, ham, hab⟩ := this
      refine none a ha ?_
      rw [hh.2.2.2.1, hh.1, hh.2.1, hh.2.2.1, g₁, g₂, ← ham] at hz
      unfold Network.MarkMessage
      rw [hab]
      exact hz
  choose d x model cert unforged session using each
  exact ⟨pp, spanParams nk, _, d, _, x, measured_valid, (by decide +kernel : WipeProtocol.outsideBits measuredParams = 0),
    fun o => ⟨model o, cert o, unforged o, session o⟩⟩

/-- **`started` is checked by nothing.** One accepted counted wipe and span, tied and with nothing forged, stands beside a network
attester that meets `Counter`, whose certificates are not the one the session signs the hash of. The ties hold the signed hash
to the span's certificate, which verifies over the wipe's start message at a phase the device stamped; that it is, byte for byte,
the certificate the device gave is no consequence of an unforged message. -/
theorem started_unchecked : ∃ (pp : WipeSpec.Params) (sp : NetworkVerifier.Span.Params) (dev : SignedWipeParty) (d : MarkDevice Unit)
    (x : CountedCase) (f : ℕ) (s : StreamedWipe.Signed), Counter sp d (fun _ => dig) ∧ Certifies pp MEASURED_SESSION sp x f ∧
      ¬ Forged sp d (fun _ => dig) x.marks.1 ∧ Session dev pp.trusted (WipeSpec.commitment pp MEASURED_SESSION) x.evidence s ∧
      ¬ ∃ a ∈ d.marks, Flock.Sha512.hash a.certificate = s.startMark := by
  obtain ⟨pp, sp, dev, d, P, x, valid, -, all⟩ := model_holds 0 0 fun _ => .empty
  let o : Coins pp 0 0 := ((fun i => i.elim0, fun _ => ⟨0, labels_pos valid⟩), fun i => i.elim0)
  obtain ⟨model, cert, unforged, s, session⟩ := all o
  obtain ⟨z, hz⟩ : ∃ z, Flock.Sha512.hash z ≠ s.startMark := by
    by_cases h : Flock.Sha512.hash .empty = s.startMark
    · exact ⟨⟨#[0]⟩, h ▸ by decide +kernel⟩
    · exact ⟨_, h⟩
  have c := model.counter
  refine ⟨pp, sp, dev o, { d o with marks := (d o).marks.map fun a => { a with certificate := z } }, x o, _, s,
    ⟨⟨c.agrees.schedule, c.agrees.capacity, fun a ha => ?_⟩, c.intact, c.capacity, fun a ha b hb e => ?_⟩, cert, ?_, session, ?_⟩
  · obtain ⟨a', ha', rfl⟩ := List.mem_map.1 ha
    exact c.agrees.sizes a' ha'
  · obtain ⟨a', ha', rfl⟩ := List.mem_map.1 ha
    obtain ⟨b', hb', rfl⟩ := List.mem_map.1 hb
    exact ⟨rfl, (c.once a' ha' b' hb' e).2⟩
  · rintro ⟨y, hy, m, hm, hs, none⟩
    exact unforged ⟨y, hy, m, hm, hs, fun a ha =>
      none { a with certificate := z } (List.mem_map.2 ⟨a, ha, rfl⟩)⟩
  · rintro ⟨a, ha, h⟩
    obtain ⟨a', -, rfl⟩ := List.mem_map.1 ha
    exact hz h

end Verity.Constructions.Wipe
