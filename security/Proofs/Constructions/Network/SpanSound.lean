module

public import Proofs.Constructions.Network.SpanRows
public import Proofs.Constructions.Network.Span

/-!
# Network accounting: what the span check's phase certificates give

`span_sound`: over the span and its tail, every bucket of both egress records was recorded complete (`Complete`).
`span_bits` turns that into a bound on what left, for an attester whose complete records hold everything that left (`Carries`).
`complete_weaker` compares the relation with the other two checks', `span_witness` is a span the check accepts, and
`count_is_capacity` says what the count is without an attester's word for what it sent.
-/

@[expose] public section

set_option autoImplicit false

namespace Verity.Constructions.Network

open NetworkVerifier (Direction certificateMessage certificateDigest messageInput)
open NetworkVerifier.Check (Certificate Params)
open NetworkVerifier.Span (Phase failsLink tail capacityBits)
open Properties.Certifier hiding Decodes recordsOf
open Properties.Certifier.Tree (CF)

/-- **The span relation**: in execution phases `first … last` the attester saw every bucket, each with every status complete. -/
def Complete {q : Params} (seen : List (Seen q)) (first last : ℕ) : Prop :=
  ∀ w, first ≤ w → w ≤ last → ∀ i < q.grid.buckets, ∃ h : w * q.grid.buckets + i < seen.length,
    ∀ κ, seen[w * q.grid.buckets + i].status κ = NetTiming.Status.complete

variable {p : NetworkVerifier.Span.Params} {c : NetworkVerifier.Span.Commitment} {e : NetworkVerifier.Span.Evidence} {W : ℕ}

/-- The attester of the span's link over `W` execution phases: its responses' strand and its fails', under one log. -/
structure SpanAttester (p : NetworkVerifier.Span.Params) (W : ℕ) where
  out : Attester (strand p W false)
  fails : Attester (strand p W true)
  log : out.log = fails.log

/-- **Assumption**: `Attester.Honest` on both strands, and it certifies only complete records (`trusted-device`). -/
structure SpanAttester.Honest (D : SpanAttester p W) : Prop where
  out : D.out.Honest
  fails : D.fails.Honest
  complete : ∀ x ∈ D.out.log, x.head.status = none

/-- **A forgery the evidence shows**: a phase certificate that verifies on a message the attester did not sign. -/
def SpanAttester.Forged (D : SpanAttester p W) (e : NetworkVerifier.Span.Evidence) : Prop :=
  D.out.Forged fun k => ∃ x ∈ e, k ∈ x.certificates

/-- The strings the span's phase certificates and the attester's log hash. -/
def SpanAttester.Hashed (D : SpanAttester p W) (e : NetworkVerifier.Span.Evidence) (x : ByteArray) : Prop :=
  (∃ y ∈ e, ∃ k ∈ y.certificates, messageInput k.keyId p.session k.link k.direction k.window k.digest = .ok x) ∨
    ∃ y ∈ D.out.log, ∃ dg, y.head.digest = .ok dg ∧
      messageInput y.keyId y.session y.link y.direction y.window (certificateDigest y.salt dg) = .ok x

/-- One strand at one execution phase: its certificate says the attester saw it complete. -/
theorem strand_complete {k : Bool} {D : Attester (strand p W k)} {Q : ByteArray → Prop} (cf : CF Q) (honest : D.Honest)
    (complete : ∀ x ∈ D.log, x.head.status = none) {w : ℕ} (hw : w < W) {l : String}
    (name : (if k then failsLink p.link else p.link) = l) {x : Certificate} (cert : CertAt p l w x) (own : D.Owns x)
    (short : l.toUTF8.size < 2 ^ 16)
    (here : ∀ y, messageInput x.keyId p.session x.link x.direction x.window x.digest = .ok y → Q y)
    (there : ∀ y ∈ D.log, ∀ dg z, y.head.digest = .ok dg →
      messageInput y.keyId y.session y.link y.direction y.window (certificateDigest y.salt dg) = .ok z → Q z) :
    ∀ i < p.schedule.window, ∃ h : w * p.schedule.window + i < D.seen.length,
      ∀ κ, D.seen[w * p.schedule.window + i].status κ = NetTiming.Status.complete := by
  obtain ⟨hd, hl, hw', auth⟩ := cert
  subst hl
  obtain ⟨y, hy, h1, h2, h3, h4, -⟩ := D.signed cf honest auth own short here there
  intro i hi
  have hlen : w * p.schedule.window + i < D.seen.length := honest.length ▸ Nat.mul_comm w _ ▸ Nat.mul_add_lt_mul_of_lt_of_lt hw hi
  refine ⟨hlen, fun κ => honest.complete_at hy h1 ?_ hw (h4.trans (by rw [hw'])) (complete y hy) hi hlen⟩
  induction κ using Fin.addCases with
  | right κ => exact κ.elim0
  | left ℓ =>
    obtain ⟨j, hj⟩ := ℓ
    obtain rfl : j = 0 := by simpa [strand] using hj
    rw [boundary, Fin.addCases_left, h2, h3, hd, ← name]; rfl

/-- **The span check is sound**: an accepted span's phases, its tail's included, were recorded complete on both strands, at an
honest attester; error 0, or this run's break: two strings it hashed that collide, or a forged phase certificate. -/
theorem span_sound {n : NetworkVerifier.Span.Count} {prof : NetworkVerifier.Span.Profile} (ok : spanCheck p c e = .accept n prof)
    {D : SpanAttester p W} (inside : n.endPhase + n.tail < W) (honest : D.Honest) (sized : Sized c) :
    (Complete D.out.seen n.startPhase (n.endPhase + n.tail) ∧ Complete D.fails.seen n.startPhase (n.endPhase + n.tail)) ∨
      Collides (D.Hashed e) (D.Hashed e) ∨ D.Forged e := by
  obtain ⟨held, rfl⟩ := span_accepts_iff.mp ⟨prof, ok⟩
  have short : p.link.toUTF8.size < 2 ^ 16 ∧ (failsLink p.link).toUTF8.size < 2 ^ 16 := by
    have := (sized _ List.mem_cons_self).2.2
    rw [held.start.1, marks_size] at this
    rw [fails_size]; omega
  refine or_iff_not_imp_right.mpr fun hc => ?_
  obtain ⟨hc, unforged⟩ := not_or.1 hc
  have owns := Attester.not_forged.1 unforged
  have cf : CF (D.Hashed e) := collisionFree hc
  have at_ : ∀ w, (countOf p c).startPhase ≤ w → w ≤ (countOf p c).endPhase + (countOf p c).tail → ∃ x ∈ e, PhaseHeld p w x := by
    intro w h1 h2
    have hsz := held.size
    simp only [countOf] at h1 h2
    have hi : w - c.startMark.certificate.window < e.size := by omega
    have := (held.phases _ hi).2
    rw [Nat.add_sub_cancel' h1] at this
    exact ⟨_, Array.getElem_mem hi, this⟩
  constructor <;> intro w h1 h2 <;> obtain ⟨x, hx, ⟨a, b, hab, ha, hb⟩, -⟩ := at_ w h1 h2
  · have hm : a ∈ x.certificates := by rw [hab]; simp
    exact strand_complete (k := false) cf honest.out honest.complete (by omega) rfl ha (owns a ⟨x, hx, hm⟩) short.1
      (fun y hy => .inl ⟨x, hx, a, hm, hy⟩) fun y hy dg z hd hz => .inr ⟨y, hy, dg, hd, hz⟩
  · have hm : b ∈ x.certificates := by rw [hab]; simp
    exact strand_complete (k := true) cf honest.fails (fun y hy => honest.complete y (D.log ▸ hy)) (by omega) rfl hb
      (fun m h h' => D.log ▸ owns b ⟨x, hx, hm⟩ m h h') short.2
      (fun y hy => .inl ⟨x, hx, b, hm, hy⟩) fun y hy dg z hd hz => .inr ⟨y, D.log ▸ hy, dg, hd, hz⟩

/-! ## From the count to the bits that left -/

/-- **Assumption: a complete record holds everything that left.** In a bucket whose status is complete, the `sent t` bits that
left on link `ℓ` are at most those of the row the attester saw. -/
def Carries {q : Params} (seen : List (Seen q)) (ℓ : Fin q.egress.size) (sent : ℕ → ℕ) : Prop :=
  ∀ t (h : t < seen.length), seen[t].status (Fin.castAdd _ ℓ) = NetTiming.Status.complete →
    sent t ≤ (NetTiming.rowFrames (seen[t].rows ℓ)).flatten.length

/-- A row of an honest attester holds at most the grid's bits. -/
theorem row_bits {q : Params} {D : Attester q} (honest : D.Honest) {t : ℕ} (h : t < D.seen.length) (ℓ : Fin q.egress.size) :
    (NetTiming.rowFrames (D.seen[t].rows ℓ)).flatten.length ≤ q.grid.allocation * (8 * q.grid.frameBytes) := by
  rw [List.length_flatten]
  refine (List.sum_le_length_nsmul _ (8 * q.grid.frameBytes) ?_).trans ?_
  · intro n hn
    obtain ⟨f, hf, rfl⟩ := List.mem_map.mp hn
    obtain ⟨o, ho, rfl⟩ := List.mem_filterMap.mp hf
    obtain ⟨s, hs⟩ := List.mem_ofFn.mp ho
    exact (honest.padded _ (List.getElem_mem h) ℓ s f hs).le
  · rw [smul_eq_mul, List.length_map]
    exact Nat.mul_le_mul_right _ ((List.length_filterMap_le _ _).trans (by simp))

/-- **The published count bounds the bits that left** over the span and its tail, on both strands. -/
theorem span_bits {D : SpanAttester p W} (honest : D.Honest) {sent sentFails : ℕ → ℕ}
    (cover : Complete D.out.seen (countOf p c).startPhase ((countOf p c).endPhase + (countOf p c).tail) ∧
      Complete D.fails.seen (countOf p c).startPhase ((countOf p c).endPhase + (countOf p c).tail))
    (carries : Carries D.out.seen ⟨0, Nat.one_pos⟩ sent ∧ Carries D.fails.seen ⟨0, Nat.one_pos⟩ sentFails)
    (order : (countOf p c).startPhase ≤ (countOf p c).endPhase) :
    ∑ i ∈ Finset.range (countOf p c).phases, ∑ j ∈ Finset.range p.schedule.window,
      (sent (((countOf p c).startPhase + i) * p.schedule.window + j) +
        sentFails (((countOf p c).startPhase + i) * p.schedule.window + j)) ≤ (countOf p c).phases * (countOf p c).capacityBits := by
  refine (Finset.sum_le_card_nsmul _ _ (countOf p c).capacityBits fun i hi => ?_).trans (by simp)
  have hi := Finset.mem_range.mp hi
  have hr : (countOf p c).startPhase + i ≤ (countOf p c).endPhase + (countOf p c).tail := by
    simp only [countOf] at hi order ⊢; omega
  refine (Finset.sum_le_card_nsmul _ _ ((p.schedule.allocation + p.schedule.lanes) * (8 * p.schedule.cellBytes)) fun j hj => ?_).trans ?_
  · obtain ⟨h1, s1⟩ := cover.1 _ (Nat.le_add_right _ i) hr j (Finset.mem_range.mp hj)
    obtain ⟨h2, s2⟩ := cover.2 _ (Nat.le_add_right _ i) hr j (Finset.mem_range.mp hj)
    refine (?_ : _ ≤ _).trans_eq (Nat.add_mul _ _ _).symm
    exact Nat.add_le_add ((carries.1 _ h1 (s1 _)).trans (row_bits honest.out h1 _))
      ((carries.2 _ h2 (s2 _)).trans (row_bits honest.fails h2 _))
  · simp only [Finset.card_range, smul_eq_mul, countOf, capacityBits]
    exact le_of_eq (by ring)

/-! ## Against the other two relations -/

/-- **`Complete` is part of both other relations, and gives neither**: it holds of a unit that satisfies no lane schedule and
not the empty opening, for it reads no row. -/
theorem complete_weaker :
    (∀ {q : Params} {a : NetworkVerifier.Check.Evidence} {seen : List (Seen q)} {first last : ℕ}, last < q.windows →
      Relation q a seen → Complete seen first last) ∧
    (∀ {r : NetworkVerifier.RowsAudit.Params} {D : RowsAttester r} {first last : ℕ}, last < r.windows →
      RowsRelation r D → Complete D.seen first last) ∧
    Complete Runs.noCellAttester.seen 0 0 ∧ ¬ RowsRelation (Runs.params .empty) Runs.noCellAttester ∧
      ¬ Relation (wire (Runs.params .empty)) ⟨#[]⟩ Runs.noCellAttester.seen := by
  have inside : ∀ {q : Params} {w last i : ℕ}, last < q.windows → w ≤ last → i < q.grid.buckets →
      w * q.grid.buckets + i < buckets q := fun h1 h2 hi => Nat.mul_comm _ _ ▸ Nat.mul_add_lt_mul_of_lt_of_lt (h2.trans_lt h1) hi
  refine ⟨fun hl h w _ hw i hi => ?_, fun hl h w _ hw i hi => ?_, fun w _ hw i hi => ?_, noCell_unscheduled, fun h => ?_⟩
  · obtain ⟨h1, -, h2⟩ := h _ (inside hl hw hi)
    exact ⟨h1, h2⟩
  · obtain ⟨_, _, -, h, -⟩ := h
    obtain ⟨-, h1, -, h2⟩ := h _ (inside (q := wire _) hl hw hi)
    exact ⟨h1, h2⟩
  · obtain rfl : w = 0 := by omega
    have hi : i < 2 := hi
    exact ⟨by simpa [Runs.noCellAttester, wire, Runs.params, NetworkVerifier.RowsAudit.gridOf, Runs.sched] using hi,
      fun κ => by simp [Runs.noCellAttester]⟩
  · obtain ⟨_, h, -⟩ := h 0 (show 0 < 2 by decide)
    have h := congrFun (h (out _)) ⟨0, show 0 < 1 by decide⟩
    have a : declaredRow (wire (Runs.params .empty)) ⟨#[]⟩ (out _) 0 ⟨0, show 0 < 1 by decide⟩ = none := by decide +kernel
    have b : declaredRow (wire (Runs.params .empty)) ⟨#[Runs.noCellLink]⟩ (out _) 0 ⟨0, show 0 < 1 by decide⟩ =
        some (List.replicate 80 true) := by decide +kernel
    cases b.symm.trans (h.trans a)

/-! ## A span the check accepts -/

namespace Runs

/-- The two runs' key, session and schedule, as the span check takes them. -/
def spanParams (key : ByteArray) : NetworkVerifier.Span.Params where
  link := "warden"
  lms := Lms.deployed
  key := key
  session := ⟨Array.replicate 32 0⟩
  schedule := sched
  scheduleDigest := dig

/-- An idle strand over two execution phases. -/
def idle (key : ByteArray) (k : Bool) : List (Seen (strand (spanParams key) 2 k)) :=
  List.replicate 4 ⟨fun _ _ => none, 0, fun _ => .complete⟩

theorem idleHeads : ∀ k : Bool, ∀ w : Fin 2, ((NetworkVerifier.recordHead (if k then "warden-fails" else "warden") .egress (w.1 : ℕ) faGrid none
    (NetworkVerifier.RowsAudit.gridOf sched k) dig true) >>= NetworkVerifier.RecordHead.digest).toOption.isSome = true := by
  decide +kernel

/-- The grid of an idle strand's phase is the empty one. -/
theorem idle_grid {key : ByteArray} {k : Bool} {log : List Entry} (ℓ : Fin (strand (spanParams key) 2 k).egress.size) {w : ℕ}
    (hw : w < 2) : (⟨idle key k, log⟩ : Attester (strand (spanParams key) 2 k)).grid ℓ w = faGrid := by
  have row : ∀ t < 4, (⟨idle key k, log⟩ : Attester (strand (spanParams key) 2 k)).row ℓ t = fun _ => none := fun t ht =>
    Attester.row_seen _ (x := ⟨fun _ _ => none, 0, fun _ => .complete⟩) (by
      change (List.replicate 4 _)[t]? = _
      rw [List.getElem?_replicate, ite_eq_left ht]) ℓ
  unfold Attester.grid bytesGrid
  rw [show (strand (spanParams key) 2 k).grid.buckets = 2 from rfl]
  simp only [List.range_succ, List.range_zero, List.nil_append, List.cons_append, List.map_toArray, List.map_cons, List.map_nil]
  rw [row _ (by omega), row _ (by omega)]
  cases k <;> rfl

end Runs

theorem headDigest_size {l : String} {d : Direction} {w : ℕ} {sd wiring dom root dg : ByteArray} {s : NetworkVerifier.Period.Schedule}
    (h : NetworkVerifier.Period.headDigest l d w sd s wiring dom root = .ok dg) : dg.size = 64 := by
  unfold NetworkVerifier.Period.headDigest at h
  split at h
  · iterate 6 obtain ⟨_, -, h⟩ := CheckProofs.bind_ok h
    obtain ⟨x, -, rfl⟩ := Properties.Identity.taggedSha512_ok.mp h
    exact Bytes.hash_size x
  · obtain ⟨_, h, -⟩ := CheckProofs.bind_ok h
    cases h

namespace Runs

/-- A mark over `m` in execution phase 0, signed `σ` by the key of identifier `I`. -/
def markOf (I m σ : ByteArray) : NetworkVerifier.Span.Mark :=
  ⟨⟨I, "warden-marks", .egress, 0, NetworkVerifier.Span.markDigest dig m, σ⟩, .empty, dig, m⟩

theorem markOf_sized {I m σ : ByteArray} (h : m.size = 64) : (markOf I m σ).salt.size = 64 ∧ (markOf I m σ).mark.size = 64 ∧
    (markOf I m σ).certificate.link.toUTF8.size < 2 ^ 16 :=
  ⟨rfl, h, (by decide +kernel : "warden-marks".toUTF8.size < 2 ^ 16)⟩

variable {K : Lms.PrivateKey} {I seed : ByteArray}

theorem mark_exists (hK : Lms.key Lms.deployed I seed = .ok K) (m : ByteArray) {q : ℕ} (hq : q < 2 ^ 20) :
    ∃ σ, MarkHeld (spanParams K.publicKey) (markOf K.I m σ) :=
  let ⟨σ, hσ⟩ := authentic_exists (p := params K.publicKey) hK hq rfl rfl rfl (w := 0) (by decide) .egress
    "warden-marks" (show (NetworkVerifier.Span.markDigest dig m).size = 64 from Bytes.hash_size _)
  ⟨σ, rfl, rfl, rfl, hσ⟩

/-- **A span of two execution phases is accepted**: any two marks in phase 0, and in each phase any certificates of the
link's two records. -/
theorem span_accepted (hK : Lms.key Lms.deployed I seed = .ok K) {m m' σ σ' : ByteArray}
    (start : MarkHeld (spanParams K.publicKey) (markOf K.I m σ)) (stop : MarkHeld (spanParams K.publicKey) (markOf K.I m' σ'))
    {a b : Fin 2 → Certificate} (ha : ∀ w : Fin 2, CertAt (spanParams K.publicKey) "warden" w (a w))
    (hb : ∀ w : Fin 2, CertAt (spanParams K.publicKey) "warden-fails" w (b w)) :
    ∃ (x : Fin 2 → Phase) (prof : NetworkVerifier.Span.Profile), (∀ w, (x w).certificates = #[a w, b w]) ∧
      spanCheck (spanParams K.publicKey) ⟨markOf K.I m σ, markOf K.I m' σ', .empty⟩ #[x 0, x 1] =
        .accept (countOf (spanParams K.publicKey) ⟨markOf K.I m σ, markOf K.I m' σ', .empty⟩) prof := by
  have phase : ∀ w : Fin 2, ∃ x : Phase, x.certificates = #[a w, b w] ∧ x.phase = w ∧ PhaseHeld (spanParams K.publicKey) w x := by
    intro w
    obtain ⟨dom, dg, h1, h2⟩ := rows_form w w.2
    obtain ⟨sig, h3⟩ := authentic_exists (p := params K.publicKey) (q := 5 + w) hK (by omega) rfl rfl rfl (w := w) (by omega)
      .egress "warden" (headDigest_size h2)
    exact ⟨⟨w, #[a w, b w],
      { format := NetworkVerifier.Period.rowsFormat, value := s!"{"warden"}/{Direction.egress.value}/{w.1}", link := "warden",
        direction := Direction.egress.value, window := w, parameters := Flock.hexOf dig, cellBytes := 10, rows := 2,
        words := 5, wordBits := NetworkVerifier.Period.outBits, rowSchema := NetworkVerifier.Period.rowSchema,
        domain := Flock.hexOf dom, wiring := dig, root := dig,
        layout := { buckets := 2, slots := 1, connectionSlots := 1, firstBucket := w * 2 }, key := K.I, digest := dg,
        signature := sig }⟩, rfl, rfl, ⟨_, _, rfl, ha w, hb w⟩, by simp only [spanParams], ⟨rfl, rfl, rfl, rfl, rfl⟩,
      ⟨rfl, rfl, (by decide : (5 : ℕ) = sched.allocation * 10 / 2), rfl, rfl, rfl, rfl, rfl, rfl⟩, dom, h1, rfl, h2, h3⟩
  choose x certs at_ held using phase
  obtain ⟨prof, h⟩ := span_accepts_iff.mpr ⟨(⟨start, stop, Nat.le_refl 0, (by decide : (2 : ℕ) = 0 + tail sched - 0 + 1), fun i hi => by
    have : i = 0 ∨ i = 1 := by simp at hi; omega
    rcases this with rfl | rfl
    exacts [⟨at_ 0, held 0⟩, ⟨at_ 1, held 1⟩]⟩ :
    SpanHeld (spanParams K.publicKey) ⟨markOf K.I m σ, markOf K.I m' σ', .empty⟩ #[x 0, x 1]), rfl⟩
  exact ⟨x, prof, certs, h⟩

end Runs

open Runs in
/-- **The span check accepts a span of an attester that meets `span_sound`'s premises**: an idle link, both marks in execution phase 0, and one execution phase of tail. -/
theorem span_witness :
    ∃ key c e, ∃ D : SpanAttester (spanParams key) 2, (∃ n prof, spanCheck (spanParams key) c e = .accept n prof ∧ n.endPhase + n.tail < 2) ∧
      Sized c ∧ D.Honest ∧ ¬ D.Forged e ∧
      ∀ x ∈ [c.startMark, c.endMark], x.certificate.window = 0 ∧ x.salt = dig ∧ x.mark = dig := by
  obtain ⟨_, _, K, hK⟩ := key_exists
  -- the records, the mark and the rows' heads the key signs, each at a leaf of its own
  have recs : ∀ k : Bool, ∀ w : Fin 2, ∃ r, Signed (params K.publicKey) w .egress (if k then "warden-fails" else "warden")
      (NetworkVerifier.RowsAudit.gridOf sched k) faGrid r := fun k w =>
    signed_exists (q := 2 * w + k.toNat) hK (by cases k <;> simp <;> omega) rfl rfl rfl (by omega) (idleHeads k w) dig
  choose r hr using recs
  let log : List Entry := [entryOf (params K.publicKey) (r false 0), entryOf (params K.publicKey) (r false 1),
    entryOf (params K.publicKey) (r true 0), entryOf (params K.publicKey) (r true 1)]
  have inLog : ∀ y ∈ log, ∃ k w, y = entryOf (params K.publicKey) (r k w) := by
    intro y hy
    simp only [log, List.mem_cons, List.not_mem_nil, or_false] at hy
    rcases hy with rfl | rfl | rfl | rfl
    exacts [⟨_, _, rfl⟩, ⟨_, _, rfl⟩, ⟨_, _, rfl⟩, ⟨_, _, rfl⟩]
  have logged : ∀ k w, entryOf (params K.publicKey) (r k w) ∈ log := by
    intro k w
    have : w = 0 ∨ w = 1 := by omega
    cases k <;> rcases this with rfl | rfl <;> simp [log]
  have cert : ∀ (k : Bool) (w : Fin 2), CertAt (spanParams K.publicKey) (if k then "warden-fails" else "warden") w
      (r k w).certificate := fun k w =>
    ⟨(hr k w).names.2.2.1, (hr k w).names.2.2.2.1, (hr k w).names.2.2.2.2, authentic_of_verifies (hr k w).2.choose_spec⟩
  obtain ⟨_, mark⟩ := mark_exists hK dig (q := 4) (by decide)
  obtain ⟨x, prof, certs, ok⟩ := span_accepted hK mark mark (cert false) (cert true)
  have honest : ∀ k, (⟨idle K.publicKey k, log⟩ : Attester (strand (spanParams K.publicKey) 2 k)).Honest := fun k =>
    { length := rfl
      padded := fun x hx ℓ s f hf => by rw [List.eq_of_mem_replicate hx] at hf; cases hf
      names := fun y hy => by
        obtain ⟨k', w, rfl⟩ := inLog y hy
        exact (hr k' w).names.1.2.1.trans (hr k' w).names.2.2.2.1.symm
      truthful := fun y hy _ κ hκ w hw hwin => by
        refine ⟨fun _ i _ x hx => by rw [List.eq_of_mem_replicate (List.mem_of_getElem? hx)], ?_⟩
        rintro ℓ rfl
        obtain ⟨k', w', rfl⟩ := inLog y hy
        have hl : (r k' w').certificate.link = (strand (spanParams K.publicKey) 2 k).egress[ℓ] := by
          rw [boundary, Fin.addCases_left] at hκ; exact (Prod.mk.inj hκ).2
        have hℓ : (strand (spanParams K.publicKey) 2 k).egress[ℓ] = if k then "warden-fails" else "warden" := by
          obtain ⟨j, hj⟩ := ℓ
          obtain rfl : j = 0 := by simpa [strand] using hj
          cases k <;> rfl
        rw [(hr k' w').names.2.2.2.1, hℓ] at hl
        obtain rfl : k' = k := by cases k <;> cases k' <;> first | rfl | exact absurd hl (by decide)
        obtain rfl : w = w'.1 := by
          have := (hr k' w').names.2.2.2.2; simp only [entryOf, this] at hwin; exact_mod_cast hwin.symm
        refine ⟨dig, true, ?_⟩
        rw [idle_grid ℓ w'.2, hℓ]
        have := (hr k' w').1
        rw [show (entryOf (params K.publicKey) (r k' w')).head.status = none from (hr k' w').names.2.1]
        exact this }
  refine ⟨K.publicKey, _, _, ⟨⟨idle _ false, log⟩, ⟨idle _ true, log⟩, rfl⟩,
    ⟨_, prof, ok, (by decide : 0 + tail sched < 2)⟩,
    List.forall_mem_cons.2 ⟨markOf_sized rfl, List.forall_mem_singleton.2 (markOf_sized rfl)⟩,
    ⟨honest false, honest true, fun y hy => ?_⟩, Attester.not_forged.2 fun k ⟨y, hy, hk⟩ => ?_,
    List.forall_mem_cons.2 ⟨⟨rfl, rfl, rfl⟩, List.forall_mem_singleton.2 ⟨rfl, rfl, rfl⟩⟩⟩
  · obtain ⟨k, w, rfl⟩ := inLog y hy
    exact (hr k w).names.2.1
  · obtain ⟨k', w, rfl⟩ : ∃ k' w, k = (r k' w).certificate := by
      simp only [List.mem_toArray, List.mem_cons, List.not_mem_nil, or_false] at hy
      rcases hy with rfl | rfl <;> simp only [certs, List.mem_toArray, List.mem_cons, List.not_mem_nil, or_false] at hk <;>
        rcases hk with rfl | rfl <;> exact ⟨_, _, rfl⟩
    intro msg hm _
    obtain ⟨-, d, hc⟩ := hr k' w
    exact ⟨_, logged k' w, d, hc.1, by rw [hc.2.1] at hm; exact hm⟩

/-! ## The count is of capacity -/

open MemoryAttester.Properties (MarkDevice SpanCount SentWithinCapacity MarksOnce)

namespace Runs

/-- An attester that made a mark over each of `ms` in bucket 0, on the two runs' schedule, and sent `sent φ` bits in phase `φ`. -/
def markAttester (key : ByteArray) (sent : ℕ → ℕ) (ms : List ByteArray) : MarkDevice Unit where
  key := key
  session := ⟨Array.replicate 32 0⟩
  link := "warden"
  capacityBits := capacityBits sched
  schedule := ⟨1, 1, fun _ => 0, fun _ => 1⟩
  phaseBuckets := 2
  cellCap := 1
  stamp := NetTiming.markPhase 2
  marks := ms.map (⟨·, 0, .empty⟩)
  sentBits := sent

theorem markAttester_agrees {key : ByteArray} {sent : ℕ → ℕ} {ms : List ByteArray} (sizes : ∀ m ∈ ms, m.size = 64) :
    Agrees (spanParams key) (markAttester key sent ms) (fun _ => dig) ∧ MarksOnce (markAttester key sent ms) := by
  refine ⟨⟨⟨rfl, rfl, rfl, rfl⟩, rfl, fun a ha => ?_⟩, fun a ha b hb _ => ?_⟩ <;> obtain ⟨m, hm, rfl⟩ := List.mem_map.1 ha
  · exact ⟨rfl, sizes m hm⟩
  · obtain ⟨m', -, rfl⟩ := List.mem_map.1 hb
    exact ⟨rfl, rfl⟩

/-- What `wipe_of_span` asks of the count's side but for the capacity: the parameters agree, no mark is forged, a message is
marked once and the stamp is the attester's code. -/
def Meets {κ : Type} (p : NetworkVerifier.Span.Params) (d : MarkDevice κ) (c : NetworkVerifier.Span.Commitment) : Prop :=
  Agrees p d (fun _ => dig) ∧ ¬ Forged p d (fun _ => dig) c ∧ MarksOnce d ∧
    NetTiming.DeviceIntact d.stamp (NetTiming.markPhase d.phaseBuckets)

end Runs

open Runs in
/-- **The published count is a capacity, not a measure of traffic, and `SentWithinCapacity` can't be dropped.** One accepted span,
with an honest attester's certificates, stands beside three attesters that meet the wipe theorem's other premises on the count:
within the capacity, one that sent nothing and one that sent the whole count; and one past it, that sent more. -/
theorem count_is_capacity :
    ∃ key, ∃ c : {c // Sized c}, ∃ e n prof, spanCount (spanParams key) c e = .accept n prof ∧
      (∃ D : SpanAttester (spanParams key) 2, D.Honest ∧ ¬ D.Forged e) ∧
      (∃ d : MarkDevice Unit, Meets (spanParams key) d c.1 ∧ SentWithinCapacity d ∧ n.sentBits d = 0) ∧
      (∃ d : MarkDevice Unit, Meets (spanParams key) d c.1 ∧ SentWithinCapacity d ∧ n.sentBits d = n.egressBits ∧ 0 < n.egressBits) ∧
      ∃ d : MarkDevice Unit, Meets (spanParams key) d c.1 ∧ n.egressBits < n.sentBits d := by
  obtain ⟨key, c, e, D, ⟨n, prof, ok, -⟩, sized, honest, unforged, marks⟩ := span_witness
  obtain ⟨held, rfl⟩ := span_accepts_iff.mp ⟨prof, ok⟩
  have sound : ∀ sent, Meets (spanParams key) (markAttester key sent [dig]) c := fun sent =>
    have ⟨agrees, once⟩ := markAttester_agrees (List.forall_mem_singleton.2 rfl)
    ⟨agrees, not_forged held fun x hx => ⟨_, List.mem_cons_self, (marks x hx).2.2.symm, (marks x hx).2.1.symm,
      (marks x hx).1.symm⟩, once, fun _ => rfl⟩
  have hs := (marks _ List.mem_cons_self).1
  have he := (marks _ (.tail _ List.mem_cons_self)).1
  refine ⟨key, ⟨c, sized⟩, e, _, prof, by unfold spanCount; rw [ok], ⟨D, honest, unforged⟩, ⟨markAttester key (fun _ => 0) [dig], sound _,
    fun _ => Nat.zero_le _, ?_⟩, ⟨markAttester key (fun _ => capacityBits sched) [dig], sound _, fun _ => le_rfl, ?_, ?_⟩,
    markAttester key (fun _ => capacityBits sched + 1) [dig], sound _, ?_⟩
  all_goals
    simp only [SpanCount.sentBits, SpanCount.egressBits, markAttester, Finset.sum_const, Finset.card_range, smul_eq_mul, mul_zero,
      countOf, hs, he, spanParams]
    try decide

end Verity.Constructions.Network
