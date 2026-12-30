module

public import Proofs.Constructions.Network.Rows

/-!
# Network accounting: honest rows runs are accepted, and what the rows check leaves open

`rows_complete`: an attester that signs what it saw meets `rows_sound`'s premises, and is accepted where the rows audit passes.
`two_runs` is two such runs, checked in the kernel with no premise, whose traffic differs in one response byte. So
`rows_not_relation`: no opening named before the run gives `Relation` on every accept. `relation_not_rows` is the
other direction: a unit the records check accepts whose traffic is no lane schedule's.

These are statements on parsed values. The two runs' parameters hold 64 zero bytes where `paramsOf` puts the schedule's digest.
-/

@[expose] public section

set_option autoImplicit false

namespace Verity.Constructions.Network

open NetworkVerifier (Direction RecordHead recordHead certificateMessage certificateDigest)
open NetworkVerifier.Check (Certified bitsOfBytes)
open NetworkVerifier.Records (Published RawGrid)
open NetworkVerifier.RowsAudit (rowsParams gridOf)
open NetworkAttester.Rows (BlockGrid Cell)
open Properties.Certifier hiding Decodes recordsOf
open Properties.NetworkRecords (CertificateVerifies)

variable {p : NetworkVerifier.RowsAudit.Params}

/-! ## An honest run -/

/-- The commitment of a run's records: each window's requests, responses and fails, each raw and then certified. -/
def published (W : ℕ) (raw : ℕ → Fin 3 → Published) (cert : ℕ → Fin 3 → Certified) : NetworkVerifier.Records.Commitment :=
  ⟨(Array.range (6 * W)).map fun i =>
    let k : Fin 3 := ⟨i % 6 / 2, by omega⟩
    if i % 2 = 0 then raw (i / 6) k else .certified (cert (i / 6) k), .empty⟩

theorem published_get {W : ℕ} {raw : ℕ → Fin 3 → Published} {cert : ℕ → Fin 3 → Certified} {w : ℕ} (hw : w < W) (k : Fin 3) :
    (published W raw cert).records[6 * w + 2 * k]? = some (raw w k) ∧
      (published W raw cert).records[6 * w + 2 * k + 1]? = some (.certified (cert w k)) := by
  have h1 : (6 * w + 2 * k.1) / 6 = w ∧ (6 * w + 2 * k.1) % 6 / 2 = k.1 ∧ (6 * w + 2 * k.1) % 2 = 0 := by omega
  have h2 : (6 * w + 2 * k.1 + 1) / 6 = w ∧ (6 * w + 2 * k.1 + 1) % 6 / 2 = k.1 ∧ ¬ (6 * w + 2 * k.1 + 1) % 2 = 0 := by omega
  simp only [published, Array.getElem?_map, Array.getElem?_range]
  constructor
  · rw [ite_eq_left (by omega)]; simp only [Option.map_some, h1, ↓reduceIte]
  · rw [ite_eq_left (by omega)]; simp only [Option.map_some, h2, ↓reduceIte]

/-- `r` is the attester's record of the complete grid `grid` of `(d, l, w)`: its head is that grid's, and its certificate
signs it. -/
def Signed (p : NetworkVerifier.RowsAudit.Params) (w : ℕ) (d : Direction) (l : String) (g : NetworkVerifier.Check.Grid)
    (grid : RawGrid) (r : Certified) : Prop :=
  recordHead l d w grid none g p.digest true = .ok r.head ∧ ∃ dg, CertificateVerifies (wire p) d l w r dg

theorem Signed.names {w : ℕ} {d : Direction} {l : String} {g : NetworkVerifier.Check.Grid} {grid : RawGrid} {r : Certified}
    (h : Signed p w d l g grid r) : (r.head.direction = d ∧ r.head.link = l ∧ r.head.window = w) ∧
      r.head.status = none ∧ r.certificate.direction = d ∧ r.certificate.link = l ∧ r.certificate.window = w := by
  obtain ⟨hl, hd, hw, hs, -, -⟩ := GridProofs.recordHead_head h.1
  obtain ⟨-, -, -, -, -, hcl, hcd, hcw, -⟩ := h
  exact ⟨⟨hd, hl, hw⟩, hs, hcd, hcl, hcw⟩

theorem Signed.bound {w : ℕ} {role : String × String × Direction} {grid : RawGrid} {r : Certified}
    (h : Signed p w role.2.2 role.2.1 (gridOf p.schedule (role.1 == "fails")) grid r) :
    Bound p w role (some (.raw role.1 w none grid)) (some (.certified r)) ⟨none, grid⟩ :=
  ⟨rfl, r, rfl, h.names.1, let ⟨dg, hc⟩ := h.2; ⟨dg, r.head, hc, h.1, hc.1⟩⟩

/-- The log's entry of a certified record. -/
def entryOf (p : NetworkVerifier.RowsAudit.Params) (r : Certified) : Entry :=
  ⟨r.certificate.keyId, p.session, r.certificate.link, r.certificate.direction, r.certificate.window, r.salt, r.head⟩

/-- An attester that saw `seen` and `arrived` and signed the records `cert`. -/
def attester (p : NetworkVerifier.RowsAudit.Params) (seen : List (Seen (wire p))) (arrived : ℕ → RawGrid)
    (cert : ℕ → Fin 3 → Certified) : RowsAttester p where
  seen := seen
  log := (List.range p.windows).flatMap fun w => (List.finRange 3).map fun k => entryOf p (cert w k)
  arrived := arrived

/-- The link's own egress. -/
def out (p : NetworkVerifier.RowsAudit.Params) : Fin (wire p).egress.size := ⟨0, by simp [wire]⟩

/-- **Completeness, rows check**: an attester that signs what it saw meets `rows_sound`'s premises, and is accepted where the
rows audit passes. -/
theorem rows_complete {seen : List (Seen (wire p))} {arrived fa : ℕ → RawGrid} {cert : ℕ → Fin 3 → Certified}
    {sm : NetworkAttester.Rows.Summary} (length : seen.length = buckets (wire p))
    (padded : ∀ x ∈ seen, ∀ ℓ s f, x.rows ℓ s = some f → f.length = 8 * p.schedule.cellBytes)
    (status : ∀ x ∈ seen, ∀ κ, x.status κ = NetTiming.Status.complete)
    (signed : ∀ w < p.windows, Signed p w .ingress p.link (gridOf p.schedule false) (arrived w) (cert w 0) ∧
      Signed p w .egress p.link (gridOf p.schedule false) ((attester p seen arrived cert).grid (out p) w) (cert w 1) ∧
      Signed p w .egress (p.link ++ "-fails") (gridOf p.schedule true) (fa w) (cert w 2))
    (audit : NetworkAttester.Rows.audit (rowsParams p.schedule) (attester p seen arrived cert).ingress
      ((Array.range p.windows).map fun w => ⟨none, (attester p seen arrived cert).grid (out p) w⟩)
      ((Array.range p.windows).map fun w => ⟨none, fa w⟩) = .ok sm) :
    ∃ c, (∃ pub prof, rowsCheck p c () = .accept pub prof) ∧ (attester p seen arrived cert).Honest ∧
      ¬ (attester p seen arrived cert).Forged (Shown (certifiedOf c)) := by
  set D := attester p seen arrived cert with hD
  let c := published p.windows (fun w k => ![.raw "requests" w none (arrived w), .raw "responses" w none (D.grid (out p) w),
    .raw "fails" w none (fa w)] k) cert
  have entry : ∀ e ∈ D.log, ∃ w < p.windows, ∃ k, e = entryOf p (cert w k) := by
    intro e he
    simp only [hD, attester, List.mem_flatMap, List.mem_range, List.mem_map, List.mem_finRange, true_and] at he
    obtain ⟨w, hw, k, rfl⟩ := he
    exact ⟨w, hw, k, rfl⟩
  have every : ∀ w < p.windows, ∀ k, ∃ d l g grid, Signed p w d l g grid (cert w k) := fun w hw k => match k with
    | 0 => ⟨_, _, _, _, (signed w hw).1⟩
    | 1 => ⟨_, _, _, _, (signed w hw).2.1⟩
    | 2 => ⟨_, _, _, _, (signed w hw).2.2⟩
  have fails_ne : p.link ++ "-fails" ≠ p.link := fun h => by simpa using congrArg String.length h
  -- the log's entry for one direction of the link at a window is that window's record
  have which : ∀ e ∈ D.log, e.link = p.link → ∀ w < p.windows, e.window = ((w : ℕ) : Int) →
      (e.direction = .ingress ∧ e.head = (cert w 0).head) ∨ (e.direction = .egress ∧ e.head = (cert w 1).head) := by
    intro e he hl w _ hw'
    obtain ⟨w', hw, k, rfl⟩ := entry e he
    obtain ⟨h0, h1, h2⟩ := signed w' hw
    match k with
    | 0 =>
      obtain rfl : w' = w := by have := h0.names.2.2.2.2; simp only [entryOf, this] at hw'; exact_mod_cast hw'
      exact .inl ⟨h0.names.2.2.1, rfl⟩
    | 1 =>
      obtain rfl : w' = w := by have := h1.names.2.2.2.2; simp only [entryOf, this] at hw'; exact_mod_cast hw'
      exact .inr ⟨h1.names.2.2.1, rfl⟩
    | 2 => exact (fails_ne (h2.names.2.2.2.1.symm.trans hl)).elim
  refine ⟨c, rows_accepts_iff.mpr ⟨D.ingress, _, _, ⟨by simp [c, published], ⟨by simp [RowsAttester.ingress], fun w hw => ?_⟩,
    ⟨by simp, fun w hw => ?_⟩, ⟨by simp, fun w hw => ?_⟩⟩, sm, audit⟩, ⟨⟨length, padded, ?_, ?_⟩, ?_⟩,
    Attester.not_forged.2 ?_⟩
  · obtain ⟨h1, h2⟩ := published_get (raw := _) (cert := cert) hw 0
    simp only [RowsAttester.ingress, Array.getElem_map, Array.getElem_range]
    exact (show c.records[6 * w]? = _ from h1) ▸ (show c.records[6 * w + 1]? = _ from h2) ▸
      Signed.bound (role := ("requests", p.link, .ingress)) (signed w hw).1
  · obtain ⟨h1, h2⟩ := published_get (raw := _) (cert := cert) hw 1
    simp only [Array.getElem_map, Array.getElem_range]
    exact (show c.records[6 * w + 2]? = _ from h1) ▸ (show c.records[6 * w + 3]? = _ from h2) ▸
      Signed.bound (role := ("responses", p.link, .egress)) (signed w hw).2.1
  · obtain ⟨h1, h2⟩ := published_get (raw := _) (cert := cert) hw 2
    simp only [Array.getElem_map, Array.getElem_range]
    exact (show c.records[6 * w + 4]? = _ from h1) ▸ (show c.records[6 * w + 5]? = _ from h2) ▸
      Signed.bound (role := ("fails", p.link ++ "-fails", .egress)) (signed w hw).2.2
  · intro e he
    obtain ⟨w, hw, k, rfl⟩ := entry e he
    obtain ⟨d, l, g, grid, h⟩ := every w hw k
    exact h.names.1.2.1.trans h.names.2.2.2.1.symm
  · intro e he _ κ hκ w hw hwin
    refine ⟨fun _ i _ x hx => status x (List.mem_of_getElem? hx) κ, ?_⟩
    rintro ℓ rfl
    rw [boundary_wire.1] at hκ
    obtain ⟨hd, hl⟩ := Prod.mk.inj hκ
    obtain ⟨hd', -⟩ | ⟨-, hh⟩ := which e he hl w hw hwin
    · rw [hd] at hd'; cases hd'
    obtain rfl : ℓ = out p := by ext; have := ℓ.2; simp [wire, out] at this ⊢; omega
    have h := (signed w hw).2.1
    exact ⟨p.digest, true, by rw [hh, h.names.2.1]; exact h.1⟩
  · intro e he _ hd hl w hw hwin
    obtain ⟨-, hh⟩ | ⟨hd', -⟩ := which e he hl w hw hwin
    · have h := (signed w hw).1
      exact ⟨p.digest, true, by rw [hh, h.names.2.1]; exact h.1⟩
    · rw [hd] at hd'; cases hd'
  · rintro _ ⟨r, hr, rfl⟩ m hm _
    obtain ⟨w, hw, k, rfl⟩ : ∃ w < p.windows, ∃ k, r = cert w k := by
      obtain ⟨x, hx, hxr⟩ := Array.mem_filterMap.mp hr
      obtain ⟨i, hi, rfl⟩ := Array.mem_map.mp hx
      have hi : i < 6 * p.windows := by simpa using hi
      dsimp only at hxr
      by_cases h2 : i % 2 = 0
      · rw [ite_eq_left h2] at hxr
        generalize (⟨i % 6 / 2, _⟩ : Fin 3) = k at hxr
        match k with
        | 0 => cases hxr
        | 1 => cases hxr
        | 2 => cases hxr
      · rw [ite_eq_right h2] at hxr
        exact ⟨i / 6, by omega, _, (Option.some.inj hxr).symm⟩
    obtain ⟨d, l, g, grid, -, dg, hc⟩ := every w hw k
    refine ⟨entryOf p (cert w k), ?_, dg, hc.1, ?_⟩
    · simp only [hD, attester, List.mem_flatMap, List.mem_range, List.mem_map, List.mem_finRange, true_and]
      exact ⟨w, hw, k, rfl⟩
    · rw [hc.2.1] at hm; exact hm

theorem uBE_window {w : ℕ} (hw : w < 2 ^ 64) : ∃ b, NetworkVerifier.uBE 8 (w : Int) "window" = .ok b := by
  have e : (2 : Int) ^ (8 * 8) = ((2 ^ 64 : ℕ) : Int) := by push_cast
  have h : (0 : Int) ≤ w ∧ (w : Int) < 2 ^ (8 * 8) := ⟨Int.natCast_nonneg w, by rw [e]; exact Int.ofNat_lt.mpr hw⟩
  exact ⟨_, ite_eq_left h⟩

theorem message_ok {I s g : ByteArray} {l : String} {d : Direction} {w : Int} {b : ByteArray} (hI : I.size = 16)
    (hs : s.size = 32) (hg : g.size = 64) (hb : NetworkVerifier.uBE 8 w "window" = .ok b) :
    ∃ m, certificateMessage I s l d w g = .ok m := by
  cases hx : NetworkVerifier.messageInput I s l d w g with
  | ok x => exact ⟨Flock.Sha512.hash x, by rw [certificateMessage, hx]; rfl⟩
  | error e =>
    exfalso
    unfold NetworkVerifier.messageInput at hx
    simp only [bind, Except.bind, pure, Except.pure] at hx
    split at hx
    · rename_i h; exact h hg
    rw [hb] at hx
    dsimp only at hx
    split at hx
    · rename_i h; exact h hs
    split at hx
    · rename_i h; exact h hI
    · cases hx

theorem key_exists : ∃ I seed k, Lms.key Lms.deployed I seed = .ok k :=
  ⟨_, .empty, Properties.CertifierDevice.Proofs.Lms.key_ok _ (rfl : (⟨Array.replicate 16 0⟩ : ByteArray).size = 16) .empty⟩

/-- **The key signs any 64-byte digest** for any link and window, at any leaf. -/
theorem authentic_exists {k : Lms.PrivateKey} {I seed : ByteArray} {q : ℕ} (hk : Lms.key Lms.deployed I seed = .ok k)
    (hq : q < 2 ^ 20) (lms : p.lms = Lms.deployed) (key : p.key = k.publicKey) (session : p.session.size = 32) {w : ℕ}
    (hw : w < 2 ^ 64) (d : Direction) (l : String) {g : ByteArray} (hg : g.size = 64) :
    ∃ sig, Authentic (wire p) ⟨k.I, l, d, w, g, sig⟩ := by
  obtain ⟨-, rfl, -, hI, -⟩ := Properties.CertifierDevice.Proofs.Lms.key_spec hk
  have hid : p.key.extract 0 16 = k.I := by
    rw [key, Lms.PrivateKey.publicKey]; exact ByteArray.extract_append_eq_left hI.symm
  obtain ⟨_, hb⟩ := uBE_window hw
  obtain ⟨m, hm⟩ := message_ok (l := l) (d := d) hI session hg hb
  obtain ⟨sig, hs⟩ := Properties.CertifierDevice.Proofs.Lms.lmsSigns 64 1 20 false Lms.deployed k.I seed k q m rfl hk hq
  obtain ⟨hv, hdec⟩ := Properties.CertifierDevice.Proofs.Lms.lmsCorrect 64 1 20 false Lms.deployed k.I seed k q m sig rfl
    hk hs
  exact ⟨sig.encode, hid.symm, m, hm, sig, by rw [show (wire p).lms = Lms.deployed from lms]; exact hdec,
    by rw [show (wire p).lms = Lms.deployed from lms, show (wire p).key = k.publicKey from key]; exact hv⟩

/-- **The key can sign any grid that has a head**: what `rows_complete` asks of a record exists. -/
theorem signed_exists {k : Lms.PrivateKey} {I seed : ByteArray} {q : ℕ} (hk : Lms.key Lms.deployed I seed = .ok k)
    (hq : q < 2 ^ 20) (lms : p.lms = Lms.deployed) (key : p.key = k.publicKey) (session : p.session.size = 32) {w : ℕ}
    (hw : w < 2 ^ 64) {d : Direction} {l : String} {g : NetworkVerifier.Check.Grid} {grid : RawGrid}
    (head : (recordHead l d w grid none g p.digest true >>= RecordHead.digest).toOption.isSome = true) (salt : ByteArray) :
    ∃ r, Signed p w d l g grid r := by
  cases hH : recordHead l d w grid none g p.digest true with
  | error _ => rw [hH] at head; cases head
  | ok H =>
    cases hd : H.digest with
    | error _ => rw [hH] at head; simp only [bind, Except.bind, hd] at head; cases head
    | ok dg =>
      obtain ⟨sig, hk', m, hm, hs⟩ := authentic_exists hk hq lms key session hw d l
        (show (certificateDigest salt dg).size = 64 from Bytes.hash_size _)
      exact ⟨⟨H, salt, ⟨k.I, l, d, w, certificateDigest salt dg, sig⟩⟩, hH, dg, hd, rfl, hk', rfl, rfl, rfl, m,
        by rw [← hk']; exact hm, hs⟩

/-! ## Two runs -/

namespace Runs

/-- One lane of one cell a bucket, one bucket's delay, two buckets. -/
def sched : NetworkVerifier.Period.Schedule where
  bucketMs := 1
  cellBytes := 10
  delay := 1
  egressCells := 1
  every := 1
  ingressBuckets := 1
  ingressCells := 1
  lanes := 1
  queue := 1
  slots := 1
  window := 2

/-- The schedule digest the two runs' heads name. -/
def dig : ByteArray := ⟨Array.replicate 64 0⟩

/-- Connection 1's cell: at bucket 0 its padding, at bucket 1 its response, the one byte `y`. -/
def cell (y : UInt8) (t : ℕ) : Cell := if t = 0 then Cell.pad 1 else ⟨.fin, 1, ⟨#[y]⟩⟩

/-- The responses record's grid. -/
def egGrid (y : UInt8) : RawGrid := bytesGrid (r := 1) 2 (fun t _ => some (bitsOfBytes ((cell y t).encode 10))) 0
/-- The requests record's grid: an empty request, ended in the bucket of its admission. -/
def inGrid : RawGrid := #[#[some (Cell.encode 10 ⟨.fin, 1, .empty⟩)], #[none]]
/-- The fails record's grid, empty. -/
def faGrid : RawGrid := #[#[none], #[none]]

theorem audited : ∀ b : Bool, (NetworkAttester.Rows.audit (rowsParams sched) #[⟨none, inGrid⟩]
    #[⟨none, egGrid b.toUInt8⟩] #[⟨none, faGrid⟩]).toOption.isSome = true := by decide +kernel

theorem heads : ∀ b : Bool,
    ((recordHead "warden" .ingress 0 inGrid none (gridOf sched false) dig true) >>= RecordHead.digest).toOption.isSome = true ∧
    ((recordHead "warden" .egress 0 (egGrid b.toUInt8) none (gridOf sched false) dig true) >>= RecordHead.digest).toOption.isSome = true ∧
    ((recordHead "warden-fails" .egress 0 faGrid none (gridOf sched true) dig true) >>= RecordHead.digest).toOption.isSome = true := by
  decide +kernel

theorem lengths : ∀ b : Bool, ∀ t < 2, (bitsOfBytes ((cell b.toUInt8 t).encode 10)).length = 8 * 10 := by decide +kernel

/-- The two runs' parameters, under `key`. -/
def params (key : ByteArray) : NetworkVerifier.RowsAudit.Params where
  key := key
  link := "warden"
  lms := Lms.deployed
  schedule := sched
  digest := dig
  session := ⟨Array.replicate 32 0⟩
  windows := 1

/-- The two buckets of the run that answers `y`. -/
def seenOf (key : ByteArray) (y : UInt8) : List (Seen (wire (params key))) :=
  (List.range 2).map fun t => ⟨fun _ _ => some (bitsOfBytes ((cell y t).encode 10)), 0, fun _ => .complete⟩

end Runs

open Runs

/-- **Two accepted honest runs under one key and schedule**, with different response bytes. -/
theorem two_runs : ∃ key, ∀ b : Bool, ∃ c, ∃ D : RowsAttester (params key),
    (∃ pub prof, rowsCheck (params key) c () = .accept pub prof) ∧ D.Honest ∧ ¬ D.Forged (Shown (certifiedOf c)) ∧
      D.seen = seenOf key b.toUInt8 := by
  obtain ⟨_, _, k, hk⟩ := key_exists
  refine ⟨k.publicKey, fun b => ?_⟩
  obtain ⟨h0, h1, h2⟩ := heads b
  obtain ⟨r0, s0⟩ := signed_exists (p := params k.publicKey) (q := 0) hk (by decide) rfl rfl rfl (by decide : 0 < 2 ^ 64) h0 dig
  obtain ⟨r1, s1⟩ := signed_exists (p := params k.publicKey) (q := 1) hk (by decide) rfl rfl rfl (by decide : 0 < 2 ^ 64) h1 dig
  obtain ⟨r2, s2⟩ := signed_exists (p := params k.publicKey) (q := 2) hk (by decide) rfl rfl rfl (by decide : 0 < 2 ^ 64) h2 dig
  have grid : (attester (params k.publicKey) (seenOf k.publicKey b.toUInt8) (fun _ => inGrid) fun _ => ![r0, r1, r2]).grid
      (out _) 0 = egGrid b.toUInt8 := by
    unfold Attester.grid egGrid bytesGrid
    refine Array.map_congr_left fun i hi => ?_
    have hi : i < (wire (params k.publicKey)).grid.buckets := by simpa using hi
    have hi : i < 2 := hi
    have : (attester (params k.publicKey) (seenOf k.publicKey b.toUInt8) (fun _ => inGrid) fun _ => ![r0, r1, r2]).row
        (out _) (0 * 2 + i) = fun _ => some (bitsOfBytes ((cell b.toUInt8 (0 * 2 + i)).encode 10)) := by
      have : (seenOf k.publicKey b.toUInt8)[0 * 2 + i]? =
          some ⟨fun _ _ => some (bitsOfBytes ((cell b.toUInt8 (0 * 2 + i)).encode 10)), 0, fun _ => .complete⟩ := by
        rw [seenOf, List.getElem?_map, List.getElem?_range (by omega)]; rfl
      exact (attester (params k.publicKey) (seenOf k.publicKey b.toUInt8) (fun _ => inGrid)
        fun _ => ![r0, r1, r2]).toAttester.row_seen this _
    exact congrArg (fun r => (List.ofFn r).toArray.map (·.map NetworkVerifier.Check.bytesOfBits)) this
  obtain ⟨sm, hsm⟩ : ∃ sm, NetworkAttester.Rows.audit (rowsParams sched) #[⟨none, inGrid⟩] #[⟨none, egGrid b.toUInt8⟩]
      #[⟨none, faGrid⟩] = .ok sm := by
    have h := audited b
    cases hs : NetworkAttester.Rows.audit (rowsParams sched) _ _ _ with
    | error _ => rw [hs] at h; cases h
    | ok sm => exact ⟨sm, rfl⟩
  refine Exists.elim (rows_complete (p := params k.publicKey) (seen := seenOf k.publicKey b.toUInt8) (arrived := fun _ => inGrid)
    (fa := fun _ => faGrid) (cert := fun _ => ![r0, r1, r2]) (sm := sm) rfl ?_ ?_ ?_ ?_)
    fun c hc => ⟨c, _, hc.1, hc.2.1, hc.2.2, rfl⟩
  · intro x hx ℓ s f hf
    obtain ⟨t, ht, rfl⟩ := List.mem_map.mp hx
    obtain rfl := Option.some.inj hf
    exact lengths b t (List.mem_range.mp ht)
  · intro x hx κ
    obtain ⟨t, -, rfl⟩ := List.mem_map.mp hx
    rfl
  · intro w hw
    obtain rfl : w = 0 := Nat.lt_one_iff.mp hw
    rw [grid]
    exact ⟨s0, s1, s2⟩
  · simp only [RowsAttester.ingress]
    rw [show (Array.range (params k.publicKey).windows) = #[0] from rfl]
    simp only [List.map_toArray, List.map_cons, List.map_nil]
    rw [grid]
    exact hsm

/-- **No opening named beforehand gives `Relation` on every accept.** -/
theorem rows_not_relation : ∃ key, ∀ a, ∃ c, ∃ D : RowsAttester (params key),
    (∃ pub prof, rowsCheck (params key) c () = .accept pub prof) ∧ D.Honest ∧ ¬ D.Forged (Shown (certifiedOf c)) ∧
      ¬ Relation (wire (params key)) a D.seen := by
  obtain ⟨key, runs⟩ := two_runs
  refine ⟨key, fun a => ?_⟩
  by_contra hn
  push Not at hn
  have rel : ∀ b : Bool, Relation (wire (params key)) a (seenOf key b.toUInt8) := fun b => by
    obtain ⟨c, D, ok, h, u, e⟩ := runs b
    exact e ▸ hn c D ok h u
  obtain ⟨_, h0, -⟩ := rel false 1 (show 1 < 2 by decide)
  obtain ⟨_, h1, -⟩ := rel true 1 (show 1 < 2 by decide)
  have := congrFun ((h0 (out _)).trans (h1 (out _)).symm) ⟨0, show 0 < 1 by decide⟩
  simp only [seenOf, List.getElem_map, List.getElem_range, Option.some.injEq] at this
  exact absurd this (by decide +kernel)

/-! ## The other direction -/

namespace Runs

/-- An opening of the wire that declares one frame of ten bytes `0xff`, which is no cell. -/
def noCell : NetworkVerifier.Records.ByteEvidence := ⟨#[⟨[⟨⟨Array.replicate 10 255⟩, 0, 0⟩], #[⟨0, 1, by decide⟩]⟩]⟩

/-- That opening as the relation reads it, its payload as bits. -/
def noCellLink : NetworkVerifier.Check.LinkOpening := ⟨[⟨List.replicate 80 true, 0, 0⟩], #[⟨0, 1, by decide⟩]⟩

theorem noCell_eq : noCell.toEvidence = ⟨#[noCellLink]⟩ := by
  have h : bitsOfBytes ⟨Array.replicate 10 255⟩ = List.replicate 80 true := by decide +kernel
  simp [NetworkVerifier.Records.ByteEvidence.toEvidence, NetworkVerifier.Records.ByteLink.toLink,
    NetworkVerifier.Records.ByteFrame.toLogical, noCell, noCellLink, h]

/-- The declared traffic of `noCell`, as an attester with an empty log saw it. -/
def noCellAttester : RowsAttester (params .empty) where
  seen := (List.range 2).map fun t => ⟨fun ℓ => declaredRow _ ⟨#[noCellLink]⟩ ℓ t, 0, fun _ => .complete⟩
  log := []
  arrived := fun _ => inGrid

/-- Its one record, raw: a raw record names no direction, so it answers for both of the link's. -/
def noCellRecords : NetworkVerifier.Records.Commitment :=
  ⟨#[.raw "warden" 0 none (programGrid (wire (params .empty)) (fun _ => ⟨0, 1, by decide⟩) noCellLink.frames 0)],
    .empty⟩

end Runs

/-- A cell's first bit is 0: every kind's code is below 128. -/
theorem cellBits_head (c : Cell) : (cellBits p c)[0]? = some false := by
  obtain ⟨k, o, b⟩ := c
  have h : ∀ (x : UInt8) (l : ByteArray), bitsOfBytes (⟨#[x]⟩ ++ l) = bitsOfBytes ⟨#[x]⟩ ++ bitsOfBytes l := fun x l => by
    simp [bitsOfBytes, ByteArray.data_append]
  simp only [cellBits, Cell.encode, ByteArray.append_assoc, h]
  cases k <;> rfl

theorem noCell_fits : EvidenceFits (wire (params .empty)) ⟨#[noCellLink]⟩ := by
  refine ⟨rfl, fun l hl => ?_, fun l hl f hf => ?_⟩ <;> obtain rfl := List.mem_singleton.mp hl
  · rfl
  · obtain rfl := List.mem_singleton.mp hf
    exact List.length_replicate

/-- That unit's traffic is no lane schedule's: its frame is no cell. -/
theorem noCell_unscheduled : ¬ RowsRelation (params .empty) noCellAttester := by
  rintro ⟨s, data, -, hrow, -⟩
  obtain ⟨-, hl, hr, -⟩ := hrow 0 (show 0 < 2 by decide)
  have h := congrFun (hr (out _)) ⟨0, show 0 < 1 by decide⟩
  have e : declaredRow (wire (params .empty)) ⟨#[noCellLink]⟩ (out _) 0 ⟨0, show 0 < 1 by decide⟩ =
      some (List.replicate 80 true) := by decide +kernel
  replace h := e.symm.trans h
  unfold renderedRow at h
  cases hc : (bucketCells (params .empty) s data 0)[0]? with
  | none => rw [hc] at h; cases h
  | some c =>
    rw [hc] at h
    have := cellBits_head (p := params .empty) c
    rw [← Option.some.inj h] at this
    cases this

/-- **`Relation` does not give `RowsRelation`**: the records check accepts a unit whose frame is no cell. Its record is raw. -/
theorem relation_not_rows {eg ig : ByteArray} (digests : ParamsDigests (wire (params .empty)) eg ig) :
    (∃ pub prof, recordsCheck (wire (params .empty)) noCellRecords noCell = .accept pub prof) ∧ noCellAttester.Honest ∧
      ¬ noCellAttester.Forged (Shown (certifiedOf noCellRecords)) ∧ Relation (wire (params .empty)) noCell.toEvidence noCellAttester.seen ∧
      ¬ RowsRelation (params .empty) noCellAttester := by
  rw [noCell_eq]
  have rel : Relation (wire (params .empty)) ⟨#[noCellLink]⟩ noCellAttester.seen := fun t ht => by
    have ht : t < 2 := ht
    exact ⟨by simpa [noCellAttester] using ht, by simp [noCellAttester], by simp [noCellAttester]⟩
  refine ⟨records_accepts_iff.mpr ⟨noCell_eq ▸ noCell_fits, eg, ig, digests, fun l link hm w hw => ?_, fun l hl w hw => ?_⟩,
    ⟨⟨rfl, fun x hx ℓ s f hf => ?_, fun _ h => (nomatch h), fun _ h => (nomatch h)⟩, fun _ h => (nomatch h)⟩,
    fun ⟨_, _, _, ⟨_, hr, _⟩, _⟩ => ?_, rel, ?_⟩
  · rw [noCell_eq] at hm ⊢
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (List.mem_singleton.mp hm)
    obtain rfl : w = 0 := Nat.lt_one_iff.mp hw
    refine ⟨_, rfl, rfl, ⟨_, rfl, List.mem_singleton_self _, List.mem_singleton_self _, _, _, rfl, rfl, rfl, rfl⟩, fun syncs hs => ?_⟩
    have hd : Declares (W := 1) noCellLink (fun _ => ⟨0, 1, by decide⟩) := fun v => by
      obtain rfl : v = 0 := Subsingleton.elim _ _
      rfl
    obtain rfl := CheckProofs.declares_unique hd hs
    rfl
  · obtain rfl := List.mem_singleton.mp hl
    obtain rfl : w = 0 := Nat.lt_one_iff.mp hw
    exact ⟨_, rfl, rfl, trivial⟩
  · obtain ⟨t, -, rfl⟩ := List.mem_map.mp hx
    obtain ⟨k, hk, rfl⟩ := Properties.NetworkRecords.Program.expectedRow_frame hf
    rw [NetworkAttester.payloads, List.getElem?_eq_getElem hk]
    exact declared_length noCell_fits ℓ _ (List.getElem_mem hk)
  · exact absurd hr (by simp [certifiedOf, noCellRecords])
  · exact noCell_unscheduled

end Verity.Constructions.Network
