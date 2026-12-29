import Proofs.Certifier.Advice
import Proofs.Certifier.Ingress
import Proofs.Constructions.Network.Relation
import Proofs.Constructions.Network.Verifier
import Proofs.Properties.Certifier.Records.Program

/-!
# Network accounting: what an accepted records check establishes

`sound` is the link to the leak theorems' `NetTiming.Accepted` (through `relation_iff_accepted`), with error 0 and an
explicit SHA-512 collision as its alternative. `traffic` and `bits_out` read the relation as bits per link and unit.
`patterns_le`, `content_free` and `unsigned_any_key` say what it leaves open.
-/

set_option autoImplicit false

namespace Verity.Constructions.Network

open NetworkVerifier (Direction RecordHead certificateMessage certificateDigest messageInput recordHead)
open NetworkVerifier.Check (Params Certified Evidence LinkOpening)
open Properties.Certifier hiding Decodes
open Properties.Certifier.Bytes (messageInput_inj)
open Properties.Certifier.Tree (CF)
open Properties.NetworkRecords (ProgramRecords)

variable {p : Params} {a : Evidence}

/-! ## The seen traffic is the declared program's -/

/-- The certified records of a unit, as v4 reads them. -/
def certifiedOf (c : NetworkVerifier.Records.Commitment) : NetworkVerifier.Check.Commitment :=
  ⟨c.records.filterMap fun | .certified r => some r | _ => none, .empty⟩

/-- Every published record is signed. The check also accepts raw and committed records, which no key signs. -/
def AllCertified (c : NetworkVerifier.Records.Commitment) : Prop :=
  ∀ r ∈ c.records, ∃ r', r = .certified r'

theorem mem_certifiedOf {c : NetworkVerifier.Records.Commitment} {r : Certified}
    (h : NetworkVerifier.Records.Published.certified r ∈ c.records) : r ∈ (certifiedOf c).records.toList := by
  rw [Array.mem_toList_iff]
  exact Array.mem_filterMap.mpr ⟨_, h, rfl⟩

/-- **What an authentic certificate means at an honest attester**: it signed a record for that link and window, whose salted
digest the certificate names. Every check's soundness starts here. -/
theorem Attester.signed {D : Attester p} {X : ByteArray → Prop} (cf : CF X) (honest : D.Honest)
    {c : NetworkVerifier.Check.Certificate} (auth : Authentic p c) (own : D.Owns c) (short : c.link.toUTF8.size < 2 ^ 16)
    (here : ∀ x, messageInput c.keyId p.session c.link c.direction c.window c.digest = .ok x → X x)
    (there : ∀ e ∈ D.log, ∀ dg x, e.head.digest = .ok dg →
      messageInput e.keyId e.session e.link e.direction e.window (certificateDigest e.salt dg) = .ok x → X x) :
    ∃ e ∈ D.log, e.session = p.session ∧ e.direction = c.direction ∧ e.link = c.link ∧ e.window = (c.window : Int) ∧
      ∃ dg, e.head.digest = .ok dg ∧ c.digest = certificateDigest e.salt dg := by
  obtain ⟨-, m, hm, hs⟩ := auth
  obtain ⟨e, he, dg, hdg, hm'⟩ := own m hm hs
  obtain ⟨x, hx, rfl⟩ := certificateMessage_ok hm
  obtain ⟨x', hx', hxx⟩ := certificateMessage_ok hm'
  obtain rfl := cf _ _ (here x hx) (there e he dg x' hdg hx') hxx
  obtain ⟨-, h2, h3, h4, h5, h6⟩ := messageInput_inj hx hx' short (by rw [← honest.names e he]; exact link_short hdg)
  exact ⟨e, he, h2.symm, h4.symm, h3.symm, h5.symm, dg, hdg, h6⟩

/-- A verified certificate's head is the head of a record in the attester's log, for the same link and window. -/
theorem logged {D : Attester p} {c : NetworkVerifier.Records.Commitment} {eg : ByteArray}
    (cf : CF (D.Hashed (certifiedOf c) a eg)) (honest : D.Honest) (unforged : D.Unforged (certifiedOf c)) {d : Direction} {l : String}
    {w : ℕ} {r : Certified} {dg : ByteArray} (hr : NetworkVerifier.Records.Published.certified r ∈ c.records)
    (hl : r.head.link = l) (hv : Properties.NetworkRecords.CertificateVerifies p d l w r dg) :
    ∃ e ∈ D.log, e.session = p.session ∧ e.direction = d ∧ e.link = l ∧ e.window = (w : Int) ∧ e.head = r.head := by
  have hmem := mem_certifiedOf hr
  obtain ⟨hdg, hcd, -, hcl, hcdir, hcw, -⟩ := id hv
  obtain ⟨e, he, h1, h2, h3, h4, dg', hdg', h6⟩ := D.signed cf honest (authentic_of_verifies hv)
    (unforged r (Array.mem_toList_iff.mp hmem)) (by rw [hcl, ← hl]; exact link_short hdg)
    (fun x hx => .inl (.inl ⟨r, hmem, .inr (.inr hx)⟩)) (fun e he dg x hd hx => .inr (.inl ⟨e, he, .inr (.inr ⟨dg, hd, hx⟩)⟩))
  have hd := certificateDigest_inj cf (fun x hx => .inl (.inl ⟨r, hmem, .inr (.inl hx)⟩))
    (fun x hx => .inr (.inl ⟨e, he, .inr (.inl hx)⟩)) hdg hdg' (hcd.symm.trans h6)
  subst hd
  exact ⟨e, he, h1, h2.trans hcdir, h3.trans hcl, h4.trans (by rw [hcw]), (head_inj cf (fun x hx => .inl (.inl ⟨r, hmem, .inl hx⟩))
    (fun x hx => .inr (.inl ⟨e, he, .inl hx⟩)) hdg hdg').symm⟩

/-- **What a certified grid means at an honest attester**: the attester signed a record for that link and window whose head
is that grid's. Both checks' soundness goes through this. -/
theorem Certifies.logged {D : Attester p} {c : NetworkVerifier.Records.Commitment} {eg : ByteArray} {X : ByteArray → Prop}
    (cf : CF X) (sub : ∀ x, D.Hashed (certifiedOf c) a eg x → X x) (honest : D.Honest)
    (unforged : D.Unforged (certifiedOf c)) {d : Direction} {l : String} {w : ℕ} {g : NetworkVerifier.Check.Grid}
    {par : ByteArray} {grid : NetworkVerifier.Records.RawGrid} {st : Option String} {r : Certified}
    (hr : NetworkVerifier.Records.Published.certified r ∈ c.records) (hl : r.head.link = l)
    (h : Certifies p d l w g par grid st r)
    (heads : ∀ H, recordHead l d w grid st g par true = .ok H → ∀ x, HeadString H x → X x) :
    ∃ e ∈ D.log, e.session = p.session ∧ e.direction = d ∧ e.link = l ∧ e.window = (w : Int) ∧
      recordHead l d w grid st g par true = .ok e.head := by
  obtain ⟨dg, H, hcv, hH, hHd⟩ := h
  obtain ⟨e, he, hs, hd, hlk, hw, hhead⟩ :=
    Network.logged (fun x y hx hy => cf x y (sub x hx) (sub y hy)) honest unforged hr hl hcv
  have : H = r.head := head_inj cf (heads H hH) (fun x hx => sub x (.inl (.inl ⟨r, mem_certifiedOf hr, .inl hx⟩))) hHd hcv.1
  exact ⟨e, he, hs, hd, hlk, hw, by rw [hhead, ← this]; exact hH⟩

theorem Attester.row_seen (D : Attester p) {t : ℕ} {x : Seen p} (h : D.seen[t]? = some x) (ℓ : Fin p.egress.size) :
    D.row ℓ t = x.rows ℓ := by simp [Attester.row, h]

theorem Attester.Honest.row_length {D : Attester p} (h : D.Honest) {ℓ : Fin p.egress.size} {t : ℕ}
    {s : Fin p.grid.allocation} {f : List Bool} (hf : D.row ℓ t s = some f) : f.length = 8 * p.grid.frameBytes := by
  cases hx : D.seen[t]? with
  | none => simp [Attester.row, hx] at hf
  | some x =>
    rw [D.row_seen hx] at hf
    exact h.padded x (List.mem_of_getElem? hx) ℓ s f hf

/-- An opening that fits has a link for each egress link. -/
theorem declaredLink_getElem? (fit : EvidenceFits p a) (ℓ : Fin p.egress.size) :
    a.links[ℓ.1]? = some (declaredLink p a ℓ) := by
  have h : ℓ.1 < a.links.size := by rw [fit.1]; exact ℓ.2
  simp [declaredLink, Array.getD_eq_getD_getElem?, Array.getElem?_eq_getElem h]

theorem declared_length (fit : EvidenceFits p a) (ℓ : Fin p.egress.size) :
    ∀ f ∈ (declaredLink p a ℓ).frames, f.payload.length = 8 * p.grid.frameBytes :=
  fit.2.2 _ (Array.mem_toList_iff.mpr (Array.mem_of_getElem? (declaredLink_getElem? fit ℓ)))

/-- **The records check is sound**: an accepted signed unit's traffic is the declared program's, at an honest attester with
unforged signatures; error 0, or a named collision. -/
theorem sound {c : NetworkVerifier.Records.Commitment} {e : NetworkVerifier.Records.ByteEvidence}
    {pub : Unit} {prof : NetworkVerifier.Check.Profile} (ok : recordsCheck p c e = .accept pub prof)
    (signed : AllCertified c) {D : Attester p} (honest : D.Honest) (unforged : D.Unforged (certifiedOf c)) :
    Relation p e.toEvidence D.seen ∨ ∃ eg ig, ParamsDigests p eg ig ∧
      Collides (D.Hashed (certifiedOf c) e.toEvidence eg) (D.Hashed (certifiedOf c) e.toEvidence eg) := by
  obtain ⟨fit, eg, ig, hpd, hE, hI⟩ := records_accepts_iff.mp ⟨pub, prof, ok⟩
  by_cases hc : Collides (D.Hashed (certifiedOf c) e.toEvidence eg) (D.Hashed (certifiedOf c) e.toEvidence eg)
  · exact .inr ⟨eg, ig, hpd, hc⟩
  have cf : CF (D.Hashed (certifiedOf c) e.toEvidence eg) := collisionFree hc
  refine .inl fun t ht => ?_
  have hT : 0 < p.grid.buckets := Nat.pos_of_ne_zero fun h => by simp [buckets, h] at ht
  have hw : t / p.grid.buckets < p.windows := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact ht)
  have hi : t % p.grid.buckets < p.grid.buckets := Nat.mod_lt _ hT
  have hti : t / p.grid.buckets * p.grid.buckets + t % p.grid.buckets = t := by
    rw [Nat.mul_comm]; exact Nat.div_add_mod _ _
  have hlen : t < D.seen.length := honest.length ▸ ht
  have hseen : D.seen[t]? = some D.seen[t] := List.getElem?_eq_getElem hlen
  -- what one record of link `κ` gives: a truthful head whose status is complete
  have one : ∀ {d l r}, Properties.NetworkRecords.recordsAt c d l (t / p.grid.buckets) = [r] →
      Properties.NetworkRecords.Complete r → ∃ r', r = .certified r' ∧ .certified r' ∈ c.records ∧
        r'.head.link = l ∧ r'.head.status = none := by
    intro d l r hR hC
    have hmem : r ∈ Properties.NetworkRecords.recordsAt c d l (t / p.grid.buckets) := hR ▸ List.mem_singleton_self r
    obtain ⟨hm, hn⟩ := List.mem_filter.mp hmem
    obtain ⟨r', rfl⟩ := signed r (Array.mem_toList_iff.mp hm)
    simp only [decide_eq_true_eq] at hn
    exact ⟨r', rfl, Array.mem_toList_iff.mp hm, hn.2.1, hC.1⟩
  refine ⟨hlen, fun ℓ => ?_, fun κ => ?_⟩
  · obtain ⟨r, hR, hC, -, hP⟩ := hE _ _ (zip_index fit ℓ (declaredLink_getElem? fit ℓ)) _ hw
    obtain ⟨r, rfl, hm, hl, hst⟩ := one hR hC
    have hdecl := CheckProofs.declares_declared (fit.2.1 _ (Array.mem_toList_iff.mpr
      (Array.mem_of_getElem? (declaredLink_getElem? fit ℓ))))
    have hzip := zip_index fit ℓ (declaredLink_getElem? fit ℓ)
    obtain ⟨en, hen, hs, hdir, hlk, hwin, hH⟩ := (certifiesProgram_iff.mp (hP _ hdecl)).logged cf (fun _ h => h) honest
      unforged hm hl fun H hH x hx => .inl (.inr ⟨_, _, hzip, _, hw, _, hdecl, .inr ⟨H, hH, hx⟩⟩)
    obtain ⟨-, hgrid⟩ := honest.truthful en hen hs (Fin.castAdd _ ℓ) (by simp [boundary, hdir, hlk]) _ hw hwin
    obtain ⟨par, dl, hrec⟩ := hgrid ℓ rfl
    obtain ⟨hgg, -⟩ := GridProofs.recordHead_grid_inj cf hrec hH
      (fun x hx => .inr (.inr ⟨ℓ, _, hw, hx⟩))
      (fun x hx => .inl (.inr ⟨_, _, hzip, _, hw, _, hdecl, .inl hx⟩))
    have := GridProofs.bytesGrid_inj hgg (fun u s f hf => ?_) (fun u s f hf => ?_) _ hi
    · rw [hti] at this
      exact (D.row_seen hseen ℓ).symm.trans this
    · have := honest.row_length hf; omega
    · obtain ⟨k, hk, rfl⟩ := Properties.NetworkRecords.Program.expectedRow_frame hf
      rw [NetworkAttester.payloads, List.getElem?_eq_getElem hk]
      simp [declared_length fit ℓ _ (List.getElem_mem hk)]
  · have key : ∀ {d l r dg}, Properties.NetworkRecords.recordsAt c d l (t / p.grid.buckets) = [.certified r] →
        .certified r ∈ c.records → r.head.link = l → r.head.status = none →
        Properties.NetworkRecords.CertificateVerifies p d l (t / p.grid.buckets) r dg → (d, l) = boundary p κ →
        D.seen[t].status κ = .complete := by
      intro d l r dg _ hm hl hst hcv hb
      obtain ⟨en, hen, hs, hdir, hlk, hwin, hhead⟩ := logged cf honest unforged hm hl hcv
      exact (honest.truthful en hen hs κ (by rw [hdir, hlk, hb]) _ hw hwin).1 (hhead ▸ hst) _ hi _ (by rw [hti]; exact hseen)
    induction κ using Fin.addCases with
    | left ℓ =>
      obtain ⟨r, hR, hC, -, hP⟩ := hE _ _ (zip_index fit ℓ (declaredLink_getElem? fit ℓ)) _ hw
      obtain ⟨r, rfl, hm, hl, hst⟩ := one hR hC
      obtain ⟨dg, -, hcv, -⟩ := hP _ (CheckProofs.declares_declared (fit.2.1 _ (Array.mem_toList_iff.mpr
        (Array.mem_of_getElem? (declaredLink_getElem? fit ℓ)))))
      exact key hR hm hl hst hcv (by simp [boundary])
    | right ℓ =>
      obtain ⟨r, hR, hC, hH⟩ := hI p.ingress[ℓ] (by simp) _ hw
      obtain ⟨r, rfl, hm, hl, hst⟩ := one hR hC
      obtain ⟨dg, hcv, -⟩ := hH
      exact key hR hm hl hst hcv (by simp [boundary])

/-! ## What the relation bounds -/

theorem ofFn_prefix {α : Type} {S n : ℕ} (hn : n ≤ S) (g : ℕ → α) :
    (List.ofFn fun s : Fin S => if s.1 < n then some (g s.1) else none).filterMap id = (List.range n).map g := by
  have h1 : (List.ofFn fun s : Fin S => if s.1 < n then some (g s.1) else none) =
      (List.range S).map fun s => if s < n then some (g s) else none := by
    rw [List.ofFn_eq_map, ← List.map_coe_finRange_eq_range, List.map_map]; rfl
  obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le hn
  rw [h1, List.range_add, List.map_append, List.filterMap_append, List.map_map]
  have h2 : ((List.range m).map ((fun s => if s < n then some (g s) else none) ∘ fun x => n + x)).filterMap id = [] := by
    simp
  have h3 : ((List.range n).map fun s => if s < n then some (g s) else none) = (List.range n).map (some ∘ g) :=
    List.map_congr_left fun s hs => by simp [List.mem_range.mp hs]
  rw [h2, h3, List.append_nil, List.filterMap_map]
  simp

/-- How many frames the declared schedule releases on link `ℓ` in bucket `u`. -/
def releases (p : Params) (a : Evidence) (ℓ : Fin p.egress.size) (u : ℕ) : ℕ :=
  NetworkAttester.released p.grid.allocation (NetworkAttester.enqueued p.grid.buckets p.windows
    (Properties.Certifier.declared p.windows (declaredLink p a ℓ)) (declaredLink p a ℓ).frames) u

theorem releases_le (ℓ : Fin p.egress.size) (u : ℕ) : releases p a ℓ u ≤ p.grid.allocation :=
  Nat.lt_succ_iff.mp (Fin.isLt _)

theorem sum_releases_le (ℓ : Fin p.egress.size) (u : ℕ) :
    ((List.range u).map (releases p a ℓ)).sum ≤ (declaredLink p a ℓ).frames.length := by
  have h := Properties.NetworkRecords.Program.queue_add p.grid.allocation (NetworkAttester.enqueued p.grid.buckets
    p.windows (Properties.Certifier.declared p.windows (declaredLink p a ℓ)) (declaredLink p a ℓ).frames) u
  have h' := Properties.NetworkRecords.Program.sum_enqueued_le p.grid.buckets p.windows
    (Properties.Certifier.declared p.windows (declaredLink p a ℓ)) (declaredLink p a ℓ).frames u
  unfold releases
  omega

/-- The declared row at bucket `u`, slot by slot. -/
theorem declaredRow_eq (ℓ : Fin p.egress.size) (u : ℕ) : declaredRow p a ℓ u = fun s : Fin p.grid.allocation =>
    if s.1 < releases p a ℓ u then
      some (NetworkAttester.payloads (declaredLink p a ℓ).frames (((List.range u).map (releases p a ℓ)).sum + s.1))
    else none := by
  funext s
  simp only [declaredRow, NetworkAttester.expectedRow, NetworkAttester.fifoGrid, NetworkAttester.fill]
  rw [Properties.NetworkRecords.Program.offset_last (NetworkAttester.released p.grid.allocation _)]
  rfl

/-- The declared row at bucket `u`: the next frames in the declared order, after those released before it. -/
theorem rowFrames_declared (ℓ : Fin p.egress.size) (u : ℕ) : NetTiming.rowFrames (declaredRow p a ℓ u) =
    (((declaredLink p a ℓ).frames.map (·.payload)).drop ((List.range u).map (releases p a ℓ)).sum).take
      (releases p a ℓ u) := by
  have hs := sum_releases_le (a := a) ℓ (u + 1)
  rw [List.range_succ, List.map_append, List.sum_append] at hs
  simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Nat.add_zero] at hs
  rw [NetTiming.rowFrames, declaredRow_eq, ofFn_prefix (releases_le ℓ u) fun s =>
    NetworkAttester.payloads (declaredLink p a ℓ).frames (((List.range u).map (releases p a ℓ)).sum + s)]
  refine List.ext_getElem (by simp; omega) fun j h1 h2 => ?_
  simp only [List.length_map, List.length_range] at h1
  simp [NetworkAttester.payloads, List.getElem?_eq_getElem
    (show ((List.range u).map (releases p a ℓ)).sum + j < (declaredLink p a ℓ).frames.length by omega)]

/-- **What crossed an egress link is a prefix of its declared frames, in the declared order**: the first
`Σ_u releases` of them. -/
theorem traffic {seen : List (Seen p)} (h : Relation p a seen) (ℓ : Fin p.egress.size) :
    ∀ t ≤ buckets p, NetTiming.linkFrames (seen.take t) ℓ =
      ((declaredLink p a ℓ).frames.map (·.payload)).take ((List.range t).map (releases p a ℓ)).sum
  | 0, _ => by simp [NetTiming.linkFrames]
  | t + 1, ht => by
    obtain ⟨hl, hr, -⟩ := h t ht
    rw [NetTiming.linkFrames_take_succ _ _ hl, traffic h ℓ t (by omega), hr, rowFrames_declared, List.range_succ,
      List.map_append, List.sum_append, List.take_add]
    simp

/-- **Bits out, per link and unit**: the attester saw at most `8B` bits for each declared frame and for each of the
`W·T·r` slots. -/
theorem bits_out (fit : EvidenceFits p a) {seen : List (Seen p)} (h : Relation p a seen) (ℓ : Fin p.egress.size) :
    (NetTiming.linkFrames (seen.take (buckets p)) ℓ).flatten.length ≤
      min (declaredLink p a ℓ).frames.length (buckets p * p.grid.allocation) * (8 * p.grid.frameBytes) := by
  have hsum : ((List.range (buckets p)).map (releases p a ℓ)).sum ≤ buckets p * p.grid.allocation := by
    have := List.sum_le_length_nsmul ((List.range (buckets p)).map (releases p a ℓ)) p.grid.allocation (by
      simp only [List.mem_map]; rintro _ ⟨u, -, rfl⟩; exact releases_le ℓ u)
    simpa using this
  rw [traffic h ℓ _ le_rfl, List.length_flatten]
  refine (List.sum_le_length_nsmul _ (8 * p.grid.frameBytes) ?_).trans ?_
  · simp only [List.mem_map]
    rintro _ ⟨f, hf, rfl⟩
    obtain ⟨f', hf', rfl⟩ := List.mem_map.mp (List.mem_of_mem_take hf)
    exact (declared_length fit ℓ _ hf').le
  · have := sum_releases_le (a := a) ℓ (buckets p)
    rw [smul_eq_mul]
    refine Nat.mul_le_mul_right _ ?_
    simp only [List.length_map, List.length_take]
    omega

/-- From a finite set of openings with jitter below `J`, accepted runs show at most `#A · J^(W·T)` traffic patterns. The
advice is the whole opening, so this bounds no leak (`content_free`). -/
theorem patterns_le (A : Finset Evidence) (J : ℕ) :
    {seen : List (Seen p) | seen.length = buckets p ∧ (∀ x ∈ seen, x.jitter < J) ∧ ∃ a ∈ A, Relation p a seen}.encard ≤
      ((A.card * J ^ buckets p : ℕ) : ℕ∞) := by
  let P : NetTiming.EgressPrediction p.egress.size p.grid.allocation Unit A := ⟨fun t _ a ℓ => declaredRow p a.1 ℓ t⟩
  refine (Set.encard_le_encard ?_).trans ((NetTiming.encard_accSeqs_le_advice P (fun _ _ => ()) (buckets p) J).trans
    (by simp))
  rintro seen ⟨hl, hj, a, ha, h⟩
  exact ⟨hl, hj, ⟨a, ha⟩, relation_iff_accepted.mp h⟩

/-! ## What the relation does not bound -/

/-- An opening whose every link declares the one frame `y`, due at the sync `s`'s offset. -/
def oneFrame (p : Params) (s : NetworkAttester.ClockSync) (y : Fin (8 * p.grid.frameBytes) → Bool) : Evidence :=
  ⟨Array.replicate p.egress.size ⟨[⟨List.ofFn y, 0, 0⟩], Array.replicate p.windows s⟩⟩

theorem oneFrame_link (s : NetworkAttester.ClockSync) (y : Fin (8 * p.grid.frameBytes) → Bool) (ℓ : Fin p.egress.size) :
    declaredLink p (oneFrame p s y) ℓ = ⟨[⟨List.ofFn y, 0, 0⟩], Array.replicate p.windows s⟩ := by
  simp [declaredLink, oneFrame, Array.getD_eq_getD_getElem?]

/-- **Acceptance alone bounds no content.** Any `8B` bits can cross a link in a unit whose relation holds, under an opening
that fits: the records check asks that the traffic match the opening, and nothing of where the opening came from. -/
theorem content_free (ℓ : Fin p.egress.size) (s : NetworkAttester.ClockSync) (due : s.delta < buckets p)
    (slot : 0 < p.grid.allocation) :
    ∃ g : (Fin (8 * p.grid.frameBytes) → Bool) → List (Seen p), Function.Injective g ∧
      ∀ y, EvidenceFits p (oneFrame p s y) ∧ Relation p (oneFrame p s y) (g y) := by
  let g : (Fin (8 * p.grid.frameBytes) → Bool) → List (Seen p) := fun y =>
    (List.range (buckets p)).map fun t => ⟨fun ℓ => declaredRow p (oneFrame p s y) ℓ t, 0, fun _ => .complete⟩
  have rel : ∀ y, Relation p (oneFrame p s y) (g y) := fun y t ht => ⟨by simpa [g] using ht, by simp [g], by simp [g]⟩
  have one : ∀ y, ((List.range (buckets p)).map (releases p (oneFrame p s y) ℓ)).sum = 1 := by
    intro y
    have hle := sum_releases_le (a := oneFrame p s y) ℓ (buckets p)
    rw [oneFrame_link] at hle
    have hge : 1 ≤ releases p (oneFrame p s y) ℓ s.delta := by
      have hW : 0 < p.windows := Nat.pos_of_ne_zero fun h => by simp [buckets, h] at due
      have hd : Properties.Certifier.declared p.windows ⟨[⟨List.ofFn y, 0, 0⟩], Array.replicate p.windows s⟩ ⟨0, hW⟩ = s := by
        simp [Properties.Certifier.declared, Array.getD_eq_getD_getElem?, hW]
      have henq : NetworkAttester.enqueued p.grid.buckets p.windows (Properties.Certifier.declared p.windows
          ⟨[⟨List.ofFn y, 0, 0⟩], Array.replicate p.windows s⟩) [⟨List.ofFn y, 0, 0⟩] s.delta = 1 := by
        have : s.delta < p.windows * p.grid.buckets := due
        simp [NetworkAttester.enqueued, this, NetworkAttester.handingBuckets, NetworkAttester.handingFrom, hW,
          NetworkAttester.eligible, hd]
      unfold releases
      rw [oneFrame_link]
      simp only [NetworkAttester.released, henq]
      omega
    have := List.single_le_sum (l := (List.range (buckets p)).map (releases p (oneFrame p s y) ℓ)) (by simp) _
      (List.mem_map_of_mem (List.mem_range.mpr due))
    simp only [List.length_singleton] at hle
    omega
  refine ⟨g, fun y y' h => ?_, fun y => ⟨⟨by simp [oneFrame], ?_, ?_⟩, rel y⟩⟩
  · have e := traffic (rel y) ℓ _ le_rfl
    rw [h, traffic (rel y') ℓ _ le_rfl, one, one, oneFrame_link, oneFrame_link] at e
    exact (List.ofFn_injective (by simpa using e)).symm
  · intro link hl
    simp only [oneFrame, Array.toList_replicate, List.mem_replicate] at hl
    simp [hl.2]
  · intro link hl f hf
    simp only [oneFrame, Array.toList_replicate, List.mem_replicate] at hl
    rw [hl.2] at hf
    simp only [List.mem_singleton] at hf
    simp [hf]

/-- **An unsigned unit is accepted under any key**: where no published record is certified, the check reads no signature,
so nothing ties the records to the attester. `sound` therefore asks `AllCertified`. -/
theorem unsigned_any_key {c : NetworkVerifier.Records.Commitment} {e : NetworkVerifier.Records.ByteEvidence}
    (unsigned : ∀ r ∈ c.records, ∀ r', r ≠ .certified r') (key : ByteArray)
    (ok : ∃ pub prof, recordsCheck p c e = .accept pub prof) :
    ∃ pub prof, recordsCheck { p with key := key } c e = .accept pub prof := by
  rw [records_accepts_iff] at ok ⊢
  obtain ⟨fit, eg, ig, hpd, hE, hI⟩ := ok
  have mem : ∀ {d l w r}, Properties.NetworkRecords.recordsAt c d l w = [r] → r ∈ c.records := fun {d l w r} hR =>
    Array.mem_toList_iff.mp (List.mem_filter.mp (hR ▸ List.mem_singleton_self r :
      r ∈ Properties.NetworkRecords.recordsAt c d l w)).1
  refine ⟨fit, eg, ig, hpd, fun l link hm w hw => ?_, fun l hl w hw => ?_⟩
  · obtain ⟨r, hR, hC, hS, hP⟩ := hE l link hm w hw
    refine ⟨r, hR, hC, hS, fun syncs hs => ?_⟩
    cases r with
    | certified r' => exact absurd rfl (unsigned _ (mem hR) r')
    | raw => exact hP syncs hs
    | committed => exact hP syncs hs
  · obtain ⟨r, hR, hC, -⟩ := hI l hl w hw
    refine ⟨r, hR, hC, ?_⟩
    cases r with
    | certified r' => exact absurd rfl (unsigned _ (mem hR) r')
    | raw => trivial
    | committed => trivial

end Verity.Constructions.Network
