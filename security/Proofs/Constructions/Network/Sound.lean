import Proofs.Certifier.Advice
import Proofs.Certifier.Ingress
import Proofs.Constructions.Network.Relation
import Proofs.Constructions.Network.Verifier
import Proofs.Properties.Certifier.Records.Program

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

/-- A verified certificate's head is the head of a record in the attester's log, for the same link and window. -/
theorem logged {D : Device p} {c : NetworkVerifier.Records.Commitment} {eg : ByteArray}
    (cf : CF (D.Hashed (certifiedOf c) a eg)) (honest : D.Honest) (unforged : D.Unforged) {d : Direction} {l : String}
    {w : ℕ} {r : Certified} {dg : ByteArray} (hr : NetworkVerifier.Records.Published.certified r ∈ c.records)
    (hl : r.head.link = l) (hv : Properties.NetworkRecords.CertificateVerifies p d l w r dg) :
    ∃ e ∈ D.log, e.session = p.session ∧ e.direction = d ∧ e.link = l ∧ e.window = (w : Int) ∧ e.head = r.head := by
  obtain ⟨hdg, hcd, hk, hcl, hcdir, hcw, m, hm, hs⟩ := hv
  obtain ⟨e, he, dg', hdg', hm'⟩ := unforged m _ hs
  obtain ⟨x, hx, rfl⟩ := certificateMessage_ok hm
  obtain ⟨x', hx', hxx⟩ := certificateMessage_ok hm'
  have hmem := mem_certifiedOf hr
  have ex : x = x' := cf _ _ (.inl (.inl ⟨r, hmem, .inr (.inr (by rw [hk, hcl, hcdir, hcw, hcd]; exact hx))⟩))
    (.inr (.inl ⟨e, he, .inr (.inr ⟨dg', hdg', hx'⟩)⟩)) hxx
  subst ex
  obtain ⟨-, h2, h3, h4, h5, h6⟩ := messageInput_inj hx hx' (by rw [← hl]; exact link_short hdg)
    (by rw [← honest.names e he]; exact link_short hdg')
  have hd := certificateDigest_inj cf (fun x hx => .inl (.inl ⟨r, hmem, .inr (.inl hx)⟩))
    (fun x hx => .inr (.inl ⟨e, he, .inr (.inl hx)⟩)) hdg hdg' h6
  subst hd
  exact ⟨e, he, h2.symm, h4.symm, h3.symm, h5.symm, (head_inj cf (fun x hx => .inl (.inl ⟨r, hmem, .inl hx⟩))
    (fun x hx => .inr (.inl ⟨e, he, .inl hx⟩)) hdg hdg').symm⟩

theorem Device.row_seen (D : Device p) {t : ℕ} {x : Seen p} (h : D.seen[t]? = some x) (ℓ : Fin p.egress.size) :
    D.row ℓ t = x.rows ℓ := by simp [Device.row, h]

theorem Device.Honest.row_length {D : Device p} (h : D.Honest) {ℓ : Fin p.egress.size} {t : ℕ}
    {s : Fin p.grid.allocation} {f : List Bool} (hf : D.row ℓ t s = some f) : f.length = 8 * p.grid.frameBytes := by
  cases hx : D.seen[t]? with
  | none => simp [Device.row, hx] at hf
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

/-- **The missing link, for the records check: an accepted unit's traffic is the declared program's.** If the check
accepts, every published record is signed, the attester is honest and its signatures unforged, then at every bucket what
crossed each egress link is the declared schedule's row and every boundary link was complete; or two distinct strings
the check and the attester hash have one SHA-512 digest. Error 0. -/
theorem sound {c : NetworkVerifier.Records.Commitment} {e : NetworkVerifier.Records.ByteEvidence}
    {pub : Unit} {prof : NetworkVerifier.Check.Profile} (ok : recordsCheck p c e = .accept pub prof)
    (signed : AllCertified c) {D : Device p} (honest : D.Honest) (unforged : D.Unforged) :
    Relation p e.toEvidence D.seen ∨ ∃ eg ig, ParamsDigests p eg ig ∧ Collides (D.Hashed (certifiedOf c) e.toEvidence eg) := by
  obtain ⟨fit, eg, ig, hpd, hE, hI⟩ := records_accepts_iff.mp ⟨pub, prof, ok⟩
  by_cases hc : Collides (D.Hashed (certifiedOf c) e.toEvidence eg)
  · exact .inr ⟨eg, ig, hpd, hc⟩
  have cf : CF (D.Hashed (certifiedOf c) e.toEvidence eg) := fun x y hx hy h => by
    by_contra hne
    exact hc ⟨x, y, hx, hy, hne, h⟩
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
    obtain ⟨dg, H, hcv, hH, hHd, -⟩ := hP _ hdecl
    obtain ⟨en, hen, hs, hdir, hlk, hwin, hhead⟩ := logged cf honest unforged hm hl hcv
    have hzip := zip_index fit ℓ (declaredLink_getElem? fit ℓ)
    obtain ⟨-, hgrid⟩ := honest.truthful en hen hs (Fin.castAdd _ ℓ) (by simp [boundary, hdir, hlk]) _ hw hwin
    obtain ⟨par, dl, hrec⟩ := hgrid ℓ rfl
    have hHr : H = r.head := head_inj cf
      (fun x hx => .inl (.inr ⟨_, _, hzip, _, hw, _, hdecl, .inr ⟨H, hH, hx⟩⟩))
      (fun x hx => .inl (.inl ⟨r, mem_certifiedOf hm, .inl hx⟩)) hHd hcv.1
    rw [hhead, ← hHr] at hrec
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

/-- The declared row at bucket `u`: the next frames in the declared order, after those released before it. -/
theorem rowFrames_declared (ℓ : Fin p.egress.size) (u : ℕ) : NetTiming.rowFrames (declaredRow p a ℓ u) =
    (((declaredLink p a ℓ).frames.map (·.payload)).drop ((List.range u).map (releases p a ℓ)).sum).take
      (releases p a ℓ u) := by
  have hs := sum_releases_le (a := a) ℓ (u + 1)
  rw [List.range_succ, List.map_append, List.sum_append] at hs
  simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Nat.add_zero] at hs
  have h : declaredRow p a ℓ u = fun s : Fin p.grid.allocation => if s.1 < releases p a ℓ u then
      some (NetworkAttester.payloads (declaredLink p a ℓ).frames (((List.range u).map (releases p a ℓ)).sum + s.1))
        else none := by
    funext s
    simp only [declaredRow, NetworkAttester.expectedRow, NetworkAttester.fifoGrid, NetworkAttester.fill]
    rw [Properties.NetworkRecords.Program.offset_last (NetworkAttester.released p.grid.allocation _)]
    rfl
  rw [NetTiming.rowFrames, h, ofFn_prefix (releases_le ℓ u) fun s =>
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

/-- **Traffic that different openings explain**: from a finite set of openings with jitter classes below `J`, accepted
runs show at most `#A · J^(W·T)` traffic patterns. -/
theorem patterns_le (A : Finset Evidence) (J : ℕ) :
    {seen : List (Seen p) | seen.length = buckets p ∧ (∀ x ∈ seen, x.jitter < J) ∧ ∃ a ∈ A, Relation p a seen}.encard ≤
      ((A.card * J ^ buckets p : ℕ) : ℕ∞) := by
  let P : NetTiming.EgressPrediction p.egress.size p.grid.allocation Unit A := ⟨fun t _ a ℓ => declaredRow p a.1 ℓ t⟩
  refine (Set.encard_le_encard ?_).trans ((NetTiming.encard_accSeqs_le_advice P (fun _ _ => ()) (buckets p) J).trans
    (by simp))
  rintro seen ⟨hl, hj, a, ha, h⟩
  exact ⟨hl, hj, ⟨a, ha⟩, relation_iff_accepted.mp h⟩

end Verity.Constructions.Network
