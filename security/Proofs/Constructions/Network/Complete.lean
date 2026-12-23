import Proofs.Constructions.Network.Sound
import Proofs.Properties.Certifier.Records.Instance

/-!
# Network accounting: honest runs are accepted

For the records check an honest certified unit is accepted (`complete`), and `witness` is one whose premises hold but for
the kernel's reading of its two parameters digests. For the period check `period_accepts_iff` is exact, and the accepted
periods shown in Lean have no execution phase (`period_witness`); one with a phase is the deployed tree's open
`RowsExecutionPhaseAccepted`.

These are statements of the checks on parsed values. That an honest run's bytes decode to them is not stated. It is not
out of reach: `Core.Protocol.answer` reads JSON with `Flock.JsonParse.parse`, which is total, and not `Lean.Json.parse`.
-/

set_option autoImplicit false

namespace Verity.Constructions.Network

open NetworkVerifier (recordHead)
open NetworkVerifier.Check (Params)
open Properties.Certifier
open Properties.NetworkRecords (CertificateVerifies recordsAt IngressRecord)

variable {p : Params}

/-- Where the relation holds, the grid the attester saw is the declared one. -/
theorem grid_eq {a : NetworkVerifier.Check.Evidence} {D : Device p} (rel : Relation p a D.seen) (ℓ : Fin p.egress.size)
    {w : ℕ} (hw : w < p.windows) :
    D.grid ℓ w = programGrid p (Properties.Certifier.declared p.windows (declaredLink p a ℓ)) (declaredLink p a ℓ).frames w := by
  unfold Device.grid programGrid bytesGrid
  refine Array.map_congr_left fun i hi => ?_
  have hi' : i < p.grid.buckets := by simpa using hi
  have ht : w * p.grid.buckets + i < buckets p := calc
    _ < (w + 1) * p.grid.buckets := by rw [Nat.add_mul]; omega
    _ ≤ _ := Nat.mul_le_mul_right _ hw
  obtain ⟨hl, hr, -⟩ := rel _ ht
  rw [D.row_seen (List.getElem?_eq_getElem hl), hr]
  rfl

/-- **Completeness, records check.** The attester saw the declared traffic, the declared syncs are admitted, and every
phase has its one certified record, an egress one's head that of the grid the attester saw: the unit is accepted. -/
theorem complete {c : NetworkVerifier.Records.Commitment} {e : NetworkVerifier.Records.ByteEvidence} {D : Device p}
    {eg ig : ByteArray} (fit : EvidenceFits p e.toEvidence) (digests : ParamsDigests p eg ig)
    (rel : Relation p e.toEvidence D.seen)
    (egress : ∀ ℓ : Fin p.egress.size, ∀ w < p.windows, SyncAdmitted p e.toEvidence (declaredLink p e.toEvidence ℓ) w ∧
      ∃ r dg, recordsAt c .egress p.egress[ℓ] w = [.certified r] ∧ CertificateVerifies p .egress p.egress[ℓ] w r dg ∧
        recordHead p.egress[ℓ] .egress w (D.grid ℓ w) none p.grid eg true = .ok r.head)
    (ingress : ∀ l ∈ p.ingress.toList, ∀ w < p.windows, IngressRecord p c ig l w) :
    ∃ pub prof, recordsCheck p c e = .accept pub prof := by
  refine records_accepts_iff.mpr ⟨fit, eg, ig, digests, fun l link hm w hw => ?_, ingress⟩
  obtain ⟨i, hi, hz⟩ := List.getElem_of_mem hm
  have hiE : i < p.egress.size := by simp at hi; omega
  have hiL : i < e.toEvidence.links.size := by simp at hi; omega
  rw [List.getElem_zip] at hz
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj hz
  have hlink : e.toEvidence.links[i] = declaredLink p e.toEvidence ⟨i, hiE⟩ :=
    Option.some.inj ((Array.getElem?_eq_getElem hiL).symm.trans (declaredLink_getElem? fit ⟨i, hiE⟩))
  obtain ⟨sync, r, dg, hR, hcv, hrec⟩ := egress ⟨i, hiE⟩ w hw
  obtain ⟨-, -, -, hst, hdl, -⟩ := GridProofs.recordHead_head hrec
  simp only [Array.getElem_toList, hlink]
  refine ⟨.certified r, hR, ⟨hst, hdl⟩, sync, fun syncs hs => ?_⟩
  obtain rfl := CheckProofs.declares_unique hs (CheckProofs.declares_declared (fit.2.1 _ (Array.mem_toList_iff.mpr
    (Array.mem_of_getElem? (declaredLink_getElem? fit ⟨i, hiE⟩)))))
  exact ⟨dg, r.head, hcv, by rw [← grid_eq rel ⟨i, hiE⟩ hw]; exact hrec, hcv.1, .inl rfl⟩

/-- A unit the records check accepts, given that its parameters digests form: one empty egress link and one ingress link,
raw records. -/
theorem witness {eg ig : ByteArray} (digests : ParamsDigests Properties.NetworkRecords.Instance.p₀ eg ig) :
    ∃ pub prof, recordsCheck Properties.NetworkRecords.Instance.p₀ Properties.NetworkRecords.Instance.c₀
      Properties.NetworkRecords.Instance.e₀ = .accept pub prof :=
  Properties.NetworkRecords.Instance.accepted₀ digests

/-- **The records check accepts a unit in which nothing is signed**, given that the parameters digests form: `witness`'s
unit holds raw records alone, and its key is empty. -/
theorem unsigned_accepted {eg ig : ByteArray} (digests : ParamsDigests Properties.NetworkRecords.Instance.p₀ eg ig) :
    (∃ pub prof, recordsCheck Properties.NetworkRecords.Instance.p₀ Properties.NetworkRecords.Instance.c₀
      Properties.NetworkRecords.Instance.e₀ = .accept pub prof) ∧
      Properties.NetworkRecords.Instance.p₀.key = .empty ∧
      ∀ r ∈ Properties.NetworkRecords.Instance.c₀.records, ∀ r', r ≠ .certified r' :=
  ⟨witness digests, rfl, by simp [Properties.NetworkRecords.Instance.c₀]⟩

/-- A period the period check accepts: the deployed schedule form of two ticks, with no execution phase and no audit. -/
theorem period_witness : ∃ pub prof, periodCheck (Properties.NetworkPeriod.pairParams 0) ⟨#[], #[], .empty⟩ ⟨#[], #[], #[]⟩ =
    .accept pub prof :=
  Properties.NetworkPeriod.rowsOkHeld_honest

end Verity.Constructions.Network
