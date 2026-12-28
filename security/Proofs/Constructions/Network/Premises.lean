import Proofs.Constructions.Network.Attested
import Proofs.Constructions.Network.Complete
import Proofs.Constructions.Network.RowsComplete

/-!
# Network accounting: the premises on the attester hold together

`attested_sound` and `attested_sound_direct` take premises on the attester and the published records. `premises_met` is a
signed unit the deployed check accepts at which all of them hold, given that the unit's two parameters digests form, and
`premises_met_run` an accepted run of the graph on it.
-/

set_option autoImplicit false
set_option maxRecDepth 20000

namespace Verity.Constructions.Network

open NetworkVerifier (RecordHead recordHead uBE)
open NetworkVerifier.Check (Certified)
open Properties.Certifier hiding Decodes recordsOf
open Properties.Certifier.Bytes
open Properties.NetworkRecords (recordsAt)
open Runs

/-- The counts' loop succeeds from any bytes so far where it succeeds from some. -/
theorem forIn_isOk {f : Int → ByteArray → Except String (ForInStep ByteArray)}
    (hf : ∀ n s, f n s = (uBE 4 n "count").map fun v => .yield (s ++ v)) :
    ∀ (ns : List Int) (a b y : ByteArray), forIn ns a f = .ok y → ∃ z, forIn ns b f = .ok z
  | [], _, b, _, _ => ⟨b, rfl⟩
  | n :: ns, a, b, y, h => by
    rw [List.forIn_cons] at h ⊢
    rw [hf] at h ⊢
    cases hv : uBE 4 n "count" with
    | error _ => rw [hv] at h; cases h
    | ok v => rw [hv] at h; exact forIn_isOk hf ns (a ++ v) (b ++ v) y h

/-- A head encodes under any 64 bytes of parameters where it encodes under some. -/
theorem encode_parameters {h : RecordHead} {eg x : ByteArray} (size : eg.size = 64) (ok : h.encode = .ok x) :
    ∃ y, ({ h with parameters := eg } : RecordHead).encode = .ok y := by
  obtain ⟨-, -, hroot, -⟩ := encode_view ok
  unfold RecordHead.encode at ok ⊢
  simp only [bind, Except.bind, pure, Except.pure] at ok ⊢
  split at ok
  · cases ok
  rename_i hc
  split at ok
  · cases ok
  rw [ite_eq_right hc, ite_eq_right (by simp [NetworkVerifier.digestBytes, size, hroot])]
  repeat' (split at ok; · cases ok)
  rename_i hy
  rw [← Array.forIn_toList] at hy
  simp only [*]
  obtain ⟨z, hz⟩ := forIn_isOk (fun n s => by cases uBE 4 n "count" <;> rfl) _ _ _ _ hy
  rw [← Array.forIn_toList]
  erw [hz]
  exact ⟨_, rfl⟩

/-- A head's digest forms under any 64 bytes of parameters where it forms under some. -/
theorem digest_parameters {h : RecordHead} {eg : ByteArray} (size : eg.size = 64) (ok : h.digest.toOption.isSome = true) :
    ({ h with parameters := eg } : RecordHead).digest.toOption.isSome = true := by
  cases hd : h.digest with
  | error _ => rw [hd] at ok; cases ok
  | ok dg =>
    obtain ⟨enc, -, he, -, -⟩ := digest_ok hd
    obtain ⟨y, hy⟩ := encode_parameters size he
    obtain ⟨x, -, hx⟩ := Properties.Identity.taggedSha512_of (tag := NetworkVerifier.recordTag) (by decide +kernel)
      (by decide +kernel) (encode_size hy)
    have : ({ h with parameters := eg } : RecordHead).digest = .ok (Flock.Sha512.hash x) := by
      unfold RecordHead.digest
      rw [hy]
      exact hx
    rw [this]
    rfl

/-- The same of a grid's head and its digest. -/
theorem head_parameters {l : String} {d : NetworkVerifier.Direction} {w : Int} {grid : NetworkVerifier.Records.RawGrid}
    {st : Option String} {g : NetworkVerifier.Check.Grid} {par eg : ByteArray} {dl : Bool} (size : eg.size = 64)
    (ok : (recordHead l d w grid st g par dl >>= RecordHead.digest).toOption.isSome = true) :
    (recordHead l d w grid st g eg dl >>= RecordHead.digest).toOption.isSome = true := by
  unfold recordHead at ok ⊢
  simp only [bind, Except.bind, pure, Except.pure] at ok ⊢
  cases hf : NetworkVerifier.realFrames grid g with
  | error _ => rw [hf] at ok; cases ok
  | ok frames =>
    cases hr : NetworkVerifier.framesRoot frames g with
    | error _ => simp only [hf, hr] at ok; cases ok
    | ok root =>
      simp only [hf, hr] at ok ⊢
      exact digest_parameters size ok

theorem parametersDigest_size {g : NetworkVerifier.Params} {ss : Option NetworkVerifier.SyncSet} {dg : ByteArray}
    (h : NetworkVerifier.parametersDigest g ss = .ok dg) : dg.size = 64 := by
  unfold NetworkVerifier.parametersDigest at h
  simp only [bind, Except.bind] at h
  split at h
  · cases h
  · obtain ⟨x, -, rfl⟩ := Properties.Identity.taggedSha512_ok.mp h
    exact hash_size x

theorem recordHead_grid {l : String} {d : NetworkVerifier.Direction} {w : Int} {grid : NetworkVerifier.Records.RawGrid}
    {st : Option String} {g : NetworkVerifier.Check.Grid} {par : ByteArray} {dl : Bool} {h : RecordHead}
    (ok : recordHead l d w grid st g par dl = .ok h) :
    h.buckets = g.buckets ∧ h.allocation = g.allocation ∧ h.frameBytes = g.frameBytes ∧ h.bucketMs = g.bucketMs := by
  unfold recordHead at ok
  simp only [bind, Except.bind, pure, Except.pure] at ok
  split at ok
  · cases ok
  split at ok
  · cases ok
  obtain rfl := Except.ok.inj ok
  exact ⟨rfl, rfl, rfl, rfl⟩

namespace Runs

/-- The unit's egress grid: the declared traffic of `noCell`. -/
def sentGrid : NetworkVerifier.Records.RawGrid :=
  programGrid (wire (params .empty)) (fun _ => ⟨0, 1, by decide⟩) noCellLink.frames 0

theorem sent_heads :
    (recordHead "warden" .egress 0 sentGrid none (NetworkVerifier.RowsAudit.gridOf sched false) dig true >>=
      RecordHead.digest).toOption.isSome = true ∧
    (recordHead "warden" .ingress 0 faGrid none (NetworkVerifier.RowsAudit.gridOf sched false) dig true >>=
      RecordHead.digest).toOption.isSome = true := by decide +kernel

/-- An attester that saw the declared traffic of `noCell` and signed the records `r₁` and `r₀`. -/
def signer (key : ByteArray) (r₁ r₀ : Certified) : Device (wire (params key)) where
  seen := (List.range 2).map fun t => ⟨fun ℓ => declaredRow _ ⟨#[noCellLink]⟩ ℓ t, 0, fun _ => .complete⟩
  log := [entryOf (params key) r₁, entryOf (params key) r₀]

end Runs

/-- **The premises hold together**: some key signs a unit of one egress and one ingress record that the deployed check
accepts, at an honest attester that signed both and saw the declared traffic. -/
theorem premises_met {eg ig : ByteArray} (digests : ParamsDigests (wire (params .empty)) eg ig) :
    ∃ key c, ∃ D : Device (wire (params key)), (∃ pub prof, recordsCheck (wire (params key)) c noCell = .accept pub prof) ∧
      D.Honest ∧ D.Signed c ∧ Relation (wire (params key)) noCell.toEvidence D.seen := by
  obtain ⟨k, hk⟩ := Properties.CertifierDevice.Proofs.Lms.key_ok Lms.deployed
    (show (⟨Array.replicate 16 0⟩ : ByteArray).size = 16 from rfl) .empty
  obtain ⟨-, hkI, -⟩ := Properties.CertifierDevice.Proofs.Lms.key_spec hk
  rw [← hkI] at hk
  have size : eg.size = 64 ∧ ig.size = 64 := ⟨parametersDigest_size digests.1, parametersDigest_size digests.2⟩
  obtain ⟨h₁, h₀⟩ := sent_heads
  obtain ⟨r₁, s₁⟩ := signed_exists (p := { params k.publicKey with digest := eg }) (q := 0) hk (by decide) rfl rfl rfl
    (by decide : 0 < 2 ^ 64) (head_parameters size.1 h₁) dig
  obtain ⟨r₀, s₀⟩ := signed_exists (p := { params k.publicKey with digest := ig }) (q := 1) hk (by decide) rfl rfl rfl
    (by decide : 0 < 2 ^ 64) (head_parameters size.2 h₀) dig
  have n₁ := s₁.names
  have n₀ := s₀.names
  have rel : Relation (wire (params k.publicKey)) noCell.toEvidence (signer k.publicKey r₁ r₀).seen := fun t ht => by
    rw [noCell_eq]
    have ht : t < 2 := ht
    exact ⟨by simpa [signer] using ht, by simp [signer], by simp [signer]⟩
  have one : ∀ ℓ : Fin (wire (params k.publicKey)).egress.size, ℓ = out (params k.publicKey) := fun ℓ =>
    Subsingleton.elim (α := Fin 1) _ _
  have grid : (signer k.publicKey r₁ r₀).grid (out _) 0 = sentGrid := by
    rw [grid_eq rel _ (show 0 < 1 by decide), noCell_eq]
    exact congrArg (fun f => programGrid (wire (params .empty)) f noCellLink.frames 0)
      (funext fun v => by obtain rfl : v = ⟨0, show 0 < 1 by decide⟩ := Subsingleton.elim (α := Fin 1) _ _; rfl)
  obtain ⟨dg₁, v₁⟩ := s₁.2
  obtain ⟨dg₀, v₀⟩ := s₀.2
  have at₁ : recordsAt ⟨#[.certified r₁, .certified r₀], .empty⟩ .egress "warden" 0 = [.certified r₁] := by
    simp [recordsAt, n₁.1.1, n₁.1.2.1, n₁.1.2.2, n₀.1.1]
  have at₀ : recordsAt ⟨#[.certified r₁, .certified r₀], .empty⟩ .ingress "warden" 0 = [.certified r₀] := by
    simp [recordsAt, n₀.1.1, n₀.1.2.1, n₀.1.2.2, n₁.1.1]
  have issued : ∀ {r : Certified} {d : NetworkVerifier.Direction} {dg : ByteArray}, entryOf (params k.publicKey) r ∈ (signer k.publicKey r₁ r₀).log →
      Properties.NetworkRecords.CertificateVerifies (wire (params k.publicKey)) d "warden" 0 r dg →
        (signer k.publicKey r₁ r₀).Issued r.certificate := fun he v =>
    ⟨_, he, rfl, rfl, rfl, rfl, rfl, _, v.1, v.2.1⟩
  refine ⟨k.publicKey, ⟨#[.certified r₁, .certified r₀], .empty⟩, signer k.publicKey r₁ r₀, ?_, ⟨rfl, ?_, ?_, ?_⟩, ?_, rel⟩
  · refine complete (noCell_eq ▸ noCell_fits) digests rel (fun ℓ w hw => ?_) (fun l hl w hw => ?_)
    · obtain rfl := one ℓ
      obtain rfl : w = 0 := Nat.lt_one_iff.mp hw
      rw [noCell_eq, grid]
      exact ⟨⟨_, rfl, List.mem_singleton_self _, List.mem_singleton_self _, _, _, rfl, rfl, rfl, rfl⟩, r₁, dg₁, at₁, v₁, s₁.1⟩
    · obtain rfl := List.mem_singleton.mp hl
      obtain rfl : w = 0 := Nat.lt_one_iff.mp hw
      obtain ⟨-, -, -, st, dl, par⟩ := GridProofs.recordHead_head s₀.1
      obtain ⟨T, r, B, τ⟩ := recordHead_grid s₀.1
      exact ⟨_, at₀, ⟨st, dl⟩, dg₀, v₀, T, r, B, τ, par⟩
  · intro x hx ℓ s f hf
    obtain ⟨t, -, rfl⟩ := List.mem_map.mp hx
    obtain ⟨j, hj, rfl⟩ := Properties.NetworkRecords.Program.expectedRow_frame hf
    rw [NetworkAttester.payloads, List.getElem?_eq_getElem hj]
    exact declared_length noCell_fits ℓ _ (List.getElem_mem hj)
  · intro e he
    rcases List.mem_cons.mp he with rfl | he
    · exact n₁.1.2.1.trans n₁.2.2.2.1.symm
    · obtain rfl := List.mem_singleton.mp he
      exact n₀.1.2.1.trans n₀.2.2.2.1.symm
  · intro e he _ κ hκ w hw _
    obtain rfl : w = 0 := Nat.lt_one_iff.mp hw
    refine ⟨fun _ i _ x hx => ?_, fun ℓ hℓ => ?_⟩
    · obtain ⟨t, -, rfl⟩ := List.mem_map.mp (List.mem_of_getElem? hx)
      rfl
    · obtain rfl := one ℓ
      subst hℓ
      rcases List.mem_cons.mp he with rfl | he
      · exact ⟨eg, true, by rw [grid, show (entryOf _ r₁).head.status = none from n₁.2.1]; exact s₁.1⟩
      · obtain rfl := List.mem_singleton.mp he
        have := congrArg Prod.fst hκ
        rw [show (boundary (wire (params k.publicKey)) (Fin.castAdd _ (out _))).1 = .egress by simp [boundary]] at this
        cases n₀.2.2.1.symm.trans this
  · intro r hr
    rcases List.mem_cons.mp (Array.mem_toList_iff.mpr hr) with rfl | hr
    · exact ⟨r₁, rfl, issued (List.mem_cons_self ..) v₁⟩
    · obtain rfl := List.mem_singleton.mp hr
      exact ⟨r₀, rfl, issued (List.mem_cons_of_mem _ (List.mem_singleton_self _)) v₀⟩

open Rounds Rounds.Execution in
/-- **They hold together at an accepted run of the graph**, played by Core's interpreter, whose attester delivers its own
report. Its boundary reads every message as `premises_met`'s opening and records. -/
theorem premises_met_run {eg ig : ByteArray} (digests : ParamsDigests (wire (params .empty)) eg ig) :
    ∃ key c, ∃ D : Device (wire (params key)), ∃ a : Rounds.Execution.Answers (fun _ α => α), ∃ h out,
      Played a (attested ⟨fun _ => some noCell, fun _ => some c⟩ (wire (params key)) "attester" "verifier" () fun _ => [])
        (fun _ => some []) h out ∧ out () = some [true] ∧ "verifier" ≠ a.prover ∧ "attester" ≠ a.prover ∧
      D.Honest ∧ D.Signed c ∧ Relation (wire (params key)) noCell.toEvidence D.seen := by
  obtain ⟨key, c, D, ok, honest, signed, rel⟩ := premises_met digests
  refine ⟨key, c, D, ⟨"prover", fun _ => some, fun _ => none⟩, _, _, played _ _ _, ?_, by decide, by decide, honest, signed, rel⟩
  change some [recordsAccept (wire (params key)) noCell c] = some [true]
  rw [recordsAccept_iff.mpr ok]

end Verity.Constructions.Network
