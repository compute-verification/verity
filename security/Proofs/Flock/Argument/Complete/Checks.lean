import Proofs.Flock.Argument.Complete.Session

/-!
# The verifier's checks around a repetition

`sess_checks`: the session read of the honest record passes the checks `Flock.verify` makes before any repetition.
`rep_decodes`: each repetition's encoded proof decodes to it at the verifier's shape.
-/

set_option autoImplicit false

namespace FlockArgument

open Verity Verity.Flock Verity.Flock.Argument
open FlockDeploy (sha512 out64_sha512 hOf_sha512)
open FlockComplete (Tape packed)
open FlockComplete.JsonRT
open Rounds (Message)

variable {s : Setting} {t : _root_.Flock.Stmt} (B : Built s t)
include B

omit B in
/-- **The checks of a kernel before any repetition pass**, in either mode, on a session recorded with two proof files. -/
theorem sess_checks_of {tg : _root_.Flock.Tags} (B : Stated tg s t) (m : Array ByteArray) (p0 p1 : ByteArray) :
    let sess := recordSess s m #[p0, p1]
    let files : Array ByteArray := #[p0, p1]
    (∀ q ∈ ((#[_root_.Flock.Setup.ofCircuit t]).zip sess.publics).toList, q.1.publics q.2 = .ok ()) ∧
      (files.size != s.spec.repStreams.size) = false ∧
      (sess.proofSha.size != s.spec.repStreams.size ||
        !s.spec.repStreams.all fun a => sess.proofSha.any fun x => x.1 == a.2.2) = false ∧
      ∀ q ∈ (s.spec.repStreams.zip files).toList,
        ((sess.proofSha.find? (·.1 == q.1.2.2)).map (·.2) !=
            some (_root_.Flock.hexOf (FlockComplete.dgOf s.spec _root_.Flock.Sha512.hash q.2))) = false := by
  dsimp only
  have hrs := repStreams_one B.tables
  unfold recordSess
  refine ⟨fun q hq => ?_, by rw [hrs]; rfl, ?_, fun q hq => ?_⟩
  · simp only [sessOf, B.tables, List.map_toArray, List.map_cons, List.map_nil, List.zip_toArray, List.zip_cons_cons,
      List.zip_nil_right, List.mem_cons, List.not_mem_nil, or_false] at hq
    subst hq
    simp [_root_.Flock.Setup.ofCircuit]
    rfl
  · simp only [sessOf, hrs, List.zip_toArray, List.zip_cons_cons, List.zip_nil_right, List.map_toArray, List.map_cons,
      List.map_nil]
    simp only [List.all_toArray, List.any_toArray]
    simp
  · simp only [hrs, List.zip_toArray, List.zip_cons_cons, List.zip_nil_right, List.mem_cons, List.not_mem_nil,
      or_false] at hq
    simp only [sessOf, hrs, List.zip_toArray, List.zip_cons_cons, List.zip_nil_right, List.map_toArray, List.map_cons,
      List.map_nil, List.find?_toArray]
    rcases hq with rfl | rfl <;> simp

/-- **`Flock.verify`'s checks before any repetition pass**. -/
theorem sess_checks :
    ∀ w, Traced t w → ∀ (ρ : ByteArray × Tape) (first : Message), first.length = 8 * 320 - 1 → ∀ ω : Live s,
      let sess := honestSess s t w ρ ω first
      let files := (honestSession sha512 s t w ρ ω).files
      (∀ q ∈ ((#[_root_.Flock.Setup.ofCircuit t]).zip sess.publics).toList, q.1.publics q.2 = .ok ()) ∧
        (files.size != s.spec.repStreams.size) = false ∧
        (sess.proofSha.size != s.spec.repStreams.size ||
          !s.spec.repStreams.all fun a => sess.proofSha.any fun x => x.1 == a.2.2) = false ∧
        ∀ q ∈ (s.spec.repStreams.zip files).toList,
          ((sess.proofSha.find? (·.1 == q.1.2.2)).map (·.2) !=
            some (_root_.Flock.hexOf (FlockComplete.dgOf s.spec _root_.Flock.Sha512.hash q.2))) = false :=
  fun _ _ _ _ _ _ => sess_checks_of B.stated _ _ _

/-- **Each repetition's proof fits the verifier's shape.** -/
theorem proof_shaped (w : Claims.Flock.Wit) (ρ : ByteArray × Tape) (ω : Live s) (r : ℕ) :
    FlockVBridge.Family.ProofShaped (FlockComplete.shapeOf (_root_.Flock.Setup.ofCircuit t) (levelsOf t)
      (honestExtras s t ω).size) (honestProof s t w ρ ω r) := by
  obtain ⟨t', h, -⟩ := honestRep_ok B w ρ ω r
  obtain ⟨hL, hsm⟩ := fast100_lig _ _ B.levels
  obtain ⟨hn, hlf⟩ := opsWith_sizes out64_sha512 B.stated.registered
  have hcm := honestCommit_ok (t := t) w ρ
  unfold _root_.Flock.With.std at hcm
  rw [← hOf_sha512] at hcm
  have hc0 := commitP_shape hn hlf (hL.cap 0 (by have := hL.two; omega)) hcm
  have ht : (packed (honestTrace t w) (_root_.Flock.Setup.ofCircuit t).m).size = 2 ^ (levelsOf t).n := by
    rw [packed_size, (FlockSoundness.Refine.fast100_dims _ _ B.levels).1.1, hsm]
    rfl
  have hT := repP_shape (liveAnswers s ω) (Claims.hOf sha512) t B.wf.1.hk6 B.wf.1.hk B.stated.slots hn hlf hL (honestTrace t w)
    ht hc0 (honestExtras s t ω) (ρ.2.salt 0 r) (ρ.2.nonce 0 r)
  have hsc := scheme_sizes B.stated.registered
  have hx : (honestExtras s t ω).size = t.regions.size * 2 := by
    rw [extraClaims_size (honestExtras_ok B ω)]
    simp [linkPoints, ptsOf, B.stated.points]
  obtain ⟨pt, l'', e', hp⟩ := hT (_root_.Flock.Transcript.init #[] (s.spec.domain s.spec.tables[0]! r).toUTF8)
    (sendsBefore s t w ρ ω r)
  rw [hOf_sha512] at e'
  have h' := h.symm.trans e'
  simp only [Prod.mk.injEq, Except.ok.injEq] at h'
  obtain ⟨rfl, -⟩ := h'
  have hsp : FlockVBridge.Family.schedPart (levelsOf t) t.merkle.digestLen
      (FlockComplete.shapeOf (_root_.Flock.Setup.ofCircuit t) (levelsOf t) (honestExtras s t ω).size).saltLen ≤
        FlockVBridge.Family.schedPart (levelsOf t) 64 (some 192) :=
    schedPart_mono hsc.2.1 fun q => by
      rcases shapeOf_salt (_root_.Flock.Setup.ofCircuit t) (levelsOf t) (honestExtras s t ω).size with ⟨e1, -⟩ | e1 <;>
        rw [e1] <;> simp only [FlockVBridge.Family.saltsSize]
      · omega
      · have := Nat.mul_le_mul_left q hsc.2.2
        dsimp only [_root_.Flock.Setup.ofCircuit] at this ⊢
        omega
  have hk := B.wf.1.hk
  have hm := B.size.2
  have hr := B.stated.regions_le
  exact ⟨hsc.1, hL.two, lt_of_le_of_lt (FlockVBridge.Family.encodeProof_size_le _ _ hp)
    (fileBound_lt (le_trans hsp (FlockVBridge.Family.fast100_file _ _ B.levels).2.1) hm
      (by show t.c.kLog ≤ 35; omega) (by show 2 + (honestExtras s t ω).size ≤ 2050; omega)), hp⟩

/-- **Each repetition's encoded proof decodes to it**. -/
theorem rep_decodes :
    ∀ w, Traced t w → ∀ (ρ : ByteArray × Tape) (ω : Live s), ∀ r < 2,
      let shape := FlockComplete.shapeOf (_root_.Flock.Setup.ofCircuit t) (levelsOf t) (honestExtras s t ω).size
      _root_.Flock.decodeProof shape (FlockVBridge.Family.encodeProof shape (honestProof s t w ρ ω r)) =
        .ok (honestProof s t w ρ ω r) := fun w _ ρ ω r _ =>
  FlockVBridge.Family.decodeProof_encodeProof _ _ (proof_shaped B w ρ ω r)

end FlockArgument
