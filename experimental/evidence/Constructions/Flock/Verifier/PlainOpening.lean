import evidence.Constructions.Flock.Verifier.Levels

/-! With no hiding the shared opening is plain Flock's deployed Ligerito. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open _root_.Flock.Transcript
open _root_.Flock.Zk (L0Rec)
open Verity.Local

/-- The deployed text down to level 0's queries, then the levels above. -/
def plainBody (ms : MerkleScheme) (sch : _root_.Flock.Schedule) (cap : Array ByteArray) (p : LigeritoProof)
    (basisAt : Array F256 → Nat → Array F256) : LM Unit := do
  let z ← lift (sampleVec sch.n)
  let y ← nextOod p
  lift (absorbF y)
  claimPow p
  let b ← lift sample
  modify fun st => { st with s := st.s + (F256.ofF y).smul b, oods := st.oods.push ⟨z, b, none⟩ }
  let m0 ← nextMsg p
  modify fun st => { st with q := Poly.ofMsg m0 st.s }
  let mut initCh : Array F256 := #[]
  for _ in [0:sch.k0] do
    initCh := initCh.push (← _root_.Flock.challenge p)
  lift (absorbBytes (p.recursiveCaps[0]!.foldl (· ++ ·) ByteArray.empty))
  oodIntro p (sch.n - sch.k0 + 1) 0
  oodIntro p (sch.n - sch.k0 + 1) 0
  let (pos0, al0, e0) ← queryLevel ms p (sch.levels.getD 0 default) cap p.initialProof.rows p.initialProof.siblings
    p.initialProof.salts initCh
  let m ← nextMsg p
  claimPow p
  let b0 ← lift sample
  modify fun st => { st with q := st.q.addScaled (Poly.ofMsg m e0) b0, s := st.s + e0.smul b0,
                             conss := st.conss.push ⟨sch.n - sch.k0, pos0, al0, b0, 0⟩ }
  deployedLevels (fun _ => pure ()) ms sch p basisAt initCh (sch.n - sch.k0 + 1) p.recursiveCaps[0]!

theorem plain_text (ms : MerkleScheme) (sch : _root_.Flock.Schedule) (T : F128) (cap : Array ByteArray)
    (p : LigeritoProof) (basisAt : Array F256 → Nat → Array F256) :
    ligerito ms sch T cap p basisAt = (do
      openingStart none T cap p
      let _ ← (plainBody ms sch cap p basisAt).run (openingInit T)
      return ()) := by
  unfold openingStart
  simp only [bind_assoc,pure_bind]
  rfl

theorem plain_body (ms : MerkleScheme) (sch : _root_.Flock.Schedule) (T : F128) (cap : Array ByteArray)
    (p : LigeritoProof) (basisAt : Array F256 → Nat → Array F256) :
    plainBody ms sch cap p basisAt = (fun _ => ()) <$> openingBody none ms sch T cap p basisAt := by
  unfold plainBody openingBody firstSample nextLevel batch settle
  rw [lanes_eq]
  simp only [bind_assoc,pure_bind,map_eq_pure_bind,finalCheck_done,queryLevel_eq,Nat.add_zero,extraLanes,withHidden]
  have levels := levels_eq (fun _ => pure ()) ms sch p basisAt
  simp only [remaining] at levels
  simp only [levels]
  rfl

/-- Plain Flock's opening is the shared one with nothing hidden. -/
theorem plain_opening (ms : MerkleScheme) (sch : _root_.Flock.Schedule) (T : F128) (cap : Array ByteArray)
    (p : LigeritoProof) (basisAt : Array F256 → Nat → Array F256) :
    ligerito ms sch T cap p basisAt = (fun _ => ()) <$> opening none ms sch T cap p basisAt := by
  rw [plain_text,plain_body ms sch T]
  unfold opening
  simp only [StateT.run_bind,StateT.run_pure,map_eq_pure_bind,bind_assoc,pure_bind]

end Verity.Flock.Argument.Verifier
