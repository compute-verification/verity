import evidence.Constructions.Flock.Verifier.Levels

/-! With level 0 hiding the shared opening is masked Flock's deployed Ligerito. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open _root_.Flock.Transcript
open _root_.Flock.Zk (Level0 L0Rec LABEL_OPEN LABEL_CLOSE EXTRA_LANES rhoIndependent padAt queryLevel0)
open Verity.Local

/-- The deployed text down to level 0's queries, then the levels above. -/
def maskedBody (zl : Level0) (ms : MerkleScheme) (sch : _root_.Flock.Schedule) (T : F128) (cap : Array ByteArray)
    (p : LigeritoProof) (basisAt : Array F256 → Nat → Array F256) : LM L0Rec := do
  let n := sch.n
  let lv := fun (i : Nat) => sch.levels.getD i default
  -- level 0 out-of-domain sample (no message)
  let z ← lift (sampleVec n)
  let y ← nextOod p
  lift (absorbF y)
  claimPow p
  let b ← lift sample
  modify fun st => { st with s := st.s + (F256.ofF y).smul b, oods := st.oods.push ⟨z, b, none⟩ }
  let m0 ← nextMsg p
  modify fun st => { st with q := Poly.ofMsg m0 st.s }
  let mut initCh : Array F256 := #[]
  let mut rho : F256 × F256 := (0, 0)
  for j in [0:sch.k0] do
    let r ← lift sampleK
    initCh := initCh.push r
    modify fun st => { st with s := st.q.eval r }
    if j + 1 == sch.k0 then
      -- the lane phase's claim is masked: the pair's sums, its coins, then the blinded claim takes over
      lift (absorbK zl.msgs.e0)
      lift (absorbK zl.msgs.e1)
      rho := (← lift sampleK, ← lift sampleK)
      if !rhoIndependent rho then throw "ligerito: ρ_0, ρ_1 dependent over F128"
      lift (label LABEL_CLOSE)
      lift (absorbK zl.msgs.tPrime)
      lift (absorbSlice (zl.msgs.ybar.foldl (fun acc v => (acc.push v.c0).push v.c1) #[]))
      modify fun st => { st with s := zl.msgs.tPrime }
    let m ← nextMsg p
    modify fun st => { st with q := Poly.ofMsg m st.s }
  let mut splitDim := n - sch.k0 + 1
  let cap1 := p.recursiveCaps[0]!
  lift (absorbBytes (cap1.foldl (· ++ ·) ByteArray.empty))
  oodIntro p splitDim 0
  oodIntro p splitDim 0
  let lanes := 2 ^ (lv 0).lanes
  let (pos0, al0, e0) ← queryLevel0 ms p (lv 0) cap initCh
  -- level 0's rows also carry rep `r`'s pair and the padding's codeword
  let sv0 := svTable ((lv 0).cols + 1)
  let ea0 := eqTable al0
  let mut extra : F256 := 0
  for j in [0:pos0.size] do
    let row := p.initialProof.rows[j]!
    let pad := padAt (whats sv0 pos0[j]! ((lv 0).cols + 1)) (lv 0).cols zl.msgs.ybar
    extra := extra + (rho.1.smul row[lanes + 2 * zl.rep]! + rho.2.smul row[lanes + 2 * zl.rep + 1]! + pad).smul ea0[j]!
  let e0 := e0 + extra
  let m ← nextMsg p
  claimPow p
  let b0 ← lift sample
  modify fun st => { st with q := st.q.addScaled (Poly.ofMsg m e0) b0, s := st.s + e0.smul b0,
                             conss := st.conss.push ⟨n - sch.k0, pos0, al0, b0, 0⟩ }
  let left : LState → L0Rec := fun st =>
    { target := T, ood := #[((st.oods[0]!).beta, p.oodValues[0]!)], challenges := initCh, rho := rho }
  deployedLevels (fun st => pure (left st)) ms sch p basisAt initCh splitDim cap1

theorem masked_text (zl : Level0) (ms : MerkleScheme) (sch : _root_.Flock.Schedule) (T : F128) (cap : Array ByteArray)
    (p : LigeritoProof) (basisAt : Array F256 → Nat → Array F256) :
    _root_.Flock.Zk.ligerito ms sch T cap p basisAt zl = (do
      openingStart (some zl) T cap p
      let r ← (maskedBody zl ms sch T cap p basisAt).run (openingInit T)
      return r.1) := by
  unfold openingStart
  simp only [bind_assoc]
  rfl

theorem queryLevel0_eq (zl : Level0) (ms : MerkleScheme) (p : LigeritoProof) (lv : Level) (cap : Array ByteArray)
    (fold : Array F256) :
    queryLevel0 ms p lv cap fold =
      (fun r => (r.1.1,r.1.2,r.2)) <$> queries ms p lv cap p.initialProof (2 ^ lv.lanes + EXTRA_LANES)
        (foldedLanes (some zl) lv) fold := by
  unfold queryLevel0 queries drawQueries drawCoins
  have rows := rows_eq lv.q (foldedLanes (some zl) lv)
  simp only [foldedLanes] at rows ⊢
  simp only [bind_assoc,pure_bind,map_eq_pure_bind,rows]
  refine bind_congr fun _ => bind_congr fun _ => bind_congr fun _ => bind_congr fun _ => bind_congr fun _ =>
    bind_congr fun coins => bind_congr fun _ => bind_congr fun _ => ?_
  cases merkleCheck ms cap lv.cap lv.d (positions lv coins) p.initialProof.rows p.initialProof.siblings
    p.initialProof.salts (2 ^ lv.lanes + EXTRA_LANES) <;> rfl

/-- The deployed loop over a hiding level's own lanes is a sum. -/
theorem hidden_eq (zl : Level0) (lv : Level) (opened : LevelProof) (rho : F256 × F256) (q : Queries) :
    (forIn (m := LM) [0:q.1.size] (0 : F256) fun j extra =>
      pure (.yield (extra + (rho.1.smul opened.rows[j]![2 ^ lv.lanes + 2 * zl.rep]! +
        rho.2.smul opened.rows[j]![2 ^ lv.lanes + 2 * zl.rep + 1]! +
        padAt (whats (svTable (lv.cols + 1)) q.1[j]! (lv.cols + 1)) lv.cols zl.msgs.ybar).smul (eqTable q.2)[j]!))) =
      pure (hidden (some zl) lv opened rho q) := by
  rw [forIn_steps _ _ _ (fun j extra => pure _) (fun _ _ => by rw [map_pure]),steps_pure]
  rfl

theorem masked_body (zl : Level0) (ms : MerkleScheme) (sch : _root_.Flock.Schedule) (T : F128) (cap : Array ByteArray)
    (p : LigeritoProof) (basisAt : Array F256 → Nat → Array F256) :
    maskedBody zl ms sch T cap p basisAt = openingBody (some zl) ms sch T cap p basisAt := by
  unfold maskedBody openingBody firstSample nextLevel batch settle
  dsimp only
  rw [forIn_steps (m := LM) _ _ _ (fun j => laneRound (some zl) p (j + 1 == sch.k0)) (fun j s => by
    unfold laneRound blind
    cases j + 1 == sch.k0 <;>
    simp only [Bool.false_eq_true,↓reduceIte,lm_throw,ite_bind,bind_assoc,pure_bind,map_eq_pure_bind])]
  have levels := fun done => levels_eq (α := L0Rec) done ms sch p basisAt
  simp only [remaining] at levels
  simp only [bind_assoc,pure_bind,map_eq_pure_bind,queryLevel0_eq zl,extraLanes,withHidden,levels,hidden_eq]
  rfl

/-- Masked Flock's opening is the shared one with level 0 hidden. -/
theorem masked_opening (zl : Level0) (ms : MerkleScheme) (sch : _root_.Flock.Schedule) (T : F128) (cap : Array ByteArray)
    (p : LigeritoProof) (basisAt : Array F256 → Nat → Array F256) :
    _root_.Flock.Zk.ligerito ms sch T cap p basisAt zl = opening (some zl) ms sch T cap p basisAt := by
  rw [masked_text,masked_body]
  unfold opening
  simp only [map_eq_pure_bind]

end Verity.Flock.Argument.Verifier
