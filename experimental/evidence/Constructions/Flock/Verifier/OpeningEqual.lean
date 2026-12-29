import evidence.Constructions.Flock.Verifier.Opening

/-! The shared opening is each deployed one. Above level 0 the two deployed
    texts agree word for word; level 0 is plain Flock's with no hiding, and
    masked Flock's with it. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open _root_.Flock.Transcript
open _root_.Flock.Zk (Level0 L0Rec LABEL_CLOSE EXTRA_LANES rhoIndependent padAt queryLevel0)
open Verity.Local

/-- The deployed loop over the levels above 0, then the final check. -/
def deployedLevels {α : Type} (done : LState → LM α) (ms : MerkleScheme) (sch : _root_.Flock.Schedule) (p : LigeritoProof)
    (basisAt : Array F256 → Nat → Array F256) (initCh : Array F256) (split0 : Nat) (cap1 : Array ByteArray) : LM α := do
  let n := sch.n
  let R := sch.levels.size - 1
  let lv := fun (i : Nat) => sch.levels.getD i default
  let mut splitDim := split0
  let mut prevCap := cap1
  let mut levels : Array (Array F256) := #[]
  let mut ext := 0
  for i in [0:R] do
    let k := 4
    if splitDim < k then throw "ligerito: split_dim < k"
    let mut chs : Array F256 := #[]
    for _ in [0:k] do
      chs := chs.push (← challenge p)
    levels := levels.push chs
    ext := splitDim - k
    if i + 1 < R then
      splitDim := ext + 1
      let capN := p.recursiveCaps[i + 1]!
      lift (absorbBytes (capN.foldl (· ++ ·) ByteArray.empty))
      oodIntro p splitDim (i + 1)
      oodIntro p splitDim (i + 1)
      let pr := p.recursiveProofs[i]!
      let (pos, al, e) ← queryLevel ms p (lv (i + 1)) prevCap pr.rows pr.siblings pr.salts chs
      let mm ← nextMsg p
      claimPow p
      let bb ← lift sample
      modify fun st => { st with q := st.q.addScaled (Poly.ofMsg mm e) bb, s := st.s + e.smul bb,
                                 conss := st.conss.push ⟨ext, pos, al, bb, i + 1⟩ }
      prevCap := capN
      if splitDim < 4 then throw "ligerito: split_dim < lanes"
    else
      let st ← get
      if st.msg != p.messages.size then throw "ligerito: leftover sumcheck messages"
      if p.finalProof.yr.size != 2 ^ (ext + 1) then throw "ligerito: |yr|"
      for w in p.finalProof.yr do lift (absorbF w)
      let (pos, al, e) ← queryLevel ms p (lv R) prevCap p.finalProof.rows p.finalProof.siblings p.finalProof.salts chs
      claimPow p
      let bb ← lift sample
      modify fun st => { st with s := st.s + e.smul bb, conss := st.conss.push ⟨ext, pos, al, bb, R⟩ }
  finalCheck done p basisAt n ext initCh levels

section Laws
theorem lm_throw {α β : Type} (e : String) (f : α → LM β) : ((throw e : LM α) >>= f) = throw e := rfl

theorem lm_refuse {β : Type} (c : Prop) [Decidable c] (e : String) (f : Unit → LM β) :
    (demand (if c then throw e else pure ()) >>= f) = if c then throw e else f () := by
  split <;> rfl

theorem challenge_eq (p : LigeritoProof) (chs : Array F256) (rho : F256 × F256) (last : Bool) :
    laneRound none p last (chs,rho) = (fun r => (chs.push r,rho)) <$> challenge p := by
  unfold laneRound _root_.Flock.challenge
  simp only [bind_assoc,pure_bind,map_eq_pure_bind]

/-- The deployed lane loop, whatever it does with each coin's place. -/
theorem lanes_eq (p : LigeritoProof) (last : Nat → Bool) (n : Nat) :
    steps (fun j => laneRound none p (last j)) n ((#[],(0,0)) : Lanes) =
      (fun chs => (chs,(0,0))) <$>
        (forIn (m := LM) [0:n] (#[] : Array F256) fun _ chs => do
          let r ← _root_.Flock.challenge p
          pure (.yield (chs.push r))) := by
  rw [forIn_steps _ _ _ (fun _ chs => (fun r => chs.push r) <$> _root_.Flock.challenge p) (fun i s => by
    simp only [map_eq_pure_bind,bind_assoc,pure_bind])]
  exact steps_map (m := LM) (fun chs : Array F256 => ((chs,(0,0)) : Lanes)) n #[] _ _ fun i s => by
    rw [challenge_eq]
    simp only [map_eq_pure_bind,bind_assoc,pure_bind]

theorem rows_eq (q : Nat) (width : Array F128 → Nat) (rows : Array (Array F128)) (alpha : Array F128) (fold : Array F256) :
    (forIn (m := LM) [0:q] (0 : F256) fun j e => do
      let acc ← forIn (m := LM) [0:width rows[j]!] (0 : F256) fun l acc =>
        pure (.yield (acc + ((eqTableK fold)[l]!).smul (rows[j]![l]!)))
      pure (.yield (e + acc.smul ((eqTable alpha)[j]!)))) = pure (enforced width q rows alpha fold) := by
  rw [forIn_steps _ _ _ (fun j e => pure (e +
      ((List.range' 0 (width rows[j]!)).foldl (fun (acc : F256) l => acc + ((eqTableK fold)[l]!).smul (rows[j]![l]!)) 0).smul
        ((eqTable alpha)[j]!))) (fun j e => by
    rw [forIn_steps _ _ _ (fun l acc => pure (acc + ((eqTableK fold)[l]!).smul (rows[j]![l]!))) (fun _ _ => by simp),
      steps_pure]
    simp),steps_pure]
  rfl

theorem queryLevel_eq (ms : MerkleScheme) (p : LigeritoProof) (lv : Level) (cap : Array ByteArray) (opened : LevelProof)
    (fold : Array F256) :
    queryLevel ms p lv cap opened.rows opened.siblings opened.salts fold =
      (fun r => (r.1.1,r.1.2,r.2)) <$> queries ms p lv cap opened (2 ^ lv.lanes) Array.size fold := by
  unfold queryLevel queries drawQueries drawCoins
  simp only [bind_assoc,pure_bind,map_eq_pure_bind,rows_eq]
  refine bind_congr fun _ => bind_congr fun _ => bind_congr fun _ => bind_congr fun _ => bind_congr fun _ =>
    bind_congr fun coins => bind_congr fun _ => bind_congr fun _ => ?_
  cases merkleCheck ms cap lv.cap lv.d (positions lv coins) opened.rows opened.siblings opened.salts (2 ^ lv.lanes) <;> rfl

/-- What the deployed loop holds beside the levels' coins before round i:
    the variables left, the level's cap and the last level's size. -/
def held (sch : _root_.Flock.Schedule) (p : LigeritoProof) (i : Nat) (levels : Array (Array F256)) :
    Nat × Array ByteArray × Array (Array F256) × Nat :=
  let now := min i (sch.levels.size - 1 - 1)
  (remaining sch now,p.recursiveCaps[now]!,levels,if i = 0 then 0 else remaining sch (i-1) - 4)

theorem levels_eq {α : Type} (done : LState → LM α) (ms : MerkleScheme) (sch : _root_.Flock.Schedule) (p : LigeritoProof)
    (basisAt : Array F256 → Nat → Array F256) (initCh : Array F256) :
    deployedLevels done ms sch p basisAt initCh (remaining sch 0) p.recursiveCaps[0]! = (do
      let levels ← steps (levelRound ms sch p) (sch.levels.size - 1) #[]
      finalCheck done p basisAt sch.n (lastSize sch) initCh levels) := by
  unfold deployedLevels
  dsimp only
  have start : (remaining sch 0,p.recursiveCaps[0]!,(#[] : Array (Array F256)),0) = held sch p 0 #[] := by simp [held]
  rw [start,forIn_follow (m := LM) (held sch p) _ #[] _ (levelRound ms sch p)]
  · simp only [map_eq_pure_bind,bind_assoc,pure_bind]
    rfl
  · intro i levels below
    have now : held sch p i levels = (remaining sch i,p.recursiveCaps[i]!,levels,(held sch p i levels).2.2.2) := by
      simp [held,show min i (sch.levels.size - 1 - 1) = i by omega]
    rw [now]
    unfold levelRound fourLanes nextLevel finalWord batch batchLast lvl finalOpenings
    rw [lanes_eq]
    simp only [lm_throw,lm_refuse,ite_bind,bind_assoc,pure_bind,map_eq_pure_bind,queryLevel_eq,
      queryLevel_eq ms p _ _ ⟨p.finalProof.rows,p.finalProof.siblings,p.finalProof.salts⟩]
    refine ite_congr rfl (fun _ => rfl) fun _ => bind_congr fun chs => ?_
    by_cases last : i + 1 < sch.levels.size - 1
    · have next : ∀ l, held sch p (i+1) l = (remaining sch i - 4 + 1,p.recursiveCaps[i+1]!,l,remaining sch i - 4) := by
        intro l
        simp [held,show min (i+1) (sch.levels.size - 1 - 1) = i+1 by omega,remaining]
      simp only [last,↓reduceIte,next]
    · have next : ∀ l, held sch p (i+1) l = (remaining sch i,p.recursiveCaps[i]!,l,remaining sch i - 4) := by
        intro l
        simp [held,show min (i+1) (sch.levels.size - 1 - 1) = i by omega]
      simp only [last,↓reduceIte,next]

/-- What a check is followed by does not change the check. -/
theorem finalCheck_done {α β : Type} (done : LState → LM α) (f : α → LM β) (p : LigeritoProof)
    (basisAt : Array F256 → Nat → Array F256) (n ext : Nat) (initCh : Array F256) (levels : Array (Array F256)) :
    finalCheck done p basisAt n ext initCh levels >>= f =
      finalCheck (fun st => done st >>= f) p basisAt n ext initCh levels := by
  unfold finalCheck
  simp only [lm_throw,ite_bind,bind_assoc]

end Laws

section Deployed
/-- Plain Flock's opening is the shared one with nothing hidden. -/
theorem plain_opening (ms : MerkleScheme) (sch : _root_.Flock.Schedule) (T : F128) (cap : Array ByteArray)
    (p : LigeritoProof) (basisAt : Array F256 → Nat → Array F256) :
    ligerito ms sch T cap p basisAt = (fun _ => ()) <$> opening none ms sch T cap p basisAt := by
  have text : ligerito ms sch T cap p basisAt = (do
      openingStart none T cap p
      let _ ← (do
        firstSample p sch.n
        let mut initCh : Array F256 := #[]
        for _ in [0:sch.k0] do initCh := initCh.push (← _root_.Flock.challenge p)
        nextLevel p p.recursiveCaps[0]! (sch.n - sch.k0 + 1) 0
        let (pos,al,e) ← queryLevel ms p (lvl sch 0) cap p.initialProof.rows p.initialProof.siblings p.initialProof.salts initCh
        batch p e (sch.n - sch.k0) 0 (pos,al)
        deployedLevels (fun _ => pure ()) ms sch p basisAt initCh (sch.n - sch.k0 + 1) p.recursiveCaps[0]!).run (openingInit T)
      return ()) := by
    unfold openingStart firstSample nextLevel batch
    simp only [bind_assoc,pure_bind]
    rfl
  have levels := levels_eq (fun _ => pure ()) ms sch p basisAt
  simp only [remaining] at levels
  rw [text]
  unfold opening
  rw [map_bind]
  refine bind_congr fun _ => .trans (congrArg (fun x : LM Unit => x.run _ >>= _) (?_ : _ = (fun _ => ()) <$> openingBody none ms sch T cap p basisAt)) ?_
  · unfold openingBody settle
    rw [lanes_eq]
    simp only [bind_assoc,pure_bind,map_eq_pure_bind,finalCheck_done,queryLevel_eq,Nat.add_zero,extraLanes,withHidden,levels]
    rfl
  · simp only [StateT.run_bind,StateT.run_pure,map_eq_pure_bind,bind_assoc,pure_bind]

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

/-- The deployed text, its first sample, commitment and batching named. -/
theorem masked_text (zl : Level0) (ms : MerkleScheme) (sch : _root_.Flock.Schedule) (T : F128) (cap : Array ByteArray)
    (p : LigeritoProof) (basisAt : Array F256 → Nat → Array F256) :
    _root_.Flock.Zk.ligerito ms sch T cap p basisAt zl = (do
      openingStart (some zl) T cap p
      let r ← (do
        let lv := lvl sch 0
        firstSample p sch.n
        let mut initCh : Array F256 := #[]
        let mut rho : F256 × F256 := (0,0)
        for j in [0:sch.k0] do
          let r ← lift sampleK
          initCh := initCh.push r
          modify fun st => { st with s := st.q.eval r }
          if j + 1 == sch.k0 then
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
        nextLevel p p.recursiveCaps[0]! (sch.n - sch.k0 + 1) 0
        let (pos,al,e) ← queryLevel0 ms p lv cap initCh
        let mut extra : F256 := 0
        for j in [0:pos.size] do
          let row := p.initialProof.rows[j]!
          let pad := padAt (whats (svTable (lv.cols + 1)) pos[j]! (lv.cols + 1)) lv.cols zl.msgs.ybar
          extra := extra + (rho.1.smul row[2 ^ lv.lanes + 2 * zl.rep]! + rho.2.smul row[2 ^ lv.lanes + 2 * zl.rep + 1]! +
            pad).smul (eqTable al)[j]!
        batch p (e + extra) (sch.n - sch.k0) 0 (pos,al)
        let left : LState → L0Rec := fun st =>
          { target := T, ood := #[((st.oods[0]!).beta, p.oodValues[0]!)], challenges := initCh, rho := rho }
        deployedLevels (fun st => pure (left st)) ms sch p basisAt initCh (sch.n - sch.k0 + 1)
          p.recursiveCaps[0]! : LM L0Rec).run (openingInit T)
      return r.1) := by
  unfold openingStart firstSample nextLevel batch
  simp only [bind_assoc]
  rfl

/-- Masked Flock's opening is the shared one with level 0 hidden. -/
theorem masked_opening (zl : Level0) (ms : MerkleScheme) (sch : _root_.Flock.Schedule) (T : F128) (cap : Array ByteArray)
    (p : LigeritoProof) (basisAt : Array F256 → Nat → Array F256) :
    _root_.Flock.Zk.ligerito ms sch T cap p basisAt zl = opening (some zl) ms sch T cap p basisAt := by
  rw [masked_text]
  unfold opening openingBody settle
  simp only [map_eq_pure_bind (m := TM)]
  refine bind_congr fun _ => congrArg (fun x : LM L0Rec => x.run _ >>= _) ?_
  rw [forIn_steps (m := LM) _ _ _ (fun j => laneRound (some zl) p (j + 1 == sch.k0)) (fun j s => by
    unfold laneRound blind
    cases j + 1 == sch.k0 <;>
    simp only [Bool.false_eq_true,↓reduceIte,lm_throw,ite_bind,bind_assoc,pure_bind,map_eq_pure_bind])]
  have levels := fun done => levels_eq (α := L0Rec) done ms sch p basisAt
  simp only [remaining] at levels
  simp only [bind_assoc,pure_bind,map_eq_pure_bind,queryLevel0_eq zl,extraLanes,withHidden,levels,hidden_eq]
  rfl
end Deployed
end Verity.Flock.Argument.Verifier
