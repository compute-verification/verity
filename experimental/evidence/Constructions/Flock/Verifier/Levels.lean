import evidence.Constructions.Flock.Verifier.Opening

/-! The deployed text above level 0, which plain and masked Flock share word
    for word, is the shared opening's levels and final check. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open _root_.Flock.Transcript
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

theorem ite_bind {α β : Type} (c : Prop) [Decidable c] (x y : LM α) (f : α → LM β) :
    ((if c then x else y) >>= f) = if c then x >>= f else y >>= f := by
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
end Verity.Flock.Argument.Verifier
