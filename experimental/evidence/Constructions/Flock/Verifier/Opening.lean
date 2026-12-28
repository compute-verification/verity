import Flock.Zk
import evidence.Constructions.Flock.Verifier.Carry

/-! The Ligerito opening as one program for plain and masked Flock. Masked
    Flock's level 0 is hiding: the lane phase ends in blinded values, and
    its rows carry four more lanes. Those are the `some` arms. Every level
    above, and the final check, are the same for both. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open _root_.Flock.Transcript
open _root_.Flock.Zk (Level0 L0Rec LABEL_OPEN LABEL_CLOSE EXTRA_LANES rhoIndependent padAt)
open Verity.Local

/-- The lanes' coins, and the two coins of a hiding level's own lanes. -/
abbrev Lanes := Array F256 × (F256 × F256)

/-- The queries' positions and their consistency coins. -/
abbrev Queries := Array Nat × Array F128

variable (hide : Option Level0)

def openingStart (T : F128) (cap : Array ByteArray) (p : LigeritoProof) : TM Unit := do
  check (p.initialCap == cap) "ligerito: initial_cap differs from the commitment's cap"
  match hide with
  | none => pure ()
  | some zl =>
    check (zl.msgs.ybar.size == zl.tPad && zl.rep < EXTRA_LANES / 2)
      "ligerito: level 0's hiding messages have the wrong shape"
  label "flock-ligerito-basis-f256-split-v0"
  absorbF T
  absorbBytes (cap.foldl (· ++ ·) ByteArray.empty)
  match hide with
  | none => pure ()
  | some _ => label LABEL_OPEN

/-- Level 0's out-of-domain sample, which has no message, and the first round polynomial. -/
def firstSample (p : LigeritoProof) (n : Nat) : LM Unit := do
  let z ← lift (sampleVec n)
  let y ← nextOod p
  lift (absorbF y)
  claimPow p
  let b ← lift sample
  modify fun st => { st with s := st.s + (F256.ofF y).smul b, oods := st.oods.push ⟨z, b, none⟩ }
  let m0 ← nextMsg p
  modify fun st => { st with q := Poly.ofMsg m0 st.s }

/-- The end of a hiding lane phase: the sums of its own lanes, their coins,
    then the blinded claim in place of the masked one. -/
def blind (zl : Level0) : LM (F256 × F256) := do
  lift (absorbK zl.msgs.e0)
  lift (absorbK zl.msgs.e1)
  let r0 ← lift sampleK
  let r1 ← lift sampleK
  if !rhoIndependent (r0,r1) then throw "ligerito: ρ_0, ρ_1 dependent over F128"
  lift (label LABEL_CLOSE)
  lift (absorbK zl.msgs.tPrime)
  lift (absorbSlice (zl.msgs.ybar.foldl (fun acc v => (acc.push v.c0).push v.c1) #[]))
  modify fun st => { st with s := zl.msgs.tPrime }
  return (r0,r1)

/-- One lane round. The last one of a hiding level blinds the claim. -/
def laneRound (p : LigeritoProof) (last : Bool) (now : Lanes) : LM Lanes := do
  let r ← lift sampleK
  modify fun st => { st with s := st.q.eval r }
  let rho ← match hide,last with
    | some zl,true => blind zl
    | _,_ => pure now.2
  let m ← nextMsg p
  modify fun st => { st with q := Poly.ofMsg m st.s }
  return (now.1.push r,rho)

/-- Commit to the next level, then two out-of-domain samples of this one. -/
def nextLevel (p : LigeritoProof) (cap : Array ByteArray) (dim level : Nat) : LM Unit := do
  lift (absorbBytes (cap.foldl (· ++ ·) ByteArray.empty))
  oodIntro p dim level
  oodIntro p dim level

/-- The queries' coins and the consistency coins, a nonce before each. -/
def drawCoins (p : LigeritoProof) (lv : Level) : LM (Array F128 × Array F128) := do
  let st ← get
  let qnonce ← nonceFrom p.queryNonces st.qn "query"
  let cnonce ← nonceFrom p.consistencyNonces st.cn "consistency"
  set { st with qn := st.qn + 1, cn := st.cn + 1 }
  lift (pow qnonce)
  let coins ← lift (sampleVec lv.q)
  lift (pow cnonce)
  let alpha ← lift (sampleVec (Nat.log2 (lv.q - 1) + 1))
  return (coins,alpha)

def drawQueries (p : LigeritoProof) (lv : Level) : LM Queries := do
  let coins ← drawCoins p lv
  return (positions lv coins.1,coins.2)

/-- The sum the queries enforce: each row folded by the lanes' coins over
    `width` lanes, then the rows by the consistency coins. -/
def enforced (width : Array F128 → Nat) (q : Nat) (rows : Array (Array F128)) (alpha : Array F128) (fold : Array F256) :
    F256 :=
  let ea := eqTable alpha
  let ef := eqTableK fold
  (List.range' 0 q).foldl (fun (e : F256) j =>
    e + ((List.range' 0 (width rows[j]!)).foldl (fun (acc : F256) l => acc + (ef[l]!).smul (rows[j]![l]!)) 0).smul (ea[j]!)) 0

/-- Refuse with a pure check's reason. -/
def demand {α : Type} (x : V α) : LM α :=
  match x with
  | .ok a => pure a
  | .error e => throw e

/-- One level's queries, their opening, and the sum they enforce. -/
def queries (ms : MerkleScheme) (p : LigeritoProof) (lv : Level) (cap : Array ByteArray) (opened : LevelProof)
    (lanes : Nat) (width : Array F128 → Nat) (fold : Array F256) : LM (Queries × F256) := do
  let q ← drawQueries p lv
  demand (merkleCheck ms cap lv.cap lv.d q.1 opened.rows opened.siblings opened.salts lanes)
  return (q,enforced width lv.q opened.rows q.2 fold)

/-- Batch a level's enforced sum into the claim, behind its own message. -/
def batch (p : LigeritoProof) (e : F256) (cols level : Nat) (q : Queries) : LM Unit := do
  let m ← nextMsg p
  claimPow p
  let b ← lift sample
  modify fun st => { st with q := st.q.addScaled (Poly.ofMsg m e) b, s := st.s + e.smul b,
                             conss := st.conss.push ⟨cols, q.1, q.2, b, level⟩ }

/-- The last level's sum has no message left to batch. -/
def batchLast (p : LigeritoProof) (e : F256) (cols level : Nat) (q : Queries) : LM Unit := do
  claimPow p
  let b ← lift sample
  modify fun st => { st with s := st.s + e.smul b, conss := st.conss.push ⟨cols, q.1, q.2, b, level⟩ }

/-- What a hiding level 0 adds to the enforced sum: the repetition's own
    pair of lanes and the padding's codeword. -/
def hidden (lv : Level) (opened : LevelProof) (rho : F256 × F256) (q : Queries) : F256 :=
  match hide with
  | none => 0
  | some zl =>
    let lanes := 2 ^ lv.lanes
    let sv := svTable (lv.cols + 1)
    let ea := eqTable q.2
    (List.range' 0 q.1.size).foldl (fun (extra : F256) j =>
      let row := opened.rows[j]!
      let pad := padAt (whats sv q.1[j]! (lv.cols + 1)) lv.cols zl.msgs.ybar
      extra + (rho.1.smul row[lanes + 2 * zl.rep]! + rho.2.smul row[lanes + 2 * zl.rep + 1]! + pad).smul ea[j]!) 0

def withHidden (lv : Level) (opened : LevelProof) (rho : F256 × F256) (q : Queries) (e : F256) : F256 :=
  match hide with
  | none => e
  | some _ => e + hidden hide lv opened rho q

def extraLanes : Nat := match hide with
  | none => 0
  | some _ => EXTRA_LANES

def foldedLanes (lv : Level) (row : Array F128) : Nat := match hide with
  | none => row.size
  | some _ => 2 ^ lv.lanes

/-- The variables left before the lane rounds of the level above i. -/
def remaining (sch : _root_.Flock.Schedule) : Nat → Nat
  | 0 => sch.n - sch.k0 + 1
  | i+1 => remaining sch i - 4 + 1

/-- The variables the last word is in. -/
def lastSize (sch : _root_.Flock.Schedule) : Nat :=
  if sch.levels.size - 1 = 0 then 0 else remaining sch (sch.levels.size - 1 - 1) - 4

def lvl (sch : _root_.Flock.Schedule) (i : Nat) : Level := sch.levels.getD i default

def fourLanes (p : LigeritoProof) : LM Lanes := steps (fun _ => laneRound none p false) 4 (#[],(0,0))

def finalWord (p : LigeritoProof) (ext : Nat) : LM Unit := do
  let st ← get
  if st.msg != p.messages.size then throw "ligerito: leftover sumcheck messages"
  if p.finalProof.yr.size != 2 ^ (ext + 1) then throw "ligerito: |yr|"
  for w in p.finalProof.yr do lift (absorbF w)

/-- The last level's rows are in the final proof. -/
def finalOpenings (p : LigeritoProof) : LevelProof :=
  ⟨p.finalProof.rows,p.finalProof.siblings,p.finalProof.salts⟩

/-- Level i+1: four lane rounds, then either the next level's commitment or
    the last word, then the queries of this one. -/
def levelRound (ms : MerkleScheme) (sch : _root_.Flock.Schedule) (p : LigeritoProof) (i : Nat)
    (levels : Array (Array F256)) : LM (Array (Array F256)) := do
  let ext := remaining sch i - 4
  demand (if remaining sch i < 4 then throw "ligerito: split_dim < k" else pure ())
  let lanes ← fourLanes p
  let cap := p.recursiveCaps[i]!
  if i + 1 < sch.levels.size - 1 then
    nextLevel p p.recursiveCaps[i+1]! (ext + 1) (i + 1)
    let r ← queries ms p (lvl sch (i+1)) cap p.recursiveProofs[i]! (2 ^ (lvl sch (i+1)).lanes) Array.size lanes.1
    batch p r.2 ext (i + 1) r.1
    demand (if ext + 1 < 4 then throw "ligerito: split_dim < lanes" else pure ())
  else
    finalWord p ext
    let lv := lvl sch (sch.levels.size - 1)
    let r ← queries ms p lv cap (finalOpenings p) (2 ^ lv.lanes) Array.size lanes.1
    batchLast p r.2 ext (sch.levels.size - 1) r.1
  return levels.push lanes.1

/-- The final check: every batched claim, evaluated on the last word. `done`
    is what follows an accepted check, given the state it read. -/
def finalCheck {α : Type} (done : LState → LM α) (p : LigeritoProof)
    (basisAt : Array F256 → Nat → Array F256) (n ext : Nat) (initCh : Array F256) (levels : Array (Array F256)) : LM α := do
  let st ← get
  let orig := levels.foldl (fun acc l => acc ++ l.extract 1 l.size) initCh
  if orig.size + ext != n then throw "ligerito: |orig| + ext ≠ n"
  let heads := levels.map (fun l => l[0]!)
  let prodFrom := fun (a : Nat) => (heads.extract a heads.size).foldl (fun acc c => acc * cff c) (1 : F256)
  let pi0 := prodFrom 0
  let bres := basisAt orig ext
  if bres.size != 2 ^ ext then throw "ligerito: basis residual length"
  let mut res : Array F256 := bres.map (· * pi0)
  let sv := svTable (n + 1)
  for o in st.oods do
    let (fixed, scale) := match o.split with
      | none => (orig, pi0)
      | some s => (levels.extract s levels.size |>.foldl (fun acc l => if acc.isEmpty then l else acc ++ l.extract 1 l.size) #[], prodFrom (s + 1))
    if o.z.size != fixed.size + ext then throw "ligerito: ood dimension"
    let head := (Array.range fixed.size).foldl (fun acc t => acc * ((1 : F256) + F256.ofF o.z[t]! + fixed[t]!)) (1 : F256)
    let c := (head * scale).smul o.beta
    res := (Array.range (2 ^ ext)).map fun y =>
      let tail := (Array.range ext).foldl (fun acc j =>
        let zj := o.z[fixed.size + j]!
        acc * (if (y >>> j) % 2 == 1 then zj else (1 : F128) + zj)) (1 : F128)
      res[y]! + c.smul tail
  for cs in st.conss do
    let fixed := (levels.extract cs.start levels.size).foldl (fun acc l => acc ++ l.extract 1 l.size) #[]
    if fixed.size + ext != cs.cols then throw "ligerito: consistency dimension"
    let ea := eqTable cs.alpha
    let scale := prodFrom cs.start
    let mut add : Array F256 := Array.replicate (2 ^ ext) 0
    for j in [0:cs.pos.size] do
      let wh := whats sv cs.pos[j]! cs.cols
      let pj := (Array.range fixed.size).foldl (fun acc i => acc * ((1 : F256) + fixed[i]! * F256.ofF ((1 : F128) + wh[i]!))) (1 : F256)
      let coef := pj.smul (ea[j]!)
      add := (Array.range (2 ^ ext)).map fun y =>
        let tj := (Array.range ext).foldl (fun acc i => if (y >>> i) % 2 == 1 then acc * wh[fixed.size + i]! else acc) (1 : F128)
        add[y]! + coef.smul tj
    res := (Array.range (2 ^ ext)).map fun y => res[y]! + (add[y]! * scale).smul cs.beta
  let yr := p.finalProof.yr
  let lhs := (Array.range (2 ^ ext)).foldl (fun acc y => acc + res[y]! * ⟨yr[2 * y]!, yr[2 * y + 1]!⟩) (0 : F256)
  if lhs != st.s then throw "ligerito: final check failed"
  if st.ood != p.oodValues.size || st.qn != p.queryNonces.size || st.cn != p.consistencyNonces.size
      || st.cbn != p.claimNonces.size then throw "ligerito: leftover proof lists"
  done st

/-- The final check, then the record of level 0 its constraints read. Level
    0 has one out-of-domain sample, the first. -/
def settle (sch : _root_.Flock.Schedule) (T : F128) (p : LigeritoProof) (basisAt : Array F256 → Nat → Array F256)
    (lanes : Lanes) (levels : Array (Array F256)) : LM L0Rec :=
  finalCheck (p := p) (basisAt := basisAt) (n := sch.n) (ext := lastSize sch) (initCh := lanes.1) (levels := levels) fun st =>
    return { target := T, ood := #[((st.oods[0]!).beta, p.oodValues[0]!)], challenges := lanes.1, rho := lanes.2 }

/-- The whole opening, from the first sample to the final check. -/
def openingBody (ms : MerkleScheme) (sch : _root_.Flock.Schedule) (T : F128) (cap : Array ByteArray) (p : LigeritoProof)
    (basisAt : Array F256 → Nat → Array F256) : LM L0Rec := do
  firstSample p sch.n
  let lanes ← steps (fun j => laneRound hide p (j + 1 == sch.k0)) sch.k0 (#[],(0,0))
  nextLevel p p.recursiveCaps[0]! (remaining sch 0) 0
  let lv := lvl sch 0
  let r ← queries ms p lv cap p.initialProof (2 ^ lv.lanes + extraLanes hide) (foldedLanes hide lv) lanes.1
  batch p (withHidden hide lv p.initialProof lanes.2 r.1 r.2) (sch.n - sch.k0) 0 r.1
  let levels ← steps (levelRound ms sch p) (sch.levels.size - 1) #[]
  settle sch T p basisAt lanes levels

def openingInit (T : F128) : LState := ⟨F256.ofF T, ⟨0, 0, 0⟩, 0, 0, 0, 0, 0, #[], #[]⟩

def opening (ms : MerkleScheme) (sch : _root_.Flock.Schedule) (T : F128) (cap : Array ByteArray) (p : LigeritoProof)
    (basisAt : Array F256 → Nat → Array F256) : TM L0Rec := do
  openingStart hide T cap p
  (·.1) <$> (openingBody hide ms sch T cap p basisAt).run (openingInit T)

end Verity.Flock.Argument.Verifier
