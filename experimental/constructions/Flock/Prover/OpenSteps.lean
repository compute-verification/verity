module

public import constructions.Flock.Prover.Commit
public import constructions.Flock.Verifier.Opening
public import constructions.Flock.Verifier.Positions

/-! The pure steps of the honest prover's Ligerito opening. The prover folds
    the word it opens and the weight its claim is about together, so the
    claim stays the sum of their products. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Flock.Argument.Prover
open _root_.Flock
open _root_.Flock.Transcript
open Verity.Local
open Verifier (lvl remaining)
export FlockComplete (foldK roundPoly splitK liftU embedF addScaled mleF consW flat)

/-- The prover's messages of an opening so far, and the transcript after them. -/
structure Sent where
  messages : Array (F256 × F256) := #[]
  oods : Array F128 := #[]
  queryNonces : Array UInt64 := #[]
  consistencyNonces : Array UInt64 := #[]
  claimNonces : Array UInt64 := #[]
  transcript : Transcript

section Sending
variable {C : Type} (ch : Channel C)

/-- The opening's actions: the prover's, with the messages it has sent. -/
abbrev OM (C : Type) := StateT Sent (StateT C V)

/-- An action on the transcript alone. -/
def act {α : Type} (x : PM C α) : OM C α := fun s => do
  let r ← x s.transcript
  return (r.1,{ s with transcript := r.2 })

/-- Send the framed bytes and take n coins of the live round. -/
def draw (kind : UInt8) (n : Nat) : OM C (Array F128) := act (squeezeP ch kind n)

def put (x : TM Unit) : OM C Unit := act (liftTM x)

def sendMessage (m : F256 × F256) : OM C Unit := do
  modify fun s => { s with messages := s.messages.push m }
  put (absorbK m.1)
  put (absorbK m.2)

/-- An out-of-domain value. -/
def sendValue (y : F128) : OM C Unit := do
  modify fun s => { s with oods := s.oods.push y }
  put (absorbF y)

def sendCap (cap : Array ByteArray) : OM C Unit := put (absorbBytes (flat cap))

/-- The one nonce the verifier accepts. -/
def queryNonce : OM C Unit := do
  modify fun s => { s with queryNonces := s.queryNonces.push 0 }
  put (pow 0)

def consistencyNonce : OM C Unit := do
  modify fun s => { s with consistencyNonces := s.consistencyNonces.push 0 }
  put (pow 0)

def claimNonce : OM C Unit := do
  modify fun s => { s with claimNonces := s.claimNonces.push 0 }
  put (pow 0)
end Sending

/-- What the prover folds together. -/
structure Front where
  word : Array F256
  weight : Array F256

/-- The coin of a lane round. -/
def coinOf (c : Array F128) : F256 := ⟨c.getD 0 0,c.getD 1 0⟩

variable {C : Type} (ch : Channel C) (ms : MerkleScheme)

/-- Both tables folded at the coin, and split after a level's last round. -/
def foldWord (last : Bool) (c : Array F128) (w : Array F256) : Array F256 :=
  if last then embedF (splitK (foldK (coinOf c) w)) else foldK (coinOf c) w
def foldWeight (last : Bool) (c : Array F128) (w : Array F256) : Array F256 :=
  if last then liftU (foldK (coinOf c) w) else foldK (coinOf c) w

/-- Fold at a lane round's coin, and send the next round polynomial, covered. -/
def foldLane (cover : F256 × F256 → F256 × F256) (last : Bool) (c : Array F128) (f : Front) : OM C Front := do
  sendMessage (cover (roundPoly (foldWord last c f.word) (foldWeight last c f.weight)))
  return ⟨foldWord last c f.word,foldWeight last c f.weight⟩

/-- One lane round. -/
def lane (last : Bool) (f : Front) : OM C Front := do
  let c ← draw ch 2 2
  foldLane (fun m => m) last c f

def lanes (n : Nat) (last : Nat → Bool) (f : Front) : OM C Front := steps (fun j => lane ch (last j)) n f

/-- Batch a claim of weight `more` on the table into the one kept, behind its message. -/
def join (g : Array F128) (more : Array F256) (f : Front) : OM C Front := do
  sendMessage (roundPoly (embedF g) more)
  claimNonce
  let b ← draw ch 1 1
  return ⟨f.word,addScaled f.weight more (b.getD 0 0)⟩

/-- One out-of-domain sample of a table, batched into the claim. -/
def sampled (g : Array F128) (dim : Nat) (f : Front) : OM C Front := do
  let z ← draw ch 2 dim
  sendValue (mleF g z)
  join ch g (embedF (eqTable z)) f

/-- A level's queries: its openings, and the weight of the sum they enforce. -/
def asked (lv : Level) (cm : Commit) : OM C (LevelProof × Array F128) := do
  queryNonce
  let coins ← draw ch 2 lv.q
  consistencyNonce
  let alpha ← draw ch 2 (Nat.log2 (lv.q - 1) + 1)
  return (openings ms cm (lv.d - lv.cap) (Verifier.queryCount lv) (positions lv coins),
    consW lv.cols (positions lv coins) alpha)

/-- What a level passes up. -/
structure Standing where
  front : Front
  held : Commit
  caps : Array (Array ByteArray)
  proofs : Array LevelProof

/-- A split word read back as the next level's table. -/
def tableOf (word : Array F256) : Array F128 := word.map F256.c0

/-- The commitment to a level's table. -/
def commitTo (lv : Level) (salts : Array ByteArray) (g : Array F128) : Commit :=
  committed ms lv.cap lv.d (encodeRows lv g) salts

variable (sch : _root_.Flock.Schedule) (salts : Array (Array ByteArray))

/-- The levels' leaf salts, each fitted to the scheme's salt. -/
def fitted (salt : Nat → Nat → ByteArray) : Array (Array ByteArray) :=
  (Array.range sch.levels.size).map fun l => (Array.range (2 ^ (lvl sch l).d)).map fun q => fitBytes ms.saltBytes (salt l q)

/-- After level a's lane rounds: commit to the next table, sample it twice
    out of the domain, answer level a's queries and batch their sum. -/
def rise (a : Nat) (s : Standing) : OM C Standing := do
  let g := tableOf s.front.word
  let cm := commitTo ms (lvl sch (a + 1)) salts[a + 1]! g
  sendCap cm.cap
  let f ← steps (fun _ => sampled ch g (remaining sch a)) 2 s.front
  let q ← asked ch ms (lvl sch a) s.held
  let f ← join ch g (liftU (embedF q.2)) f
  return ⟨f,cm,s.caps.push cm.cap,s.proofs.push q.1⟩

/-- Level i + 1, below the last. -/
def level (i : Nat) (s : Standing) : OM C Standing := do
  let f ← lanes ch 4 (fun j => j + 1 == 4) s.front
  rise ch ms sch salts (i + 1) { s with front := f }

/-- The last level sends the folded word itself. Its last message is of the
    word before any split. -/
def lastLevel (lv : Level) (s : Standing) : OM C FinalProof := do
  let f ← lanes ch 4 (fun _ => false) s.front
  let yr := splitK f.word
  put (yr.forM absorbF)
  let q ← asked ch ms lv s.held
  claimNonce
  let _ ← draw ch 1 1
  return ⟨yr,q.1.rows,q.1.siblings,q.1.salts⟩

/-- An opening's program, of its transcript alone: it starts with nothing sent. -/
def bare {α : Type} (x : OM C α) : PM C α := fun t => (fun r => (r.1,r.2.transcript)) <$> x.run { transcript := t }

/-- How level 0 is sent: what ends the statement, and what covers its
    out-of-domain value and its messages. -/
structure Cover where
  opens : TM Unit := pure ()
  value : F128 → F128 := fun y => y
  message : Nat → F256 × F256 → F256 × F256 := fun _ m => m

/-- The statement, and level 0's out-of-domain sample, which has no message.
    Beside the front, the sample's coin and the value sent. -/
def begin_ (cover : Cover) (T : F128) (cap : Array ByteArray) (g basis : Array F128) : OM C (Front × F128 × F128) := do
  put (label "flock-ligerito-basis-f256-split-v0")
  put (absorbF T)
  sendCap cap
  put cover.opens
  let z ← draw ch 2 sch.n
  sendValue (cover.value (mleF g z))
  claimNonce
  let b ← draw ch 1 1
  let f : Front := ⟨embedF g,addScaled (embedF basis) (embedF (eqTable z)) (b.getD 0 0)⟩
  sendMessage (cover.message 0 (roundPoly f.word f.weight))
  return (f,b.getD 0 0,cover.value (mleF g z))

def proofOf (cap : Array ByteArray) (caps : Array (Array ByteArray)) (proofs : Array LevelProof) (last : FinalProof)
    (sent : Sent) : LigeritoProof where
  initialCap := cap
  initialProof := proofs[0]!
  recursiveCaps := caps
  recursiveProofs := proofs.extract 1 proofs.size
  finalProof := last
  messages := sent.messages
  queryNonces := sent.queryNonces
  oodValues := sent.oods
  claimNonces := sent.claimNonces
  consistencyNonces := sent.consistencyNonces

/-- **The opening from the front that level 0's lane rounds leave.** Plain and masked Flock differ in what comes before. -/
def openFrom (cm : Commit) (f : Front) : OM C LigeritoProof := do
  let s ← rise ch ms sch salts 0 ⟨f,cm,#[],#[]⟩
  let s ← steps (level ch ms sch salts) (sch.levels.size - 2) s
  let last ← lastLevel ch ms (lvl sch (sch.levels.size - 1)) s
  return proofOf cm.cap s.caps s.proofs last (← get)

/-- The whole opening of the table g, committed as cm, for the claim Σ g · basis = T. -/
def opening (T : F128) (cm : Commit) (g basis : Array F128) : OM C LigeritoProof := do
  let r ← begin_ ch sch {} T cm.cap g basis
  let f ← lanes ch sch.k0 (fun j => j + 1 == sch.k0) r.1
  openFrom ch ms sch salts cm f

end Verity.Flock.Argument.Prover
