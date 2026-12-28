import evidence.Constructions.Flock.Prover.Commit
import evidence.Constructions.Flock.Verifier.Opening
import evidence.Constructions.Flock.Verifier.Positions

/-! The pure steps of the honest prover's Ligerito opening. The prover folds
    the word it opens and the weight its claim is about together, so the
    claim stays the sum of their products. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Prover
open _root_.Flock
open _root_.Flock.Transcript
open Verity.Local
open Verifier (lvl remaining)

section Tables
/-- A table's fold at r on its low variable. -/
def fold (r : F256) (a : Array F256) : Array F256 :=
  (Array.range (a.size / 2)).map fun k => a[2 * k]! + r * (a[2 * k + 1]! + a[2 * k]!)

/-- The round polynomial of Σ word · weight in the low variable: its value
    at 0 and its leading coefficient. -/
def roundMessage (word weight : Array F256) : F256 × F256 :=
  let h := word.size / 2
  ((List.range h).foldl (fun acc k => acc + word[2 * k]! * weight[2 * k]!) 0,
   (List.range h).foldl (fun acc k =>
     acc + (word[2 * k]! + word[2 * k + 1]!) * (weight[2 * k]! + weight[2 * k + 1]!)) 0)

/-- A word as a table over the small field, the two coordinates of each entry side by side. -/
def split (word : Array F256) : Array F128 := word.foldl (fun acc v => (acc.push v.c0).push v.c1) #[]

/-- The weight on a split word. -/
def lifted (weight : Array F256) : Array F256 :=
  weight.foldl (fun acc v => (acc.push v).push (F256.u * v)) #[]

def embedded (g : Array F128) : Array F256 := g.map F256.ofF

/-- weight + b · more -/
def batched (weight more : Array F256) (b : F128) : Array F256 :=
  (Array.range weight.size).map fun i => weight[i]! + (more[i]!).smul b

/-- A table's multilinear extension at z. -/
def valueAt (g z : Array F128) : F128 :=
  let e := eqTable z
  total g.size fun x => g[x]! * e[x]!

/-- The weight of the sum a level's queries enforce. -/
def rowWeight (cols : Nat) (positions : Array Nat) (alpha : Array F128) : Array F128 :=
  let ea := eqTable alpha
  let sv := svTable (cols + 1)
  let xs := positions.map fun p => novel sv p cols
  (Array.range (2 ^ cols)).map fun c => total positions.size fun j => ea[j]! * (xs[j]!)[c]!
end Tables

section Sending
/-- The transcript after an action that only absorbs. -/
def absorbed (x : TM Unit) (t : Transcript) : Transcript :=
  match x t with
  | .ok r => r.2
  | .error _ => t

namespace Sent
def put (x : TM Unit) (s : Sent) : Sent := { s with transcript := absorbed x s.transcript }

def send (m : F256 × F256) (s : Sent) : Sent :=
  put (absorbK m.2) (put (absorbK m.1) { s with messages := s.messages.push m })

/-- An out-of-domain value. -/
def value (y : F128) (s : Sent) : Sent := put (absorbF y) { s with oods := s.oods.push y }

def cap (c : Array ByteArray) (s : Sent) : Sent := put (absorbBytes (c.foldl (· ++ ·) ByteArray.empty)) s

/-- The one nonce the verifier accepts. -/
def queryNonce (s : Sent) : Sent := put (pow 0) { s with queryNonces := s.queryNonces.push 0 }
def consistencyNonce (s : Sent) : Sent := put (pow 0) { s with consistencyNonces := s.consistencyNonces.push 0 }
def claimNonce (s : Sent) : Sent := put (pow 0) { s with claimNonces := s.claimNonces.push 0 }

/-- Send the framed bytes and take n coins of the live round. -/
def draw (tape : Tape) (kind : UInt8) (n : Nat) (s : Sent) : Array F128 × Sent :=
  let c := framed s.transcript kind n
  if n = 0 then (#[],{ s with transcript := { s.transcript with pending := c } })
  else
    let coins := (Array.range n).map (tape s.transcript.k)
    (coins,{ s with transcript := { s.transcript with pending := ByteArray.empty, k := s.transcript.k + 1, rounds := s.transcript.rounds.push ⟨n,ByteArray.empty,coins,some c⟩ } })
end Sent
end Sending

/-- What the prover folds, and what it has sent. -/
structure Front where
  word : Array F256
  weight : Array F256
  sent : Sent

/-- One lane round: fold both tables at the live coin, split them after the
    level's last round, and send the next round polynomial. -/
def lane (tape : Tape) (last : Bool) (f : Front) : Front :=
  let d := f.sent.draw tape 2 2
  let r : F256 := ⟨d.1.getD 0 0,d.1.getD 1 0⟩
  let word := if last then embedded (split (fold r f.word)) else fold r f.word
  let weight := if last then lifted (fold r f.weight) else fold r f.weight
  ⟨word,weight,d.2.send (roundMessage word weight)⟩

/-- One out-of-domain sample of a table, batched into the claim. -/
def sampled (tape : Tape) (g : Array F128) (dim : Nat) (f : Front) : Front :=
  let z := f.sent.draw tape 2 dim
  let basis := embedded (eqTable z.1)
  let b := (((z.2.value (valueAt g z.1)).send (roundMessage (embedded g) basis)).claimNonce).draw tape 1 1
  ⟨f.word,batched f.weight basis (b.1.getD 0 0),b.2⟩

/-- What a level's queries leave: its openings, and the weight of the sum they enforce. -/
structure Asked where
  opened : LevelProof
  weight : Array F128
  sent : Sent

variable (ms : MerkleScheme)

def asked (tape : Tape) (lv : Level) (cm : Committed) (s : Sent) : Asked :=
  let coins := s.queryNonce.draw tape 2 lv.q
  let alpha := coins.2.consistencyNonce.draw tape 2 (Nat.log2 (lv.q - 1) + 1)
  let ps := positions lv coins.1
  ⟨openings ms cm (lv.d - lv.cap) (Verifier.queryCount lv) ps,rowWeight lv.cols ps alpha.1,alpha.2⟩

/-- Batch the sum the queries enforce, on the next level's table. -/
def joined (tape : Tape) (g v : Array F128) (f : Front) : Front :=
  let more := lifted (embedded v)
  let b := (f.sent.send (roundMessage (embedded g) more)).claimNonce.draw tape 1 1
  ⟨f.word,batched f.weight more (b.1.getD 0 0),b.2⟩

/-- What a level passes up. -/
structure Standing where
  front : Front
  held : Committed
  caps : Array (Array ByteArray)
  proofs : Array LevelProof

/-- A split word read back as the next level's table. -/
def tableOf (word : Array F256) : Array F128 := word.map F256.c0

/-- Level a + 1's commitment, of what level a's lane rounds leave. -/
def nextOf (sch : _root_.Flock.Schedule) (salts : Array (Array ByteArray)) (a : Nat) (s : Standing) : Committed :=
  let lv := lvl sch (a + 1)
  committed ms lv.cap lv.d (codeword lv (tableOf s.front.word)) salts[a + 1]!

/-- Its cap sent, and two out-of-domain samples of its table. -/
def sampledOf (sch : _root_.Flock.Schedule) (tape : Tape) (salts : Array (Array ByteArray)) (a : Nat) (s : Standing) :
    Front :=
  (List.range' 0 2).foldl (fun f _ => sampled tape (tableOf s.front.word) (remaining sch a) f)
    { s.front with sent := s.front.sent.cap (nextOf ms sch salts a s).cap }

def askedOf (sch : _root_.Flock.Schedule) (tape : Tape) (salts : Array (Array ByteArray)) (a : Nat) (s : Standing) : Asked :=
  asked ms tape (lvl sch a) s.held (sampledOf ms sch tape salts a s).sent

/-- After level a's lane rounds: commit to the next table, sample it twice
    out of the domain, and answer level a's queries. -/
def rise (sch : _root_.Flock.Schedule) (tape : Tape) (salts : Array (Array ByteArray)) (a : Nat) (s : Standing) : Standing :=
  let q := askedOf ms sch tape salts a s
  ⟨joined tape (tableOf s.front.word) q.weight { sampledOf ms sch tape salts a s with sent := q.sent },nextOf ms sch salts a s,
    s.caps.push (nextOf ms sch salts a s).cap,s.proofs.push q.opened⟩

def lanes (tape : Tape) (n : Nat) (last : Nat → Bool) (f : Front) : Front :=
  (List.range' 0 n).foldl (fun f j => lane tape (last j) f) f

/-- Level i + 1, below the last. -/
def level (sch : _root_.Flock.Schedule) (tape : Tape) (salts : Array (Array ByteArray)) (i : Nat) (s : Standing) : Standing :=
  rise ms sch tape salts (i + 1) { s with front := lanes tape 4 (fun j => j + 1 == 4) s.front }

/-- The last level sends the folded word itself. Its last message is of the
    word before any split. -/
def lastLevel (lv : Level) (tape : Tape) (s : Standing) : FinalProof × Sent :=
  let f := lanes tape 4 (fun _ => false) s.front
  let yr := split f.word
  let q := asked ms tape lv s.held (yr.foldl (fun s x => s.put (absorbF x)) f.sent)
  (⟨yr,q.opened.rows,q.opened.siblings,q.opened.salts⟩,(q.sent.claimNonce.draw tape 1 1).2)

/-- The statement, and level 0's out-of-domain sample, which has no message. -/
def begin_ (tape : Tape) (n : Nat) (T : F128) (cap : Array ByteArray) (g basis : Array F128) (t : Transcript) : Front :=
  let s : Sent := { transcript := t }
  let s := ((s.put (label "flock-ligerito-basis-f256-split-v0")).put (absorbF T)).cap cap
  let z := s.draw tape 2 n
  let b := (z.2.value (valueAt g z.1)).claimNonce.draw tape 1 1
  let word := embedded g
  let weight := batched (embedded basis) (embedded (eqTable z.1)) (b.1.getD 0 0)
  ⟨word,weight,b.2.send (roundMessage word weight)⟩

/-- Level 0's queries, then the levels below the last, from the front its lane rounds leave. -/
def climbedFrom (sch : _root_.Flock.Schedule) (tape : Tape) (salts : Array (Array ByteArray)) (cm : Committed)
    (f : Front) : Standing :=
  (List.range' 0 (sch.levels.size - 2)).foldl (fun s i => level ms sch tape salts i s) (rise ms sch tape salts 0 ⟨f,cm,#[],#[]⟩)

/-- Level 0's lanes and queries, then the levels below the last. -/
def climbed (sch : _root_.Flock.Schedule) (tape : Tape) (salts : Array (Array ByteArray)) (cm : Committed) (f : Front) : Standing :=
  climbedFrom ms sch tape salts cm (lanes tape sch.k0 (fun j => j + 1 == sch.k0) f)

def proofOf (cm : Committed) (s : Standing) (last : FinalProof × Sent) : LigeritoProof where
  initialCap := cm.cap
  initialProof := s.proofs[0]!
  recursiveCaps := s.caps
  recursiveProofs := s.proofs.extract 1 s.proofs.size
  finalProof := last.1
  messages := last.2.messages
  queryNonces := last.2.queryNonces
  oodValues := last.2.oods
  claimNonces := last.2.claimNonces
  consistencyNonces := last.2.consistencyNonces

/-- **The opening** of the table committed as cm, from the front level 0's start leaves after its lane rounds:
    plain Flock's (`opening`) or masked Flock's (`OpenMasked`). -/
def openFrom (sch : _root_.Flock.Schedule) (tape : Tape) (salts : Array (Array ByteArray)) (cm : Committed) (f : Front) :
    LigeritoProof × Transcript :=
  let s := climbedFrom ms sch tape salts cm f
  let last := lastLevel ms (lvl sch (sch.levels.size - 1)) tape s
  (proofOf cm s last,last.2.transcript)

/-- The whole plain opening of the table g, committed as cm, for the claim Σ g · basis = T. -/
def opening (sch : _root_.Flock.Schedule) (tape : Tape) (salts : Array (Array ByteArray)) (T : F128) (cm : Committed)
    (g basis : Array F128) (t : Transcript) : LigeritoProof × Transcript :=
  openFrom ms sch tape salts cm (lanes tape sch.k0 (fun j => j + 1 == sch.k0) (begin_ tape sch.n T cm.cap g basis t))

end Verity.Flock.Argument.Prover
