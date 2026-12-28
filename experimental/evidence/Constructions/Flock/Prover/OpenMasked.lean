import evidence.Constructions.Flock.Prover.OpenSteps

/-! Masked Flock's start of level 0, from the prover's side: its rows carry
    four more lanes and a padding, its out-of-domain value and lane messages
    are sent behind pads, and its last lane round blinds the claim. What it
    leaves is the front the shared opening (`openFrom`) goes on from. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Prover
open _root_.Flock
open _root_.Flock.Transcript
open _root_.Flock.Zk (Level0Msgs L0Rec LABEL_OPEN LABEL_CLOSE EXTRA_LANES PadLayout)
open Verifier (lvl)

/-- What hides level 0: the pads and their layout, the repetition, the padding's length, and the table's extra lanes
    and each lane's padding. -/
structure Masking where
  lay : PadLayout
  h : Array F128
  rep : Nat
  tPad : Nat
  extra : Nat → Nat → F128
  lanePad : Nat → Nat → F128

variable (mk : Masking)

section Rows
/-- Lane l's padding at a position whose Ŵs are ws. -/
def padOf (ws : Array F128) (logMsg : Nat) (mu : Array F128) : F128 := (Zk.padAt ws logMsg (mu.map F256.ofF)).c0

/-- **Level 0's padded codeword**: the table's lanes, then the extra lanes, each entry its lane's encoding plus its
    padding. -/
def maskedCodeword (lv : Level) (g : Array F128) : Array (Array F128) :=
  let lanes := 2 ^ lv.lanes
  let sv := svTable (lv.cols + 1)
  let mus := (Array.range (lanes + EXTRA_LANES)).map fun l => (Array.range mk.tPad).map (mk.lanePad l)
  (Array.range (2 ^ lv.d)).map fun q =>
    let xh := novel sv q lv.cols
    let ws := whats sv q (lv.cols + 1)
    (Array.range (lanes + EXTRA_LANES)).map fun l =>
      let v : Nat → F128 := if l < lanes then fun c => g[c * lanes + l]! else mk.extra (l - lanes)
      total (2 ^ lv.cols) (fun c => v c * xh[c]!) + padOf ws lv.cols mus[l]!
end Rows

section Steps
/-- A message behind lane round j's pads. -/
def maskMsg (j : Nat) (m : F256 × F256) : F256 × F256 :=
  (m.1 + ⟨mk.h[mk.lay.lgMsg j 0]!,mk.h[mk.lay.lgMsg j 1]!⟩,m.2 + ⟨mk.h[mk.lay.lgMsg j 2]!,mk.h[mk.lay.lgMsg j 3]!⟩)

def dotK (a b : Array F256) : F256 := (List.range a.size).foldl (fun acc c => acc + a[c]! * b[c]!) 0

/-- The coin of a lane round drawn after s. -/
def laneCoin (tape : Tape) (s : Sent) : F256 := ⟨(s.draw tape 2 2).1.getD 0 0,(s.draw tape 2 2).1.getD 1 0⟩

/-- The statement, the open label, and level 0's out-of-domain sample, its value behind a pad. -/
def maskedPoint (tape : Tape) (n : Nat) (T : F128) (cap : Array ByteArray) (t : Transcript) : Array F128 × Sent :=
  ((((({ transcript := t } : Sent).put (label "flock-ligerito-basis-f256-split-v0")).put (absorbF T)).cap cap).put
    (label LABEL_OPEN)).draw tape 2 n

def maskedValue (tape : Tape) (n : Nat) (T : F128) (cap : Array ByteArray) (g : Array F128) (t : Transcript) : F128 :=
  valueAt g (maskedPoint tape n T cap t).1 + mk.h[mk.lay.lgOod 0]!

def maskedClaimCoin (tape : Tape) (n : Nat) (T : F128) (cap : Array ByteArray) (g : Array F128) (t : Transcript) :
    Array F128 × Sent :=
  (((maskedPoint tape n T cap t).2.value (maskedValue mk tape n T cap g t)).claimNonce).draw tape 1 1

/-- Level 0's first message, behind its pads. -/
def maskedBegin (tape : Tape) (n : Nat) (T : F128) (cap : Array ByteArray) (g basis : Array F128) (t : Transcript) :
    Front :=
  let word := embedded g
  let weight := batched (embedded basis) (embedded (eqTable (maskedPoint tape n T cap t).1))
    ((maskedClaimCoin mk tape n T cap g t).1.getD 0 0)
  ⟨word,weight,(maskedClaimCoin mk tape n T cap g t).2.send (maskMsg mk 0 (roundMessage word weight))⟩

/-- Level 0's lane round j below its last: the next message behind round j + 1's pads. -/
def maskedLane (tape : Tape) (j : Nat) (f : Front) : Front :=
  let word := fold (laneCoin tape f.sent) f.word
  let weight := fold (laneCoin tape f.sent) f.weight
  ⟨word,weight,(f.sent.draw tape 2 2).2.send (maskMsg mk (j + 1) (roundMessage word weight))⟩

/-- Level 0's lane rounds below the last, and their coins. -/
def maskedLanes (tape : Tape) (n : Nat) (f : Front) : Front × Array F256 :=
  (List.range' 0 n).foldl (fun p j => (maskedLane mk tape j p.1,p.2.push (laneCoin tape p.1.sent))) (f,#[])

/-- What the last lane round of level 0 folds. -/
def lastWord (tape : Tape) (f : Front) : Array F256 := fold (laneCoin tape f.sent) f.word
def lastWeight (tape : Tape) (f : Front) : Array F256 := fold (laneCoin tape f.sent) f.weight

/-- The repetition's pair of extra lanes. -/
def pairLane (tape : Tape) (f : Front) (i : Nat) : Array F128 :=
  (Array.range (lastWord tape f).size).map (mk.extra (2 * mk.rep + i))

/-- Their sums against the weight, behind their pads. -/
def pairSum (tape : Tape) (f : Front) (i : Nat) : F256 :=
  dotK (lastWeight tape f) (embedded (pairLane mk tape f i)) + ⟨mk.h[mk.lay.lgE i 0]!,mk.h[mk.lay.lgE i 1]!⟩

/-- The pair's coins, drawn after its sums. -/
def pairCoins (tape : Tape) (f : Front) : Sent × F256 × F256 :=
  let s := (((f.sent.draw tape 2 2).2.put (absorbK (pairSum mk tape f 0))).put (absorbK (pairSum mk tape f 1)))
  (((s.draw tape 2 2).2.draw tape 2 2).2,laneCoin tape s,laneCoin tape (s.draw tape 2 2).2)

/-- The blinded table: the folded one plus the pair weighted by its coins. -/
def blindedWord (tape : Tape) (f : Front) : Array F256 :=
  let r := (pairCoins mk tape f).2
  (Array.range (lastWord tape f).size).map fun c =>
    (lastWord tape f)[c]! + r.1.smul (pairLane mk tape f 0)[c]! + r.2.smul (pairLane mk tape f 1)[c]!

/-- Level 0's hiding messages: the pair's sums, the blinded claim, and the padding's combination at the lanes' coins. -/
def hidingMsgs (lanes : Nat) (tape : Tape) (coins : Array F256) (f : Front) : Level0Msgs :=
  let r := (pairCoins mk tape f).2
  let ef := eqTableK (coins.push (laneCoin tape f.sent))
  ⟨pairSum mk tape f 0,pairSum mk tape f 1,dotK (lastWeight tape f) (blindedWord mk tape f),
   (Array.range mk.tPad).map fun i => (List.range lanes).foldl (fun acc l => acc + (ef[l]!).smul (mk.lanePad l i))
     (r.1.smul (mk.lanePad (lanes + 2 * mk.rep) i) + r.2.smul (mk.lanePad (lanes + 2 * mk.rep + 1) i))⟩

/-- **The last lane round of level 0**: the pair's sums and coins, the close label, the blinded claim and the
    padding's combination, then the split blinded table's message, sent in the clear. -/
def blindLane (lanes : Nat) (tape : Tape) (coins : Array F256) (f : Front) : Front :=
  let z := hidingMsgs mk lanes tape coins f
  let s := ((((pairCoins mk tape f).1.put (label LABEL_CLOSE)).put (absorbK z.tPrime)).put
    (absorbSlice (z.ybar.foldl (fun acc v => (acc.push v.c0).push v.c1) #[])))
  ⟨embedded (split (blindedWord mk tape f)),lifted (lastWeight tape f),
   s.send (roundMessage (embedded (split (blindedWord mk tape f))) (lifted (lastWeight tape f)))⟩

/-- What masked level 0's start leaves: the front the shared opening goes on from, the hiding messages, and the lane
    phase's record. -/
structure Started where
  front : Front
  msgs : Level0Msgs
  record : L0Rec

/-- **Masked level 0's start**, its k0 lane rounds the last of which blinds. -/
def maskedStart (sch : _root_.Flock.Schedule) (tape : Tape) (T : F128) (cap : Array ByteArray) (g basis : Array F128)
    (t : Transcript) : Started :=
  let f := maskedBegin mk tape sch.n T cap g basis t
  let ls := maskedLanes mk tape (sch.k0 - 1) f
  let lanes := 2 ^ (lvl sch 0).lanes
  ⟨blindLane mk lanes tape ls.2 ls.1,hidingMsgs mk lanes tape ls.2 ls.1,
   { target := T, ood := #[((maskedClaimCoin mk tape sch.n T cap g t).1.getD 0 0,maskedValue mk tape sch.n T cap g t)],
     challenges := ls.2.push (laneCoin tape ls.1.sent), rho := (pairCoins mk tape ls.1).2 }⟩

/-- The coins the prover stops at: the pair's are dependent. -/
def stopped (sch : _root_.Flock.Schedule) (tape : Tape) (T : F128) (cap : Array ByteArray) (g basis : Array F128)
    (t : Transcript) : Bool :=
  !Zk.rhoIndependent (maskedStart mk sch tape T cap g basis t).record.rho
end Steps

variable (ms : MerkleScheme)

/-- **Masked Flock's opening**: the shared opening from masked level 0's start. -/
def maskedOpening (sch : _root_.Flock.Schedule) (tape : Tape) (salts : Array (Array ByteArray)) (T : F128)
    (cm : Committed) (g basis : Array F128) (t : Transcript) : LigeritoProof × Transcript :=
  openFrom ms sch tape salts cm (maskedStart mk sch tape T cm.cap g basis t).front

end Verity.Flock.Argument.Prover
