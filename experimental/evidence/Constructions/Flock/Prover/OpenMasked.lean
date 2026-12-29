import evidence.Constructions.Flock.Prover.OpenSteps

/-! Masked Flock's start of level 0, from the prover's side: its rows carry
    four more lanes and a padding, its out-of-domain value and lane messages
    are sent behind pads, and its last lane round blinds the claim. The
    opening goes on from the front it leaves as plain Flock's does. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Prover
open _root_.Flock
open _root_.Flock.Transcript
open _root_.Flock.Zk (Level0Msgs L0Rec LABEL_OPEN LABEL_CLOSE EXTRA_LANES PadLayout)
open Verity.Local
open Verifier (lvl)

/-- What hides level 0: the pads and their layout, the repetition, the
    padding's length, and the table's extra lanes and each lane's padding. -/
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

/-- **Level 0's padded codeword**: the table's lanes, then the extra lanes,
    each entry its lane's encoding plus its padding. -/
def maskedCodeword (lv : Level) (g : Array F128) : Array (Array F128) :=
  let lanes := 2 ^ lv.lanes
  let sv := svTable (lv.cols + 1)
  let mus := (Array.range (lanes + EXTRA_LANES)).map fun l => (Array.range mk.tPad).map (mk.lanePad l)
  (Array.range (2 ^ lv.d)).map fun q =>
    let xh := novel sv q lv.cols
    let ws := whats sv q (lv.cols + 1)
    (Array.range (lanes + EXTRA_LANES)).map fun l =>
      let v : Nat → F128 := if l < lanes then fun c => g[c * lanes + l]! else mk.extra (l - lanes)
      sumF (2 ^ lv.cols) (fun c => v c * xh[c]!) + padOf ws lv.cols mus[l]!
end Rows

section Tables
/-- A message behind lane round j's pads. -/
def maskMsg (j : Nat) (m : F256 × F256) : F256 × F256 :=
  (m.1 + ⟨mk.h[mk.lay.lgMsg j 0]!,mk.h[mk.lay.lgMsg j 1]!⟩,m.2 + ⟨mk.h[mk.lay.lgMsg j 2]!,mk.h[mk.lay.lgMsg j 3]!⟩)

def Masking.cover : Cover where
  opens := label LABEL_OPEN
  value := fun y => y + mk.h[mk.lay.lgOod 0]!
  message := maskMsg mk

def dotK (a b : Array F256) : F256 := (List.range a.size).foldl (fun acc c => acc + a[c]! * b[c]!) 0

/-- The repetition's pair of extra lanes, as long as the folded word. -/
def pairLane (word : Array F256) (i : Nat) : Array F128 := (Array.range word.size).map (mk.extra (2 * mk.rep + i))

/-- Their sums against the weight, behind their pads. -/
def pairSums (word weight : Array F256) : F256 × F256 :=
  (dotK weight (embedded (pairLane mk word 0)) + ⟨mk.h[mk.lay.lgE 0 0]!,mk.h[mk.lay.lgE 0 1]!⟩,
   dotK weight (embedded (pairLane mk word 1)) + ⟨mk.h[mk.lay.lgE 1 0]!,mk.h[mk.lay.lgE 1 1]!⟩)

/-- The pair's coins, refused when they are dependent. -/
def pairCoins (a b : Array F128) : V (F256 × F256) :=
  if !Zk.rhoIndependent (coinOf a,coinOf b) then
    throw "PROVER-STOPPED: degenerate coins: rho_0, rho_1 dependent over F128"
  else pure (coinOf a,coinOf b)

/-- The folded word plus the pair weighted by its coins. -/
def blinded (rho : F256 × F256) (word : Array F256) : Array F256 :=
  (Array.range word.size).map fun c =>
    word[c]! + rho.1.smul (pairLane mk word 0)[c]! + rho.2.smul (pairLane mk word 1)[c]!

/-- The padding's combination at the lanes' coins and the pair's. -/
def padding (lanes : Nat) (coins : Array F256) (rho : F256 × F256) : Array F256 :=
  let ef := eqTableK coins
  (Array.range mk.tPad).map fun i => (List.range lanes).foldl (fun acc l => acc + (ef[l]!).smul (mk.lanePad l i))
    (rho.1.smul (mk.lanePad (lanes + 2 * mk.rep) i) + rho.2.smul (mk.lanePad (lanes + 2 * mk.rep + 1) i))

/-- Level 0's hiding messages: the pair's sums, the blinded claim and the padding's combination. -/
def hidingMsgs (lanes : Nat) (coins : Array F256) (sums rho : F256 × F256) (word weight : Array F256) : Level0Msgs :=
  ⟨sums.1,sums.2,dotK weight (blinded mk rho word),padding mk lanes coins rho⟩
end Tables

section Steps
variable {C : Type} (ch : Channel C)

def sendSums (e : F256 × F256) : OM C Unit := do
  put (absorbK e.1)
  put (absorbK e.2)

def sendHiding (m : Level0Msgs) : OM C Unit := do
  put (label LABEL_CLOSE)
  put (absorbK m.tPrime)
  put (absorbSlice (halves m.ybar))

/-- What masked level 0's lane rounds pass on: the front, the coins so far,
    and what the last round leaves of the pair. -/
structure Started where
  front : Front
  coins : Array F256 := #[]
  rho : F256 × F256 := (0,0)
  msgs : Level0Msgs := default

/-- **The end of level 0's last lane round**, after its coin and fold: the
    pair's sums and coins, the blinded claim and the padding's combination, then the split blinded
    word's message, in the clear. -/
def blind (lanes : Nat) (coins : Array F256) (word weight : Array F256) : OM C Started := do
  let e := pairSums mk word weight
  sendSums e
  let a ← draw ch 2 2
  let b ← draw ch 2 2
  let rho ← liftM (pairCoins a b)
  let m := hidingMsgs mk lanes coins e rho word weight
  sendHiding m
  let f : Front := ⟨embedded (halves (blinded mk rho word)),lifted weight⟩
  sendMessage (roundMessage f.word f.weight)
  return ⟨f,coins,rho,m⟩

/-- Lane round j of level 0. -/
def maskedLane (lanes : Nat) (last : Bool) (j : Nat) (s : Started) : OM C Started := do
  let c ← draw ch 2 2
  if last then blind mk ch lanes (s.coins.push (coinOf c)) (fold (coinOf c) s.front.word) (fold (coinOf c) s.front.weight)
  else do
    let f ← foldLane (maskMsg mk (j + 1)) false c s.front
    return { s with front := f, coins := s.coins.push (coinOf c) }

/-- The lane phase's record, the verifier's. -/
def recordOf (T b y : F128) (coins : Array F256) (rho : F256 × F256) : L0Rec := ⟨T,#[(b,y)],coins,rho⟩

variable (sch : _root_.Flock.Schedule)

/-- **Masked level 0's start**, its k0 lane rounds the last of which blinds. -/
def maskedStart (T : F128) (cap : Array ByteArray) (g basis : Array F128) : OM C (Started × L0Rec) := do
  let r ← begin_ ch sch mk.cover T cap g basis
  let s ← steps (fun j => maskedLane mk ch (2 ^ (lvl sch 0).lanes) (j + 1 == sch.k0) j) sch.k0 { front := r.1 }
  return (s,recordOf T r.2.1 r.2.2 s.coins s.rho)

/-- **Masked Flock's opening**: the shared opening from masked level 0's
    start, with the hiding messages and the record. -/
def maskedOpening (ms : MerkleScheme) (salts : Array (Array ByteArray)) (T : F128) (cm : Committed) (g basis : Array F128) :
    OM C (LigeritoProof × Level0Msgs × L0Rec) := do
  let s ← maskedStart mk ch sch T cm.cap g basis
  let p ← openFrom ch ms sch salts cm s.1.front
  return (p,s.1.msgs,s.2)
end Steps

end Verity.Flock.Argument.Prover
