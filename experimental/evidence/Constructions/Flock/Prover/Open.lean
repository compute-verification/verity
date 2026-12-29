import evidence.Constructions.Flock.Prover.OpenSteps
import evidence.Constructions.Flows.Frame
import evidence.Constructions.Flows.Talk

/-! The honest prover's Ligerito opening as Core dataflows, round for round
    against the verifier's: a level is its lane rounds, then the next
    level's commitment, its two out-of-domain samples, this level's queries
    and the batch of the sum they enforce. Level 0's start is a parameter:
    plain Flock's is here, masked Flock's in `OpenMaskedGraph`. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Prover
open _root_.Flock
open _root_.Flock.Transcript
open Verity.Local
open Verifier (lvl remaining)

inductive OpenWire where
  | live | word | weight | coin | table | basis | b | value | message
  | held | next | caps | proofs | salts | salt | codeRows | positions | alpha | opened | rowWeight | more
  | yr | final | proof | cap | statement | unit
  -- masked level 0's: its coins, the pair's, its hiding messages and its record
  | laneCoins | rho | hidden | laneRecord
  deriving DecidableEq

variable {C : Type} (ch : Channel C) (ms : MerkleScheme)

section Parts
@[reducible] def coinsDrawn : Drawn (Kind.type C) :=
  ⟨.drawnCoins,.elements,.live,fun r => r.1.1,after_,"after coins"⟩

/-- Send the framed bytes, and name the live round's n coins. -/
def drawFlow {O : Type} (name : String) (kind : UInt8) (n : Nat) (coins : OpenWire) (rest : Flow (Kind.type C) OpenWire O) :
    Flow (Kind.type C) OpenWire O :=
  Flow.bind2 coinsDrawn coins .live "coins" (.unary name .live .drawnCoins fun (s : Sent × C) => go (draw ch kind n) s)
    #v[.live] rest

/-- An action that reads no wire. -/
def tellFlow {O : Type} (name : String) (x : OM C Unit) (rest : Flow (Kind.type C) OpenWire O) : Flow (Kind.type C) OpenWire O :=
  Flow.bind .live (.unary name .live .live fun (s : Sent × C) => after_ <$> go x s) #v[.live] rest

/-- An action on the value of wire w. -/
def sendFlow {O : Type} (name : String) (k : Kind) (w : OpenWire) (x : k.type C → OM C Unit)
    (rest : Flow (Kind.type C) OpenWire O) : Flow (Kind.type C) OpenWire O :=
  Flow.bind .live (.binary name k .live .live fun a (s : Sent × C) => after_ <$> go (x a) s) #v[w,.live] rest

/-- What the lane rounds and the samples fold: the word, its weight, and what has been sent. -/
inductive FrontWire where
  | word | weight | live
  deriving DecidableEq

def fronted (r : (Front × Sent) × C) : FrontWire → Val (Kind.type C)
  | .word => ⟨.words,r.1.1.word⟩
  | .weight => ⟨.words,r.1.1.weight⟩
  | .live => ⟨.live,after_ r⟩

def frontCarry : FrontWire → OpenWire
  | .word => .word
  | .weight => .weight
  | .live => .live

def frontLeaves : OpenWire → Option FrontWire
  | .word => some .word
  | .weight => some .weight
  | .live => some .live
  | _ => none

/-- Fold at the round's coin, and send the next round polynomial, covered. -/
def foldLaneFlow {O : Type} (cover : F256 × F256 → F256 × F256) (last : Bool) (rest : Flow (Kind.type C) OpenWire O) :
    Flow (Kind.type C) OpenWire O :=
  Flow.bind .word (.binary "fold word" .elements .words .words fun c w => pure (foldWord last c w)) #v[.coin,.word] <|
  Flow.bind .weight (.binary "fold weight" .elements .words .words fun c w => pure (foldWeight last c w)) #v[.coin,.weight] <|
  Flow.bind .message (.binary "round message" .words .words .wordMessage fun w v => pure (cover (roundPoly w v)))
    #v[.word,.weight] <|
  sendFlow "send" .wordMessage .message sendMessage rest

/-- One lane round. -/
def laneFlow (last : Bool) : Flow (Kind.type C) OpenWire FrontWire :=
  drawFlow ch "lane coin" 2 2 .coin <|
  foldLaneFlow (fun m => m) last <|
  .ret frontCarry

def lanesFlow (n : Nat) (last : Nat → Bool) : Flow (Kind.type C) OpenWire OpenWire :=
  Flow.rounds (n := n) (fun j => laneFlow ch (last j.val)) (fed frontLeaves) frontCarry frontLeaves (.ret id)

/-- Batch the claim of weight `more` on the table into the one kept. -/
def joinFlow {O : Type} (rest : Flow (Kind.type C) OpenWire O) : Flow (Kind.type C) OpenWire O :=
  Flow.bind .message (.binary "join message" .elements .words .wordMessage fun g m => pure (roundPoly (embedF g) m))
    #v[.table,.more] <|
  sendFlow "send" .wordMessage .message sendMessage <|
  tellFlow "claim nonce" claimNonce <|
  drawFlow ch "claim coin" 1 1 .b <|
  Flow.bind .weight (.ternary "batch" .words .words .elements .words fun w e (b : Array F128) =>
    pure (addScaled w e (b.getD 0 0))) #v[.weight,.more,.b] rest

/-- One out-of-domain sample of the table, batched into the claim. -/
def sampleFlow (dim : Nat) : Flow (Kind.type C) OpenWire FrontWire :=
  drawFlow ch "point" 2 dim .coin <|
  Flow.bind .value (.binary "value" .elements .elements .element fun g z => pure (mleF g z)) #v[.table,.coin] <|
  sendFlow "send value" .element .value sendValue <|
  Flow.bind .more (.unary "point weight" .elements .words fun z => pure (embedF (eqTable z))) #v[.coin] <|
  joinFlow ch <|
  .ret frontCarry

def samplesFlow (n dim : Nat) : Flow (Kind.type C) OpenWire OpenWire :=
  Flow.rounds (n := n) (fun _ => sampleFlow ch dim) (fed frontLeaves) frontCarry frontLeaves (.ret id)

def openReads : PathWire → OpenWire
  | .committed => .held
  | .positions => .positions
  | _ => .unit

/-- A level's queries: their coins, the openings of the committed level, and
    the weight of the sum they enforce. -/
def askFlow (lv : Level) : Flow (Kind.type C) OpenWire OpenWire :=
  tellFlow "query nonce" queryNonce <|
  drawFlow ch "query coins" 2 lv.q .coin <|
  Flow.bind .positions (.unary "positions" .elements .indices fun c => pure (positions lv c)) #v[.coin] <|
  tellFlow "consistency nonce" consistencyNonce <|
  drawFlow ch "consistency coins" 2 (Nat.log2 (lv.q - 1) + 1) .alpha <|
  Flow.sub (openFlow ms (lv.d - lv.cap) (Verifier.queryCount lv)) openReads (onto .opened) <|
  Flow.bind .rowWeight (.binary "row weight" .indices .elements .elements fun ps a => pure (consW lv.cols ps a))
    #v[.positions,.alpha] <|
  .ret id

def codeWires : CodeWire → OpenWire
  | .table => .table
  | _ => .unit

def treeWires : TreeWire → OpenWire
  | .rows => .codeRows
  | .salts => .salt
  | _ => .unit

/-- Commit to level a's table, and send its cap. -/
def commitFlow (lv : Level) (a : Nat) : Flow (Kind.type C) OpenWire OpenWire :=
  Flow.bind .table (.unary "table" .words .elements fun w => pure (tableOf w)) #v[.word] <|
  Flow.sub (codeFlow lv (codeRow lv)) codeWires (onto .codeRows) <|
  Flow.bind .salt (.unary "level salts" .layers .files fun (ss : Array (Array ByteArray)) => pure ss[a]!) #v[.salts] <|
  Flow.sub (treeFlow ms lv.cap lv.d) treeWires (onto .next) <|
  sendFlow "send cap" .committed .next (fun cm => sendCap cm.cap) <|
  .ret id

/-- Batch the sum the queries enforce, on the next level's table, and keep the
    new level's commitment and the old level's openings. -/
def keepFlow : Flow (Kind.type C) OpenWire OpenWire :=
  Flow.bind .more (.unary "lifted weight" .elements .words fun v => pure (liftU (embedF v))) #v[.rowWeight] <|
  joinFlow ch <|
  Flow.bind .caps (.binary "add cap" .layers .committed .layers fun (cs : Array (Array ByteArray)) (cm : Commit) =>
    pure (cs.push cm.cap)) #v[.caps,.next] <|
  Flow.bind .proofs (.binary "add proof" .proofs .openings .proofs fun (ps : Array LevelProof) (o : LevelProof) =>
    pure (ps.push o)) #v[.proofs,.opened] <|
  Flow.bind .held (.unary "held" .committed .committed pure) #v[.next] <|
  .ret id

/-- After level a's lane rounds: commit to level a + 1, sample it twice, and
    answer level a's queries. -/
def riseFlow (sch : _root_.Flock.Schedule) (a : Nat) : Flow (Kind.type C) OpenWire OpenWire :=
  let answer := (keepFlow ch).comp (askFlow ch ms (lvl sch a))
  let sample := samplesFlow ch 2 (remaining sch a)
  (answer.comp sample).comp (commitFlow ms (lvl sch (a + 1)) (a + 1))
end Parts

section Level
/-- What a level passes up. -/
inductive LevelWire where
  | word | weight | live | held | caps | proofs
  deriving DecidableEq

def standing (r : (Standing × Sent) × C) : LevelWire → Val (Kind.type C)
  | .word => ⟨.words,r.1.1.front.word⟩
  | .weight => ⟨.words,r.1.1.front.weight⟩
  | .live => ⟨.live,after_ r⟩
  | .held => ⟨.committed,r.1.1.held⟩
  | .caps => ⟨.layers,r.1.1.caps⟩
  | .proofs => ⟨.proofs,r.1.1.proofs⟩

def levelCarry : LevelWire → OpenWire
  | .word => .word
  | .weight => .weight
  | .live => .live
  | .held => .held
  | .caps => .caps
  | .proofs => .proofs

def levelLeaves : OpenWire → Option LevelWire
  | .word => some .word
  | .weight => some .weight
  | .live => some .live
  | .held => some .held
  | .caps => some .caps
  | .proofs => some .proofs
  | _ => none

/-- **One level of the prover**, below the last: fold the word at the
    level's four coins, commit to what it leaves, and answer the queries.
    The verifier's `levelsFlow` is its counterpart. -/
def levelFlow (sch : _root_.Flock.Schedule) (i : Nat) : Flow (Kind.type C) OpenWire LevelWire :=
  ((Dataflow.ret levelCarry).comp (riseFlow ch ms sch (i + 1))).comp (lanesFlow ch 4 fun j => j + 1 == 4)

def levelsFlow (sch : _root_.Flock.Schedule) (n : Nat) : Flow (Kind.type C) OpenWire OpenWire :=
  Flow.rounds (n := n) (fun i => levelFlow ch ms sch i.val) (fed levelLeaves) levelCarry levelLeaves (.ret id)

/-- The last level sends the folded word. -/
def wordFlow : Flow (Kind.type C) OpenWire OpenWire :=
  Flow.bind .yr (.unary "split word" .words .elements fun w => pure (splitK w)) #v[.word] <|
  sendFlow "send word" .elements .yr (fun yr => put (yr.forM absorbF)) <|
  .ret id
end Level

section Whole
/-- The statement, level 0's sample and the first round polynomial. -/
def beginFlow (sch : _root_.Flock.Schedule) (cover : Cover) : Flow (Kind.type C) OpenWire OpenWire :=
  tellFlow "label" (put (label "flock-ligerito-basis-f256-split-v0")) <|
  sendFlow "statement" .element .statement (fun T => put (absorbF T)) <|
  sendFlow "send cap" .committed .held (fun cm => do sendCap cm.cap; put cover.opens) <|
  drawFlow ch "point" 2 sch.n .coin <|
  Flow.bind .value (.binary "value" .elements .elements .element fun g z => pure (cover.value (mleF g z))) #v[.table,.coin] <|
  sendFlow "send value" .element .value sendValue <|
  tellFlow "claim nonce" claimNonce <|
  drawFlow ch "claim coin" 1 1 .b <|
  Flow.bind .word (.unary "word" .elements .words fun g => pure (embedF g)) #v[.table] <|
  Flow.bind .weight (.ternary "weight" .elements .elements .elements .words fun basis z (b : Array F128) =>
    pure (addScaled (embedF basis) (embedF (eqTable z)) (b.getD 0 0))) #v[.basis,.coin,.b] <|
  Flow.bind .message (.binary "round message" .words .words .wordMessage fun w v => pure (cover.message 0 (roundPoly w v)))
    #v[.word,.weight] <|
  sendFlow "send" .wordMessage .message sendMessage <|
  .ret id

/-- Plain level 0's start: the sample and the lane rounds. -/
def plainStart (sch : _root_.Flock.Schedule) : Flow (Kind.type C) OpenWire OpenWire :=
  (lanesFlow ch sch.k0 fun j => j + 1 == sch.k0).comp (beginFlow ch sch {})

/-- What the levels pass up starts empty. -/
def holdFlow : Flow (Kind.type C) OpenWire OpenWire :=
  Flow.bind .caps (.const "no caps" .layers (pure #[])) #v[] <|
  Flow.bind .proofs (.const "no proofs" .proofs (pure #[])) #v[] <|
  Flow.bind .cap (.unary "level 0's cap" .committed .files fun (cm : Commit) => pure cm.cap) #v[.held] <|
  .ret id

/-- The proof, from what every phase left. -/
def proofFlow : Flow (Kind.type C) OpenWire OpenWire :=
  tellFlow "claim nonce" claimNonce <|
  drawFlow ch "claim coin" 1 1 .b <|
  Flow.bind .final (.binary "final proof" .elements .openings .final fun (yr : Array F128) (o : LevelProof) =>
    pure (⟨yr,o.rows,o.siblings,o.salts⟩ : FinalProof)) #v[.yr,.opened] <|
  Flow.bind .proof (.quinary "proof" .files .layers .proofs .final .live .opening
    fun cap caps ps fin (s : Sent × C) => pure (proofOf cap caps ps fin s.1)) #v[.cap,.caps,.proofs,.final,.live] <|
  .ret id

/-- **The opening from the front that level 0's start leaves**, for the
    commitment on `.held`: it leaves the proof on `.proof`. -/
def goOnFlow (sch : _root_.Flock.Schedule) : Flow (Kind.type C) OpenWire OpenWire :=
  let finish := (proofFlow ch).comp (askFlow ch ms (lvl sch (sch.levels.size - 1)))
  let last := (finish.comp wordFlow).comp (lanesFlow ch 4 fun _ => false)
  let levels := levelsFlow ch ms sch (sch.levels.size - 2)
  ((last.comp levels).comp (riseFlow ch ms sch 0)).comp holdFlow

/-- **The prover's opening** from a start of level 0. -/
def openingFlowFrom {O : Type} (sch : _root_.Flock.Schedule) (start : Flow (Kind.type C) OpenWire OpenWire) (out : O → OpenWire) :
    Flow (Kind.type C) OpenWire O :=
  ((Dataflow.ret out).comp (goOnFlow ch ms sch)).comp start

/-- What the opening leaves: the proof, and what was sent. -/
inductive Opened where
  | proof | live
  deriving DecidableEq

def openedWire : Opened → OpenWire
  | .proof => .proof
  | .live => .live

/-- **Plain Flock's opening** of the table on `.table`, committed as `.held`,
    from what it holds on `.live`. -/
def openingFlow (sch : _root_.Flock.Schedule) : Flow (Kind.type C) OpenWire Opened :=
  openingFlowFrom ch ms sch (plainStart ch sch) openedWire
end Whole

end Verity.Flock.Argument.Prover
