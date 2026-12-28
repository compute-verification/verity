import evidence.Constructions.Flock.Prover.OpenSteps

/-! The honest prover's Ligerito opening as Core dataflows, round for round
    against the verifier's: a level is its lane rounds, then the next
    level's commitment, its two out-of-domain samples, this level's queries
    and the batch of the sum they enforce. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Prover
open _root_.Flock
open _root_.Flock.Transcript
open Verity.Local
open Verifier (lvl remaining)

inductive OpenWire where
  | tape | word | weight | sent | drawn | coin | table | basis | b | value | message
  | held | next | caps | proofs | salts | salt | codeRows | positions | alpha | opened | rowWeight | more
  | yr | final | proof | cap | statement | unit
  deriving DecidableEq

variable (ms : MerkleScheme)

section Parts
/-- Send the framed bytes, and name the live round's n coins. -/
def drawFlow {O : Type} (name : String) (kind : UInt8) (n : Nat) (coins : OpenWire) (rest : Flow OpenKind.type OpenWire O) :
    Flow OpenKind.type OpenWire O :=
  Flow.bind .drawn (.binary name .tape .sent .drawn fun (tape : Tape) (s : Sent) => pure (s.draw tape kind n))
    #v[.tape,.sent] <|
  Flow.bind coins (.unary "coins" .drawn .elements fun (d : Array F128 × Sent) => pure d.1) #v[.drawn] <|
  Flow.bind .sent (.unary "after coins" .drawn .sent fun (d : Array F128 × Sent) => pure d.2) #v[.drawn] rest

def sendFlow {O : Type} (rest : Flow OpenKind.type OpenWire O) : Flow OpenKind.type OpenWire O :=
  Flow.bind .sent (.binary "send" .message .sent .sent fun (m : F256 × F256) (s : Sent) => pure (s.send m))
    #v[.message,.sent] rest

def nonceFlow {O : Type} (name : String) (f : Sent → Sent) (rest : Flow OpenKind.type OpenWire O) : Flow OpenKind.type OpenWire O :=
  Flow.bind .sent (.unary name .sent .sent fun (s : Sent) => pure (f s)) #v[.sent] rest

/-- What the lane rounds and the samples fold: the word, its weight, and what has been sent. -/
inductive FrontWire where
  | word | weight | sent
  deriving DecidableEq

def fronted (f : Front) : FrontWire → Val OpenKind.type
  | .word => ⟨.words,f.word⟩
  | .weight => ⟨.words,f.weight⟩
  | .sent => ⟨.sent,f.sent⟩

def frontReads : OpenWire → FrontWire ⊕ OpenWire
  | .word => .inl .word
  | .weight => .inl .weight
  | .sent => .inl .sent
  | w => .inr w

def frontCarry : FrontWire → OpenWire
  | .word => .word
  | .weight => .weight
  | .sent => .sent

def frontLeaves : OpenWire → Option FrontWire
  | .word => some .word
  | .weight => some .weight
  | .sent => some .sent
  | _ => none

def frontOut : OpenWire → Option FrontWire := frontLeaves

/-- The coin of a lane round. -/
def coinOf (c : Array F128) : F256 := ⟨c.getD 0 0,c.getD 1 0⟩

/-- One lane round. -/
def laneFlow (last : Bool) : Flow OpenKind.type OpenWire FrontWire :=
  drawFlow "lane coin" 2 2 .coin <|
  Flow.bind .word (.binary "fold word" .elements .words .words fun (c : Array F128) (w : Array F256) =>
    pure (if last then embedded (halves (fold (coinOf c) w)) else fold (coinOf c) w)) #v[.coin,.word] <|
  Flow.bind .weight (.binary "fold weight" .elements .words .words fun (c : Array F128) (w : Array F256) =>
    pure (if last then lifted (fold (coinOf c) w) else fold (coinOf c) w)) #v[.coin,.weight] <|
  Flow.bind .message (.binary "round message" .words .words .message fun (w v : Array F256) => pure (roundMessage w v))
    #v[.word,.weight] <|
  sendFlow <|
  .ret frontCarry

def lanesFlow {O : Type} (n : Nat) (last : Nat → Bool) (rest : Flow OpenKind.type OpenWire O) : Flow OpenKind.type OpenWire O :=
  Flow.rounds (n := n) (fun j => laneFlow (last j.val)) frontReads frontCarry frontLeaves rest

/-- One out-of-domain sample of the table, batched into the claim. -/
def sampleFlow (dim : Nat) : Flow OpenKind.type OpenWire FrontWire :=
  drawFlow "point" 2 dim .coin <|
  Flow.bind .value (.binary "value" .elements .elements .element fun (g z : Array F128) => pure (valueAt g z))
    #v[.table,.coin] <|
  Flow.bind .sent (.binary "send value" .element .sent .sent fun (y : F128) (s : Sent) => pure (s.value y)) #v[.value,.sent] <|
  Flow.bind .basis (.unary "point weight" .elements .words fun (z : Array F128) => pure (embedded (eqTable z))) #v[.coin] <|
  Flow.bind .message (.binary "intro message" .elements .words .message fun (g : Array F128) (e : Array F256) =>
    pure (roundMessage (embedded g) e)) #v[.table,.basis] <|
  sendFlow <|
  nonceFlow "claim nonce" Sent.claimNonce <|
  drawFlow "claim coin" 1 1 .b <|
  Flow.bind .weight (.ternary "batch" .words .words .elements .words fun (w e : Array F256) (b : Array F128) =>
    pure (batched w e (b.getD 0 0))) #v[.weight,.basis,.b] <|
  .ret frontCarry

def openReads : PathWire → OpenWire
  | .committed => .held
  | .positions => .positions
  | _ => .unit

def openOut : OpenWire → Option Unit
  | .opened => some ()
  | _ => none

/-- A level's queries: their coins, the openings of the committed level, and
    the weight of the sum they enforce. -/
def askFlow {O : Type} (lv : Level) (rest : Flow OpenKind.type OpenWire O) : Flow OpenKind.type OpenWire O :=
  nonceFlow "query nonce" Sent.queryNonce <|
  drawFlow "query coins" 2 lv.q .coin <|
  Flow.bind .positions (.unary "positions" .elements .indices fun (c : Array F128) => pure (positions lv c)) #v[.coin] <|
  nonceFlow "consistency nonce" Sent.consistencyNonce <|
  drawFlow "consistency coins" 2 (Nat.log2 (lv.q - 1) + 1) .alpha <|
  Flow.sub (openFlow ms (lv.d - lv.cap) (Verifier.queryCount lv)) openReads openOut <|
  Flow.bind .rowWeight (.binary "row weight" .indices .elements .elements fun (ps : Array Nat) (a : Array F128) =>
    pure (rowWeight lv.cols ps a)) #v[.positions,.alpha] rest

/-- Batch the enforced sum, on the next level's table. -/
def joinFlow {O : Type} (rest : Flow OpenKind.type OpenWire O) : Flow OpenKind.type OpenWire O :=
  Flow.bind .more (.unary "lifted weight" .elements .words fun (v : Array F128) => pure (lifted (embedded v))) #v[.rowWeight] <|
  Flow.bind .message (.binary "join message" .elements .words .message fun (g : Array F128) (m : Array F256) =>
    pure (roundMessage (embedded g) m)) #v[.table,.more] <|
  sendFlow <|
  nonceFlow "claim nonce" Sent.claimNonce <|
  drawFlow "claim coin" 1 1 .b <|
  Flow.bind .weight (.ternary "batch" .words .words .elements .words fun (w e : Array F256) (b : Array F128) =>
    pure (batched w e (b.getD 0 0))) #v[.weight,.more,.b] rest

def codeReadsO : CodeWire → OpenWire
  | .table => .table
  | _ => .unit

def codeOut : OpenWire → Option Unit
  | .codeRows => some ()
  | _ => none

def treeReadsO : TreeWire → OpenWire
  | .rows => .codeRows
  | .salts => .salt
  | _ => .unit

def treeOut : OpenWire → Option Unit
  | .next => some ()
  | _ => none

/-- Commit to level a + 1's table, and send its cap. -/
def commitFlow {O : Type} (sch : _root_.Flock.Schedule) (a : Nat) (rest : Flow OpenKind.type OpenWire O) :
    Flow OpenKind.type OpenWire O :=
  let lv := lvl sch (a + 1)
  Flow.bind .table (.unary "table" .words .elements fun (w : Array F256) => pure (tableOf w)) #v[.word] <|
  Flow.sub (codeFlow lv) codeReadsO codeOut <|
  Flow.bind .salt (.unary "level salts" .layers .files fun (ss : Array (Array ByteArray)) => pure ss[a + 1]!) #v[.salts] <|
  Flow.sub (treeFlow ms lv.cap lv.d) treeReadsO treeOut <|
  Flow.bind .sent (.binary "send cap" .committed .sent .sent fun (cm : Committed) (s : Sent) => pure (s.cap cm.cap))
    #v[.next,.sent] rest

/-- Keep the new level's commitment and the old level's openings. -/
def recordFlow {O : Type} (rest : Flow OpenKind.type OpenWire O) : Flow OpenKind.type OpenWire O :=
  Flow.bind .caps (.binary "add cap" .layers .committed .layers fun (cs : Array (Array ByteArray)) (cm : Committed) =>
    pure (cs.push cm.cap)) #v[.caps,.next] <|
  Flow.bind .proofs (.binary "add proof" .proofs .openings .proofs fun (ps : Array LevelProof) (o : LevelProof) =>
    pure (ps.push o)) #v[.proofs,.opened] <|
  Flow.bind .held (.unary "held" .committed .committed fun (cm : Committed) => pure cm) #v[.next] rest

/-- After level a's lane rounds: commit to level a + 1, sample it twice, and
    answer level a's queries. -/
def riseFlow {O : Type} (sch : _root_.Flock.Schedule) (a : Nat) (rest : Flow OpenKind.type OpenWire O) :
    Flow OpenKind.type OpenWire O :=
  commitFlow ms sch a <|
  Flow.rounds (n := 2) (fun _ => sampleFlow (remaining sch a)) frontReads frontCarry frontLeaves <|
  askFlow ms (lvl sch a) <|
  joinFlow <|
  recordFlow rest
end Parts

section Level
/-- What a level passes up. -/
inductive LevelWire where
  | word | weight | sent | held | caps | proofs
  deriving DecidableEq

def standing (s : Standing) : LevelWire → Val OpenKind.type
  | .word => ⟨.words,s.front.word⟩
  | .weight => ⟨.words,s.front.weight⟩
  | .sent => ⟨.sent,s.front.sent⟩
  | .held => ⟨.committed,s.held⟩
  | .caps => ⟨.layers,s.caps⟩
  | .proofs => ⟨.proofs,s.proofs⟩

def levelReads : OpenWire → LevelWire ⊕ OpenWire
  | .word => .inl .word
  | .weight => .inl .weight
  | .sent => .inl .sent
  | .held => .inl .held
  | .caps => .inl .caps
  | .proofs => .inl .proofs
  | w => .inr w

def levelCarry : LevelWire → OpenWire
  | .word => .word
  | .weight => .weight
  | .sent => .sent
  | .held => .held
  | .caps => .caps
  | .proofs => .proofs

def levelLeaves : OpenWire → Option LevelWire
  | .word => some .word
  | .weight => some .weight
  | .sent => some .sent
  | .held => some .held
  | .caps => some .caps
  | .proofs => some .proofs
  | _ => none

/-- **One level of the prover**, below the last: fold the word at the
    level's four coins, commit to what it leaves, and answer the queries.
    The verifier's `levelsFlow` is its counterpart. -/
def levelFlow (sch : _root_.Flock.Schedule) (i : Nat) : Flow OpenKind.type OpenWire LevelWire :=
  lanesFlow 4 (fun j => j + 1 == 4) <|
  riseFlow ms sch (i + 1) <|
  .ret levelCarry

/-- The last level: four lane rounds, the folded word, and its queries. -/
def lastFlow {O : Type} (lv : Level) (rest : Flow OpenKind.type OpenWire O) : Flow OpenKind.type OpenWire O :=
  lanesFlow 4 (fun _ => false) <|
  Flow.bind .yr (.unary "split word" .words .elements fun (w : Array F256) => pure (halves w)) #v[.word] <|
  Flow.bind .sent (.binary "send word" .elements .sent .sent fun (yr : Array F128) (s : Sent) =>
    pure (yr.foldl (fun s x => s.put (absorbF x)) s)) #v[.yr,.sent] <|
  askFlow ms lv <|
  nonceFlow "claim nonce" Sent.claimNonce <|
  drawFlow "claim coin" 1 1 .b <|
  Flow.bind .final (.binary "final proof" .elements .openings .final fun (yr : Array F128) (o : LevelProof) =>
    pure (⟨yr,o.rows,o.siblings,o.salts⟩ : FinalProof)) #v[.yr,.opened] rest
end Level

section Whole
/-- What the opening leaves: the proof, and what was sent. -/
inductive Opened where
  | proof | sent
  deriving DecidableEq

/-- **The prover's opening** of the table on `.table`, committed as `.held`,
    from the transcript on `.sent`. -/
def openingFlow (sch : _root_.Flock.Schedule) : Flow OpenKind.type OpenWire Opened :=
  Flow.bind .sent (.ternary "statement" .sent .element .committed .sent fun (s : Sent) (T : F128) (cm : Committed) =>
    pure ((((s.put (label "flock-ligerito-basis-f256-split-v0")).put (absorbF T)).cap cm.cap))) #v[.sent,.statement,.held] <|
  drawFlow "point" 2 sch.n .coin <|
  Flow.bind .value (.binary "value" .elements .elements .element fun (g z : Array F128) => pure (valueAt g z))
    #v[.table,.coin] <|
  Flow.bind .sent (.binary "send value" .element .sent .sent fun (y : F128) (s : Sent) => pure (s.value y)) #v[.value,.sent] <|
  nonceFlow "claim nonce" Sent.claimNonce <|
  drawFlow "claim coin" 1 1 .b <|
  Flow.bind .word (.unary "word" .elements .words fun (g : Array F128) => pure (embedded g)) #v[.table] <|
  Flow.bind .weight (.ternary "weight" .elements .elements .elements .words fun (basis z b : Array F128) =>
    pure (batched (embedded basis) (embedded (eqTable z)) (b.getD 0 0))) #v[.basis,.coin,.b] <|
  Flow.bind .message (.binary "round message" .words .words .message fun (w v : Array F256) => pure (roundMessage w v))
    #v[.word,.weight] <|
  sendFlow <|
  lanesFlow sch.k0 (fun j => j + 1 == sch.k0) <|
  Flow.bind .caps (.const "no caps" .layers (pure #[])) #v[] <|
  Flow.bind .proofs (.const "no proofs" .proofs (pure #[])) #v[] <|
  Flow.bind .cap (.unary "level 0's cap" .committed .files fun (cm : Committed) => pure cm.cap) #v[.held] <|
  riseFlow ms sch 0 <|
  Flow.rounds (n := sch.levels.size - 2) (fun i => levelFlow ms sch i.val) levelReads levelCarry levelLeaves <|
  lastFlow ms (lvl sch (sch.levels.size - 1)) <|
  Flow.bind .proof (.quaternary "proof" .files .layers .proofs .final .opening
    fun (cap : Array ByteArray) (caps : Array (Array ByteArray)) (ps : Array LevelProof) (fin : FinalProof) =>
      pure (⟨cap,ps[0]!,caps,ps.extract 1 ps.size,fin,#[],#[],#[],#[],#[]⟩ : LigeritoProof)) #v[.cap,.caps,.proofs,.final] <|
  Flow.bind .proof (.binary "lists" .opening .sent .opening fun (p : LigeritoProof) (s : Sent) =>
    pure { p with messages := s.messages, queryNonces := s.queryNonces, oodValues := s.oods, claimNonces := s.claimNonces,
                  consistencyNonces := s.consistencyNonces }) #v[.proof,.sent] <|
  .ret fun | .proof => .proof | .sent => .sent
end Whole

end Verity.Flock.Argument.Prover
