import evidence.Constructions.Flock.Prover.Kinds

/-! The reduce phase as a Core dataflow, one graph for plain and masked
    Flock. The zerocheck and the lincheck are one round body at two
    arguments, run as loops whose carry is the tables, the coins, the
    messages sent and what the prover holds; a round sits against the
    verifier's round of `sumcheckFlow`. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Prover
open _root_.Flock
open _root_.Flock.Transcript
open Verity.Local
open Verity.Flock.Argument.Verifier (Slot Reducing)

variable {C : Type} (ch : Channel C) (send : Sends)

/-- Take a drawn result apart: its value on w, what the prover holds after it on t. -/
def split {I O : Type} [DecidableEq I] (name : String) (d k : Kind) (value : d.type C → k.type C)
    (after : d.type C → Talk C) (drawn w t : I) (rest : Flow (Kind.type C) I O) : Flow (Kind.type C) I O :=
  Flow.bind w (.unary name d k fun x => pure (value x)) #v[drawn] <|
  Flow.bind t (.unary "talk" d .talk fun x => pure (after x)) #v[drawn] rest

/-- What a draw leaves: its value, and what the prover holds after it. -/
@[reducible] def oneDrawn : Drawn (Kind.type C) := ⟨.drawnElement,.element,.talk,fun r => r.1.1,after_,"talk"⟩
@[reducible] def manyDrawn : Drawn (Kind.type C) := ⟨.drawnElements,.elements,.talk,fun r => r.1.1,after_,"talk"⟩
@[reducible] def pairDrawn : Drawn (Kind.type C) := ⟨.drawnMessage,.message,.talk,fun r => r.1.1,after_,"talk"⟩

/-- A sumcheck's carry. -/
inductive Running where
  | tables | coins | messages | talk
  deriving DecidableEq

inductive RoundWire where
  | tables | coins | messages | talk | coordinates | message | sent | coin
  deriving DecidableEq

/-- Round i: compute its message, send it, draw the coin, fold. -/
def roundFlow (s : Sumcheck (Array F128 × Array F128)) (i : Nat) : Flow (Kind.type C) RoundWire Running :=
  Flow.bind .message (.binary "round message" .pair .elements .message fun (t : Array F128 × Array F128)
    (r : Array F128) => pure (s.message i r t)) #v[.tables,.coordinates] <|
  Flow.bind .sent (.unary "send" .message .message fun (g : F128 × F128) =>
    pure (send.one (s.slot i 0) g.1,send.one (s.slot i 1) g.2)) #v[.message] <|
  Flow.bind2 oneDrawn .coin .talk "coin"
    (.binary "round coin" .message .talk .drawnElement fun (g : F128 × F128) (a : Talk C) =>
    go (challenge ch g) a) #v[.sent,.talk] <|
  Flow.bind .tables (.binary "fold" .pair .element .pair fun (t : Array F128 × Array F128) (r : F128) =>
    pure (s.fold r t)) #v[.tables,.coin] <|
  Flow.bind .coins (.binary "extend point" .elements .element .elements fun (rs : Array F128) (r : F128) =>
    pure (rs.push r)) #v[.coins,.coin] <|
  Flow.bind .messages (.binary "record message" .messages .message .messages fun (gs : Array (F128 × F128))
    (g : F128 × F128) => pure (gs.push g)) #v[.messages,.sent] <|
  .ret fun | .tables => .tables | .coins => .coins | .messages => .messages | .talk => .talk

def running (r : (Rounds (Array F128 × Array F128) × Transcript) × C) : Running → Val (Kind.type C)
  | .tables => ⟨.pair,r.1.1.1⟩
  | .coins => ⟨.elements,r.1.1.2.1⟩
  | .messages => ⟨.messages,r.1.1.2.2⟩
  | .talk => ⟨.talk,after_ r⟩

inductive ReduceWire where
  | talk | table | cap | root | coordinates | rows | sent | z | pc | tables | coins | messages | finals | sentFinals
  | zerocheck | zerocheckOut | alphaBeta | partials | rPrime | lincheck | lincheckOut | reduced
  deriving DecidableEq

/-- The wires a round reads: its carry, and the outer graph's coordinates. -/
def roundReads : RoundWire → Running ⊕ ReduceWire
  | .tables => .inl .tables
  | .coins => .inl .coins
  | .messages => .inl .messages
  | .talk => .inl .talk
  | _ => .inr .coordinates

theorem round_eval (truth : Val (Kind.type C) → Option Bool) (s : Sumcheck (Array F128 × Array F128)) (i : Nat)
    (coordinates : Array F128) (now : (Rounds (Array F128 × Array F128) × Transcript) × C)
    (x : ReduceWire → Val (Kind.type C)) (hc : x .coordinates = ⟨.elements,coordinates⟩) :
    Flow.eval truth (roundFlow ch send s i) (Sum.elim (running now) x ∘ roundReads) =
      running <$> go (s.round ch send coordinates i now.1.1) (after_ now) := by
  evaluate [roundFlow,Flow.eval_bind2,roundReads,running,Sum.elim_inl,Sum.elim_inr,hc,Sumcheck.round,go_bind,go_pure]
  refine bind_congr fun d => congrArg Except.ok ?_
  funext w
  cases w <;> rfl

/-- Where a sumcheck's carry is read and left in the outer graph. -/
def carry : Running → ReduceWire
  | .tables => .tables | .coins => .coins | .messages => .messages | .talk => .talk

def leaves : ReduceWire → Option Running
  | .tables => some .tables | .coins => some .coins | .messages => some .messages | .talk => some .talk | _ => none

inductive Settled where
  | reduced | talk
  deriving DecidableEq

def settled (r : (Reduced × Transcript) × C) : Settled → Val (Kind.type C)
  | .reduced => ⟨.reduced,r.1.1⟩
  | .talk => ⟨.talk,after_ r⟩

/-- Bind the statement: the table's cap and, when masked, the pads' root. -/
def bindFlow {O : Type} (st : Reducing) (masked : Bool) (rest : Flow (Kind.type C) ReduceWire O) :
    Flow (Kind.type C) ReduceWire O :=
  if masked then
    Flow.bind .talk (.ternary "bind statement" .talk .bytes .bytes .talk fun (a : Talk C) (cap root : ByteArray) =>
      after_ <$> go (bindStatement st (some root) cap) a) #v[.talk,.cap,.root] rest
  else
    Flow.bind .talk (.binary "bind statement" .talk .bytes .talk fun (a : Talk C) (cap : ByteArray) =>
      after_ <$> go (bindStatement st none cap) a) #v[.talk,.cap] rest

/-- **The reduce phase**, from what the prover holds, the trace, its cap and,
    when masked, the pads' root. -/
def reduceFlow (st : Reducing) (masked : Bool) : Flow (Kind.type C) ReduceWire Settled :=
  bindFlow st masked <|
  Flow.bind2 manyDrawn .coordinates .talk "coordinates"
    (.unary "outer point" .talk .drawnElements fun (a : Talk C) => go (outerPoint ch st) a) #v[.talk] <|
  Flow.bind .rows (.binary "first rows" .table .elements .pair fun (tr : Trace) (r : Array F128) =>
    pure (firstRows st tr r)) #v[.table,.coordinates] <|
  Flow.bind .sent (.unary "send rows" .pair .pair fun (rows : Array F128 × Array F128) =>
    pure (send.row .ab rows.1,send.row .c rows.2)) #v[.rows] <|
  Flow.bind2 oneDrawn .z .talk "z"
    (.binary "first coin" .pair .talk .drawnElement fun (rows : Array F128 × Array F128) (a : Talk C) =>
    go (firstCoin ch rows) a) #v[.sent,.talk] <|
  Flow.bind .pc (.binary "c at z" .pair .element .element fun (rows : Array F128 × Array F128) (z : F128) =>
    pure (dot (lagrange nodesL den6Inv z) rows.2)) #v[.rows,.z] <|
  Flow.bind .tables (.binary "tables at z" .table .element .pair fun (tr : Trace) (z : F128) =>
    pure (zerocheckTables st tr z)) #v[.table,.z] <|
  Flow.bind .coins (.const "no coins" .elements (pure #[])) #v[] <|
  Flow.bind .messages (.const "no messages" .messages (pure #[])) #v[] <|
  Flow.rounds (n := st.m - 6) (fun i => roundFlow ch send (zerocheckRounds st.m) i.val) roundReads carry leaves <|
  Flow.bind .finals (.unary "finals" .pair .message fun (t : Array F128 × Array F128) =>
    pure (t.1[0]!,t.2[0]!)) #v[.tables] <|
  Flow.bind .sentFinals (.unary "send finals" .message .message fun (fs : F128 × F128) =>
    pure (send.one .finalA fs.1,send.one .finalB fs.2)) #v[.finals] <|
  Flow.bind .talk (.binary "absorb finals" .message .talk .talk fun (fs : F128 × F128) (a : Talk C) =>
    after_ <$> go (finals fs) a) #v[.sentFinals,.talk] <|
  Flow.bind .zerocheck (.quaternary "zerocheck proof" .pair .messages .message .element .zerocheck
    fun (rows : Array F128 × Array F128) (gs : Array (F128 × F128)) (fs : F128 × F128) (pc : F128) =>
      pure ⟨rows.1,rows.2,gs,fs.1,fs.2,send.one .finalC pc⟩) #v[.sent,.messages,.sentFinals,.pc] <|
  Flow.bind .zerocheckOut (.quinary "zerocheck point" .element .elements .elements .message .element .zerocheckOut
    fun (z : F128) (rho r : Array F128) (fs : F128 × F128) (pc : F128) =>
      pure { z, rho, rRest := r, vA := fs.1, vB := fs.2, vC := pc }) #v[.z,.coins,.coordinates,.finals,.pc] <|
  Flow.bind2 pairDrawn .alphaBeta .talk "alpha, beta"
    (.unary "lincheck coins" .talk .drawnMessage fun (a : Talk C) => go (lincheckCoins ch) a) #v[.talk] <|
  Flow.bind .tables (.ternary "circuit fold" .table .zerocheckOut .message .pair
    fun (tr : Trace) (zc : ZcOut) (coins : F128 × F128) => lincheckTables st tr zc coins)
    #v[.table,.zerocheckOut,.alphaBeta] <|
  Flow.bind .coins (.const "no coins" .elements (pure #[])) #v[] <|
  Flow.bind .messages (.const "no messages" .messages (pure #[])) #v[] <|
  Flow.rounds (n := st.fold.kLog - 6) (fun i => roundFlow ch send lincheckRounds i.val) roundReads carry leaves <|
  Flow.bind .partials (.unary "send partials" .pair .elements fun (t : Array F128 × Array F128) =>
    pure (send.row .zPartial t.2)) #v[.tables] <|
  Flow.bind2 oneDrawn .rPrime .talk "r'"
    (.binary "last coin" .elements .talk .drawnElement fun (zp : Array F128) (a : Talk C) =>
    go (lastCoin ch zp) a) #v[.partials,.talk] <|
  Flow.bind .lincheck (.binary "lincheck proof" .messages .elements .lincheck
    fun (gs : Array (F128 × F128)) (zp : Array F128) => pure ⟨gs,zp⟩) #v[.messages,.partials] <|
  Flow.bind .lincheckOut (.ternary "lincheck point" .element .pair .elements .lincheckOut
    fun (r : F128) (t : Array F128 × Array F128) (ts : Array F128) =>
      pure { w := dot (skipWeights r) t.2, rPrime := r, rIn := ts.reverse }) #v[.rPrime,.tables,.coins] <|
  Flow.bind .reduced (.quaternary "reduced" .zerocheck .lincheck .zerocheckOut .lincheckOut .reduced
    fun (zp : ZerocheckProof) (lp : LincheckProof) (zc : ZcOut) (lc : LcOut) => pure ⟨zp,lp,zc,lc⟩)
    #v[.zerocheck,.lincheck,.zerocheckOut,.lincheckOut] <|
  .ret fun | .reduced => .reduced | .talk => .talk

/-- Where the pads' root is, when there is one. -/
def Rooted {I : Type} (x : I → Val (Kind.type C)) (w : I) (pads : Option ByteArray) : Prop :=
  ∀ root, pads = some root → x w = ⟨.bytes,root⟩

theorem bindFlow_eval {O : Type} (truth : Val (Kind.type C) → Option Bool) (st : Reducing) (pads : Option ByteArray)
    (cap : ByteArray) (s : Talk C) (rest : Flow (Kind.type C) ReduceWire O) (x : ReduceWire → Val (Kind.type C))
    (hc : x .cap = ⟨.bytes,cap⟩) (hp : Rooted x .root pads) (hs : x .talk = ⟨.talk,s⟩) :
    Flow.eval truth (bindFlow st pads.isSome rest) x = go (bindStatement st pads cap) s >>= fun r =>
      Flow.eval truth rest (bound x .talk ⟨.talk,after_ r⟩) := by
  cases pads with
  | none => evaluate [bindFlow,Option.isSome,Bool.false_eq_true,hc,hs]
  | some root => evaluate [bindFlow,Option.isSome,hc,hs,hp root rfl]

theorem reduceFlow_eval (truth : Val (Kind.type C) → Option Bool) (st : Reducing) (pads : Option ByteArray)
    (cap : ByteArray) (tr : Trace) (s : Talk C) (x : ReduceWire → Val (Kind.type C)) (hr : x .table = ⟨.table,tr⟩)
    (hc : x .cap = ⟨.bytes,cap⟩) (hp : Rooted x .root pads) (hs : x .talk = ⟨.talk,s⟩) :
    Flow.eval truth (reduceFlow ch send st pads.isSome) x = settled <$> go (reduce ch send st pads cap tr) s := by
  unfold reduceFlow reduce zerocheck lincheck
  rw [bindFlow_eval truth st pads cap s _ x hc hp hs]
  evaluate [Flow.eval_bind2,hr,hs,go_bind,go_pure,go_steps,go_lift]
  refine bind_congr fun t1 => bind_congr fun outer => bind_congr fun z => ?_
  rw [Flow.eval_rounds truth running (fun i r => go ((zerocheckRounds st.m).round ch send outer.1.1 i r.1.1) (after_ r))
    _ _ _ _ _ _ (((zerocheckTables st tr z.1.1,#[],#[]),z.1.2),z.2) (by funext w; cases w <;> rfl)
    (fun i r => round_eval ch send truth _ _ outer.1.1 r _ rfl)]
  refine bind_congr fun zc => ?_
  evaluate [Flow.eval_bind2,hr,leaves,running,go_bind,go_pure,go_steps,go_lift]
  refine bind_congr fun fin => bind_congr fun coins => bind_congr fun tabs => ?_
  rw [Flow.eval_rounds truth running (fun i r => go (lincheckRounds.round ch send outer.1.1 i r.1.1) (after_ r))
    _ _ _ _ _ _ (((tabs,#[],#[]),coins.1.2),coins.2) (by funext w; cases w <;> rfl)
    (fun i r => round_eval ch send truth _ _ outer.1.1 r _ rfl)]
  refine bind_congr fun lc => ?_
  evaluate [Flow.eval_bind2,leaves,running,go_bind,go_pure]
  refine bind_congr fun last => congrArg Except.ok ?_
  funext w
  cases w <;> rfl

/-- One round's steps, whichever sumcheck it is of. -/
def roundNames : List String :=
  ["round message","send","round coin","coin","talk","fold","extend point","record message"]

theorem round_names (s : Sumcheck (Array F128 × Array F128)) (i : Nat) :
    Flow.names (roundFlow ch send s i) = roundNames := by
  simp only [roundFlow,Flow.bind2,names_bind,names_ret,roundNames,Step.unary,Step.binary]

/-- The reduce phase's work: 33 steps, and 8 a round. -/
theorem reduce_names (st : Reducing) (masked : Bool) :
    Flow.names (reduceFlow ch send st masked) =
    ["bind statement","outer point","coordinates","talk","first rows","send rows","first coin","z","talk","c at z",
      "tables at z","no coins","no messages"] ++ (List.replicate (st.m - 6) roundNames).flatten ++
    ["finals","send finals","absorb finals","zerocheck proof","zerocheck point","lincheck coins","alpha, beta","talk",
      "circuit fold","no coins","no messages"] ++ (List.replicate (st.fold.kLog - 6) roundNames).flatten ++
    ["send partials","last coin","r'","talk","lincheck proof","lincheck point","reduced"] := by
  cases masked <;> simp only [reduceFlow,bindFlow,Bool.false_eq_true,↓reduceIte,Flow.bind2,names_bind,names_ret,names_rounds _ _ _ _ _ _ fun _ => round_names ch send _ _,
    Step.unary,Step.binary,Step.ternary,Step.quaternary,Step.quinary,Step.const,List.append_assoc,List.cons_append,List.nil_append]

end Verity.Flock.Argument.Prover
