import evidence.Constructions.Flock.Prover.RepetitionGraph
import evidence.Constructions.Flock.Prover.Session
import evidence.Constructions.Flock.Verifier.LinkClaims

/-! A session of the prover as one Core dataflow, one graph for plain and
    masked Flock: a loop over the tables commits to them, the link draws the
    points, and a loop over the streams runs a repetition each. The
    schedules, which fix the loops' lengths, and the tape are the graph's
    parameters; the traces and the channel's state are its inputs. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Prover
open _root_.Flock
open _root_.Flock.Transcript
open Verity.Local
open Verifier (lvl)

variable {C E : Type}

/-- The kind of a repetition's proof, and of the list a session keeps of them. -/
structure Gathered (C : Type) where
  one : Kind
  many : Kind
  pack : Array (Shown (one.type C)) → many.type C
  list : many.type C → Array (Shown (one.type C))
  same : ∀ a, list (pack a) = a

@[reducible] def plainProofs : Gathered C := ⟨.proof,.proofsSent,id,id,fun _ => rfl⟩
@[reducible] def maskedProofs : Gathered C := ⟨.maskedProof,.maskedProofsSent,id,id,fun _ => rfl⟩

inductive SessionWire where
  | channel | traces | tables | commits | roots | points | streams | proofs
  -- a table's
  | table | codeRows | leafSalts | next
  -- a repetition's
  | trace | packed | held | extras | prior | salts | talk | proof | unit
  deriving DecidableEq

section Tables
variable (tabs : Array Setup) (sch : Nat → _root_.Flock.Schedule) (row : Nat → Array F128 → Array F128 → Nat → Array F128)
  (salt : Nat → Nat → Nat → Nat → ByteArray)

def tableReads : CodeWire → SessionWire
  | .table => .table
  | _ => .unit

def tableTree : TreeWire → SessionWire
  | .rows => .codeRows
  | .salts => .leafSalts
  | _ => .unit

/-- Commit to table i. -/
def tableFlow (i : Nat) : Flow (Kind.type C) SessionWire Unit :=
  Flow.bind .table (.unary "table" .rows .elements fun (gs : Array (Array F128)) => pure gs[i]!) #v[.tables] <|
  Flow.sub (codeFlow (lvl (sch i) 0) (row i)) tableReads (onto .codeRows) <|
  Flow.bind .leafSalts (.const "leaf salts" .files
    (pure ((Array.range (2 ^ (lvl (sch i) 0).d)).map fun q => fitBytes tabs[i]!.merkle.saltBytes (salt i 0 0 q)))) #v[] <|
  Flow.sub (treeFlow tabs[i]!.merkle (lvl (sch i) 0).cap (lvl (sch i) 0).d) tableTree (onto .next) <|
  Flow.bind .commits (.binary "add commitment" .commits .committed .commits fun (cms : Array Commit) (cm : Commit) =>
    pure (cms.push cm)) #v[.commits,.next] <|
  .ret fun _ => .commits
end Tables

section Streams
variable (spec : SessionSpec) (tabs : Array Setup) (kind : Gathered C) (rep : Nat → Nat → Flow (Kind.type C) RepWire RepOut)
  (salts : Nat → Nat → Array (Array ByteArray))

def repReads : RepWire → SessionWire
  | .talk => .talk
  | .table => .trace
  | .packed => .packed
  | .held => .held
  | .prior => .prior
  | .extras => .extras
  | .salts => .salts
  | _ => .unit

def repHome : SessionWire → Option RepOut
  | .proof => some .proof
  | .talk => some .talk
  | _ => none

/-- What a stream passes on. -/
inductive TurnWire where
  | streams | proofs | channel
  deriving DecidableEq

def turnCarry : TurnWire → SessionWire
  | .streams => .streams | .proofs => .proofs | .channel => .channel

def turnLeaves : SessionWire → Option TurnWire
  | .streams => some .streams | .proofs => some .proofs | .channel => some .channel | _ => none

def kept (s : Kept (kind.one.type C) × C) : TurnWire → Val (Kind.type C)
  | .streams => ⟨.streams,s.1.1⟩
  | .proofs => ⟨kind.many,kind.pack s.1.2⟩
  | .channel => ⟨.channel,s.2⟩

/-- The k-th stream: what repetition r of table i starts from, the
    repetition, and what is kept of it. -/
def turnFlow (k : Nat) : Flow (Kind.type C) SessionWire TurnWire :=
  let i := spec.repStreams[k]!.1
  let r := spec.repStreams[k]!.2.1
  Flow.bind .extras (.unary "statement's claims" .rows .claims fun (points : Array (Array F128)) => tabs[i]!.extra points)
    #v[.points] <|
  Flow.bind .prior (.unary "earlier points" .streams .points fun (ss : Array (Array Round)) =>
    pure (priorPoints tabs[i]! ss r)) #v[.streams] <|
  Flow.bind .trace (.unary "trace" .traces .table fun (trs : Array Trace) => pure trs[i]!) #v[.traces] <|
  Flow.bind .packed (.unary "table" .rows .elements fun (gs : Array (Array F128)) => pure gs[i]!) #v[.tables] <|
  Flow.bind .held (.unary "commitment" .commits .committed fun (cms : Array Commit) => pure cms[i]!) #v[.commits] <|
  Flow.bind .salts (.const "level salts" .layers (pure (salts i r))) #v[] <|
  Flow.bind .talk (.unary "start transcript" .channel .talk fun (c : C) =>
    pure (Transcript.init #[] (domainOf spec i r),c)) #v[.channel] <|
  Flow.sub (rep i r) repReads repHome <|
  Flow.bind .streams (.binary "add rounds" .streams .talk .streams fun (ss : Array (Array Round)) (a : Talk C) =>
    pure (ss.push a.1.rounds)) #v[.streams,.talk] <|
  Flow.bind .proofs (.ternary "add proof" kind.many .claims kind.one kind.many
    fun ps (extras : Array Claim) p => pure (kind.pack ((kind.list ps).push (i,extras.size,p)))) #v[.proofs,.extras,.proof] <|
  Flow.bind .channel (.unary "channel" .talk .channel fun (a : Talk C) => pure a.2) #v[.talk] <|
  .ret turnCarry
end Streams

section Whole
variable (ch : Channel C) (spec : SessionSpec) (tabs : Array Setup) (kind : Gathered C) (sch : Nat → _root_.Flock.Schedule)
  (row : Nat → Array F128 → Array F128 → Nat → Array F128) (salt : Nat → Nat → Nat → Nat → ByteArray)
  (rep : Nat → Nat → Flow (Kind.type C) RepWire RepOut)

@[reducible] def pointsDrawn : Drawn (Kind.type C) :=
  ⟨.drawnPoints,.rows,.channel,fun r => r.1,fun r => r.2,"channel"⟩

/-- What a session leaves. -/
inductive PlayedWire where
  | roots | points | streams | proofs | channel
  deriving DecidableEq

def playedHome : PlayedWire → SessionWire
  | .roots => .roots | .points => .points | .streams => .streams | .proofs => .proofs | .channel => .channel

def played (r : Played (kind.one.type C) × C) : PlayedWire → Val (Kind.type C)
  | .roots => ⟨.files,r.1.roots⟩
  | .points => ⟨.rows,r.1.points⟩
  | .streams => ⟨.streams,r.1.streams⟩
  | .proofs => ⟨kind.many,kind.pack r.1.proofs⟩
  | .channel => ⟨.channel,r.2⟩

/-- A table's levels' salts in repetition r. -/
def levelSalts (i r : Nat) : Array (Array ByteArray) := fitted tabs[i]!.merkle (sch i) (salt i r)

/-- **The session**, from the traces and the channel's state. -/
def sessionFlow : Flow (Kind.type C) SessionWire PlayedWire :=
  Flow.bind .tables (.unary "packed tables" .traces .rows fun (trs : Array Trace) => pure (packs tabs trs)) #v[.traces] <|
  Flow.bind .commits (.const "no commitments" .commits (pure #[])) #v[] <|
  Flow.fold (n := tabs.size) .commits (fun i => tableFlow tabs sch row salt i.val) <|
  Flow.bind .roots (.unary "roots" .commits .files fun (cms : Array Commit) => pure (cms.map fun cm => flat cm.cap))
    #v[.commits] <|
  Flow.bind2 pointsDrawn .points .channel "points" (.binary "link" .files .channel .drawnPoints
    fun (roots : Array ByteArray) (c : C) => (linked ch spec tabs roots).run c) #v[.roots,.channel] <|
  Flow.bind .streams (.const "no rounds" .streams (pure #[])) #v[] <|
  Flow.bind .proofs (.const "no proofs" kind.many (pure (kind.pack #[]))) #v[] <|
  Flow.rounds (n := spec.repStreams.size) (fun k => turnFlow spec tabs kind rep (levelSalts tabs sch salt) k.val)
    (fed turnLeaves) turnCarry turnLeaves <|
  .ret playedHome

theorem table_eval (i : Nat) (gs : Array (Array F128)) (cms : Array Commit) (x : SessionWire → Val (Kind.type C))
    (hg : x .tables = ⟨.rows,gs⟩) (hc : x .commits = ⟨.commits,cms⟩) (party : Party C E (kind.one.type C))
    (hs : party.sch = sch) (hr : party.row = row) :
    Flow.eval truth (tableFlow tabs sch row salt i) x =
      .ok fun _ => ⟨.commits,cms.push (tableCommit tabs party salt i gs[i]!)⟩ := by
  subst hs hr
  evaluate [tableFlow,hg]
  rw [Flow.eval_sub,code_eval _ _ gs[i]! _ (by rfl)]
  evaluate [ok_bind,onto]
  rw [Flow.eval_sub,tree_eval _ _ _ _ _ _ (by rfl) (by rfl)]
  evaluate [ok_bind,onto,hc]
  rfl

variable (party : Party C E (kind.one.type C)) (links : Nat → Nat)

/-- **A repetition's graph is its program**, where the statement adds as many claims as the graph is built for. -/
def Repeats : Prop :=
  ∀ (i r : Nat) (s : Talk C) (tr : Trace) (g : Array F128) (cm : Commit) (prior : Array (List F128)) (extras : Array Claim)
    (x : RepWire → Val (Kind.type C)), Given x s tr g cm prior extras (levelSalts tabs party.sch salt i r) →
      extras.size = links i → Flow.eval truth (rep i r) x =
        repeated kind.one <$> go (repetition ch tabs[i]! (party.sch i) (party.side i r) tr g cm prior extras) s

/-- How many claims each table's statement adds at the link's points. -/
def Counted : Prop :=
  ∀ (i : Nat) (points : Array (Array F128)) (extras : Array Claim), points.size = spec.points →
    tabs[i]!.extra points = .ok extras → extras.size = links i

/-- One claim for each region of table i's circuit and each point. -/
def linksOf (ts : Array Stmt) (i : Nat) : Nat := ts[i]?.elim 0 (·.regions.size) * spec.points

/-- **A circuit's statement adds one claim for each region and point.** -/
theorem counted_circuits (ts : Array Stmt) : Counted spec (ts.map Setup.ofCircuit) (linksOf spec ts) := by
  intro i points extras sized h
  rw [getElem!_def,Array.getElem?_map] at h
  cases e : ts[i]? with
  | none => rw [e] at h; cases h
  | some t => rw [e] at h; exact (Verifier.extraClaims_size h).trans (by simp [linksOf,sized,e])

theorem turn_eval (trs : Array Trace) (tables : Array (Array F128)) (cms : Array Commit) (points : Array (Array F128))
    (same : Repeats ch tabs kind salt rep party links) (counted : Counted spec tabs links) (sized : points.size = spec.points)
    (k : Nat) (s : Kept (kind.one.type C) × C) (x : SessionWire → Val (Kind.type C)) (ht : x .traces = ⟨.traces,trs⟩)
    (hg : x .tables = ⟨.rows,tables⟩) (hc : x .commits = ⟨.commits,cms⟩) (hp : x .points = ⟨.rows,points⟩) :
    Flow.eval truth (turnFlow spec tabs kind rep (levelSalts tabs party.sch salt) k) (Sum.elim (kept kind s) x ∘ fed turnLeaves) =
      kept kind <$> (turn ch spec tabs party trs tables cms points k s.1).run s.2 := by
  have lifted : ∀ {α β : Type} (y : V α) (f : α → StateT C V β) (c : C), (liftM y >>= f).run c = y >>= fun a => (f a).run c := by
    intro α β y f c
    cases y <;> rfl
  evaluate [turnFlow,fed,turnLeaves,kept,Sum.elim_inl,Sum.elim_inr,ht,hg,hc,hp,turn,lifted]
  refine bind_congr_ok fun extras he => ?_
  rw [Flow.eval_sub,same _ _ (Transcript.init #[] _,s.2) trs[_]! tables[_]! cms[_]! _ extras _
    ⟨rfl,rfl,rfl,rfl,rfl,rfl,rfl⟩ (counted _ _ _ sized he)]
  evaluate [repHome,repeated,kept,Sum.elim_inl,StateT.run_bind,StateT.run_pure,go]
  refine bind_congr fun d => congrArg Except.ok ?_
  funext w
  cases w <;> simp [turnCarry,kept,kind.same,after_]

/-- **A session's graph is its program**, for any party whose repetitions' graphs are theirs. -/
theorem sessionFlow_eval (trs : Array Trace) (c : C) (same : Repeats ch tabs kind salt rep party links)
    (counted : Counted spec tabs links) (x : SessionWire → Val (Kind.type C)) (ht : x .traces = ⟨.traces,trs⟩)
    (hc : x .channel = ⟨.channel,c⟩) :
    Flow.eval truth (sessionFlow ch spec tabs kind party.sch party.row salt rep) x =
      played kind <$> (session ch spec tabs party salt trs).run c := by
  evaluate [sessionFlow,ht]
  rw [Flow.eval_fold truth SessionWire.commits .commits
    (fun i cms => pure (cms.push (tableCommit tabs party salt i (packs tabs trs)[i]!))) _ _ _ #[] (by rfl)
    (fun i cms => by exact table_eval tabs kind party.sch party.row salt i _ cms _ (by rfl) (by rfl) party rfl rfl),
    steps_pure,pushes]
  evaluate [Flow.eval_bind2,hc,session,StateT.run_bind,StateT.run_pure,Array.empty_append]
  refine bind_congr_ok fun d hd => ?_
  have sized : d.1.size = spec.points := by
    rw [linked,StateT.run_bind] at hd
    cases coins : (ch.link _ (tabs.map fun _ => ByteArray.empty)).run c with
    | error => rw [coins] at hd; cases hd
    | ok coin => rw [coins] at hd; cases hd; simp [pointsOf]
  rw [Flow.eval_rounds truth (kept kind)
    (fun k s => (turn ch spec tabs party trs (packs tabs trs) (commits tabs party salt (packs tabs trs)) d.1 k s.1).run s.2)
    _ _ _ _ _ _ ((#[],#[]),d.2) (by funext w; cases w <;> rfl)
    (fun k s => by exact turn_eval ch spec tabs kind salt rep party links trs _ _ d.1 same counted sized k.val s _ ht rfl rfl rfl),
    ← steps_run]
  refine bind_congr fun s => congrArg Except.ok ?_
  funext w
  cases w <;> rfl
end Whole

section Composed
variable (kind : Gathered C) (tabs : Array Setup) {S : Type} (schedule : Setup → V S)

/-- The wires a session starts from. -/
def given (trs : Array Trace) (c : C) : SessionWire → Val (Kind.type C)
  | .traces => ⟨.traces,trs⟩
  | .channel => ⟨.channel,c⟩
  | _ => ⟨.unit,()⟩

/-- What a session left on its wires. -/
def collect (y : PlayedWire → Val (Kind.type C)) : V (Played (kind.one.type C) × C) := do
  let roots ← (y .roots).as Kind.files
  let points ← (y .points).as Kind.rows
  let streams ← (y .streams).as Kind.streams
  let proofs ← (y .proofs).as kind.many
  let c ← (y .channel).as Kind.channel
  return (⟨roots,points,streams,kind.list proofs⟩,c)

theorem collect_played (r : Played (kind.one.type C) × C) : collect kind (played kind r) = .ok r := by
  simp only [collect,played,Val.as_mk,pure_bind,kind.same]
  rfl

/-- **A session by its graph**: compute every table's schedule or refuse,
    build the graph they fix, and evaluate it. -/
def graphSession (graph : Array S → Flow (Kind.type C) SessionWire PlayedWire) (trs : Array Trace) :
    StateT C V (Array S × Played (kind.one.type C)) := fun c => do
  let schs ← tabs.mapM schedule
  let y ← Flow.eval truth (graph schs) (given trs c)
  let r ← collect kind y
  return ((schs,r.1),r.2)

/-- **It is the whole session**, where every schedule's graph is its party's session. -/
theorem graphSession_eq (ch : Channel C) (spec : SessionSpec) (salt : Nat → Nat → Nat → Nat → ByteArray)
    (graph : Array S → Flow (Kind.type C) SessionWire PlayedWire) (at_ : Array S → Party C E (kind.one.type C)) (trs : Array Trace)
    (same : ∀ schs c, Flow.eval truth (graph schs) (given trs c) = played kind <$> (session ch spec tabs (at_ schs) salt trs).run c) :
    graphSession kind tabs schedule graph trs = wholeSession ch spec tabs salt schedule at_ trs := by
  refine StateT.ext fun c => ?_
  rw [wholeSession,StateT.run_bind,mapM_lift]
  change (tabs.mapM schedule >>= fun schs => _) = _
  simp only [bind_assoc,pure_bind,same,map_eq_pure_bind,collect_played,ok_bind,StateT.run_bind,StateT.run_pure]
end Composed

section Variants
variable (ch : Channel C) (spec : SessionSpec) (tabs : Array Setup) (links : Nat → Nat)

/-- **Flock's session.** -/
def plainSession (schs : Array _root_.Flock.Schedule) (salt : Nat → Nat → Nat → Nat → ByteArray) :
    Flow (Kind.type C) SessionWire PlayedWire :=
  let party := plainParty ch tabs salt schs
  sessionFlow ch spec tabs plainProofs party.sch party.row salt fun i _ => plainRepetition ch tabs[i]! schs[i]! (links i)

/-- **Plain Flock's session's graph is its program**, for every statement that adds `links` claims. -/
theorem plainSession_eval (schs : Array _root_.Flock.Schedule) (salt : Nat → Nat → Nat → Nat → ByteArray) (trs : Array Trace)
    (c : C) (counted : Counted spec tabs links) (x : SessionWire → Val (Kind.type C)) (ht : x .traces = ⟨.traces,trs⟩)
    (hc : x .channel = ⟨.channel,c⟩) :
    Flow.eval truth (plainSession ch spec tabs links schs salt) x =
      played plainProofs <$> (session ch spec tabs (plainParty ch tabs salt schs) salt trs).run c :=
  sessionFlow_eval ch spec tabs plainProofs salt _ (plainParty ch tabs salt schs) links trs c
    (fun i r s tr g cm prior extras x given size => by
      rw [← size]
      exact plainRepetition_eval ch tabs[i]! schs[i]! x s tr g cm prior extras _ given) counted x ht hc

variable (tape : TapeZk) (full : Nat → Array (List F128) → Bool) (schs : Array (_root_.Flock.Schedule × Nat))

def padReads : PadWire → RepWire
  | .pads => .pads
  | _ => .unit

/-- A repetition of masked Flock, its pads committed first. -/
def paddedRepetition (i r : Nat) : Flow (Kind.type C) RepWire RepOut :=
  let pads := padsAt tabs tape schs i r
  Flow.bind .pads (.const "pads" .pads (pure pads)) #v[] <|
  Flow.sub (padsFlow (columns pads) (Nat.log2 (columns pads)) (tape.innerSalt i r)) padReads (onto .padded) <|
  maskedRepetition ch tabs[i]! schs[i]!.1 (maskingAt tabs tape schs i r) (full i) (domainOf spec i r) (links i)

/-- **Masked Flock's session.** -/
def maskedSession : Flow (Kind.type C) SessionWire PlayedWire :=
  let party := maskedParty ch spec tabs tape full schs
  sessionFlow ch spec tabs maskedProofs party.sch party.row tape.salt (paddedRepetition ch spec tabs links tape full schs)

/-- **Masked Flock's session's graph is its program**, for every tape and rank test. -/
theorem maskedSession_eval (trs : Array Trace) (c : C) (counted : Counted spec tabs links)
    (x : SessionWire → Val (Kind.type C)) (ht : x .traces = ⟨.traces,trs⟩) (hc : x .channel = ⟨.channel,c⟩) :
    Flow.eval truth (maskedSession ch spec tabs links tape full schs) x =
      played maskedProofs <$> (session ch spec tabs (maskedParty ch spec tabs tape full schs) tape.salt trs).run c :=
  sessionFlow_eval ch spec tabs maskedProofs tape.salt _ (maskedParty ch spec tabs tape full schs) links trs c
    (fun i r s tr g cm prior extras x given size => by
      evaluate [paddedRepetition,← size]
      rw [Flow.eval_sub,padsFlow_eval _ _ _ (by rfl),ok_bind]
      refine maskedRepetition_eval ch tabs[i]! schs[i]!.1 _ s tr g cm prior extras _ _ _ _ _ _ ?_ (by rfl) (by rfl)
      refine cast (congrArg (Given · s tr g cm prior extras _) (funext fun w => ?_)) ((given.after (w := .pads) (v := ⟨.pads,padsAt tabs tape schs i r⟩) (by decide)).after (w := .padded)
        (v := ⟨.padded,padsCommitted (padsAt tabs tape schs i r) (tape.innerSalt i r)⟩) (by decide))
      cases w <;> rfl) counted x ht hc
end Variants

end Verity.Flock.Argument.Prover
