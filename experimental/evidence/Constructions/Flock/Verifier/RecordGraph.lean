import evidence.Constructions.Flock.Verifier.UpTo
import evidence.Constructions.Flock.Verifier.RecordSteps

/-! The session record's decoding as a Core dataflow. The text's parse is
    one step. After it a step is one field or one test, and each list of the
    record a loop as long as the setting's record has it. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open _root_.Flock.Record
open Verity.Local
open Lean (Json)

variable (v : Variant)

section Lists
variable (c k e : Kind) (empty : Kind.type v k) (push : Kind.type v k → Kind.type v e → Kind.type v k)
  (f : Kind.type v c → Nat → Json → V (Kind.type v e))

/-- Decode a JSON list item by item. The items are on wire `from_`, and
    `first` is what an item reads besides. `item i` decodes the i-th. -/
def listFlow (usual : Nat) (work : Nat → Nat) (item : Nat → Flow (Kind.type v) PartWire Unit) :
    Flow (Kind.type v) PartWire Unit :=
  Flow.bind .count (.unary "size" .jsons .index fun (xs : Array Json) => pure xs.size) #v[.from_] <|
  Flow.bind .list (.const "no items" k (pure empty)) #v[] <|
  upToFlow v k usual (fun i => work i + 1)
    (.quaternary "surplus" .jsons c .index k k fun (xs : Array Json) a n s => surplus (nextItem (f a) push xs) usual n s)
    #v[.from_,.first,.count,.list]
    (fun i =>
      Flow.sub (item i) id (onto .got) <|
      Flow.bind .list (.binary "append" k e k fun s x => pure (push s x)) #v[.list,.got] <|
      .ret fun _ => .list) <|
  .ret fun _ => .list

theorem listFlow_eval (usual : Nat) (work : Nat → Nat) (item : Nat → Flow (Kind.type v) PartWire Unit)
    (xs : Array Json) (a : Kind.type v c) (x : PartWire → Val (Kind.type v)) (hx : x .from_ = ⟨.jsons,xs⟩) (ha : x .first = ⟨c,a⟩)
    (each : ∀ i y, y .from_ = ⟨.jsons,xs⟩ → y .first = ⟨c,a⟩ →
      Flow.eval (truth v) (item i) y = (fun b _ => ⟨e,b⟩) <$> f a i xs[i]!) :
    Flow.eval (truth v) (listFlow v c k e empty push f usual work item) x =
      (fun s _ => (⟨k,s⟩ : Val (Kind.type v))) <$> steps (nextItem (f a) push xs) xs.size empty := by
  evaluate [listFlow,hx]
  rw [upToFlow_eval v k usual _ _ _ (nextItem (f a) push xs) _ _ xs.size empty _ (by rfl) (by rfl)]
  · evaluate []
    rfl
  · intro i s y h same
    rw [Flow.eval_sub,each i (y ∘ id) ((same .from_ (by decide) (by decide)).trans hx)
      ((same .first (by decide) (by decide)).trans ha)]
    evaluate [onto,h,nextItem]
    rfl
  · intro s y h same
    simp only [Function.comp_def,get_four_first,get_four_second,get_four_third,get_four_fourth,h,
      same .count (by decide) (by decide),same .from_ (by decide) (by decide),same .first (by decide) (by decide),hx,ha,
      bound,reduceCtorEq,↓reduceIte,Val.as_mk,pure_bind,map_eq_pure_bind]

theorem listFlow_work (usual : Nat) (work : Nat → Nat) (item : Nat → Flow (Kind.type v) PartWire Unit)
    (each : ∀ i, workOf (item i) = work i ∧ Even (item i)) :
    workOf (listFlow v c k e empty push f usual work item) = 3 + ((List.finRange usual).map fun i => work i.val + 2).sum ∧
      Even (listFlow v c k e empty push f usual work item) := by
  have := upToFlow_work v k usual (fun i => work i + 1)
    (.quaternary "surplus" .jsons c .index k k fun (xs : Array Json) a n s => surplus (nextItem (f a) push xs) usual n s)
    #v[.from_,.first,.count,.list]
    (fun i =>
      Flow.sub (item i) id (onto .got) <|
      Flow.bind .list (.binary "append" k e k fun s x => pure (push s x)) #v[.list,.got] <|
      .ret fun _ => .list) (.ret fun _ => .list) fun i => by
        simp only [work_sub,work_bind,work_ret,even_sub,even_bind,even_ret,each,and_self]
  simp only [listFlow,work_bind,even_bind,this,work_ret,even_ret,and_true,Nat.add_assoc,Nat.reduceAdd]
  omega
end Lists

/-- An item that is decoded in one step. -/
def oneStep (name : String) (e : Kind) (f : Json → V (Kind.type v e)) (i : Nat) : Flow (Kind.type v) PartWire Unit :=
  Flow.bind .got (.unary name .jsons e fun (xs : Array Json) => f xs[i]!) #v[.from_] <|
  .ret fun _ => .got

theorem oneStep_eval (name : String) (e : Kind) (f : Json → V (Kind.type v e)) (i : Nat) (xs : Array Json)
    (x : PartWire → Val (Kind.type v)) (h : x .from_ = ⟨.jsons,xs⟩) :
    Flow.eval (truth v) (oneStep v name e f i) x = (fun b _ => (⟨e,b⟩ : Val (Kind.type v))) <$> f xs[i]! := by
  evaluate [oneStep,h]
  rfl

theorem oneStep_work (name : String) (e : Kind) (f : Json → V (Kind.type v e)) (i : Nat) :
    workOf (oneStep v name e f i) = 1 ∧ Even (oneStep v name e f i) := by
  simp only [oneStep,work_bind,work_ret,even_bind,even_ret,and_self]

/-- A list of field elements in hexadecimal. -/
def elementsFlow (n : Nat) : Flow (Kind.type v) PartWire Unit :=
  listFlow v .unit .elements .element #[] Array.push (fun _ _ => element) n (fun _ => 1)
    (oneStep v "element" .element element)

theorem elementsFlow_eval (n : Nat) (xs : Array Json) (x : PartWire → Val (Kind.type v)) (hx : x .from_ = ⟨.jsons,xs⟩)
    (hu : x .first = ⟨.unit,()⟩) :
    Flow.eval (truth v) (elementsFlow v n) x = (fun s _ => (⟨.elements,s⟩ : Val (Kind.type v))) <$> xs.mapM element := by
  rw [elementsFlow,listFlow_eval v .unit .elements .element _ _ _ n _ _ xs () x hx hu,map_steps]
  exact fun i y h _ => oneStep_eval v _ .element element i xs y h

def elementsWork (n : Nat) : Nat := 3 + n*3

theorem elementsFlow_work (n : Nat) : workOf (elementsFlow v n) = elementsWork n ∧ Even (elementsFlow v n) := by
  have := listFlow_work v .unit .elements .element #[] Array.push (fun _ _ => element) n (fun _ => 1) _
    (oneStep_work v "element" .element element)
  rwa [work_same _ _ fun _ => rfl] at this

/-- The items of a list's item are its own list. -/
def innerReads : PartWire → PartWire
  | .from_ => .second
  | w => w

def pointItem (coordinates i : Nat) : Flow (Kind.type v) PartWire Unit :=
  Flow.bind .second (.unary "point" .jsons .jsons fun (xs : Array Json) => pointItems xs[i]!) #v[.from_] <|
  Flow.sub (elementsFlow v coordinates) innerReads (onto .got) <|
  .ret fun _ => .got

theorem pointItem_work (coordinates i : Nat) :
    workOf (pointItem v coordinates i) = 1 + elementsWork coordinates ∧ Even (pointItem v coordinates i) := by
  simp only [pointItem,work_bind,work_sub,work_ret,even_bind,even_sub,even_ret,elementsFlow_work,and_self,Nat.add_zero]

/-- The link points, each a list of coordinates. -/
def pointsFlow (points coordinates : Nat) : Flow (Kind.type v) PartWire Unit :=
  listFlow v .unit .rows .elements #[] Array.push (fun _ _ => linkPoint) points
    (fun _ => 1 + elementsWork coordinates) (pointItem v coordinates)

theorem pointsFlow_eval (points coordinates : Nat) (xs : Array Json) (x : PartWire → Val (Kind.type v))
    (hx : x .from_ = ⟨.jsons,xs⟩) (hu : x .first = ⟨.unit,()⟩) :
    Flow.eval (truth v) (pointsFlow v points coordinates) x = (fun s _ => (⟨.rows,s⟩ : Val (Kind.type v))) <$>
      xs.mapM linkPoint := by
  rw [pointsFlow,listFlow_eval v .unit .rows .elements _ _ _ points _ _ xs () x hx hu,map_steps]
  intro i y h u
  evaluate [pointItem,linkPoint,h]
  refine bind_congr fun items => ?_
  rw [Flow.eval_sub,elementsFlow_eval v coordinates items _ (by rfl) (by exact u)]
  evaluate [onto]
  rfl

def pointsWork (points coordinates : Nat) : Nat := 3 + points*(1 + elementsWork coordinates + 2)

theorem pointsFlow_work (points coordinates : Nat) :
    workOf (pointsFlow v points coordinates) = pointsWork points coordinates ∧ Even (pointsFlow v points coordinates) := by
  have := listFlow_work v .unit .rows .elements #[] Array.push (fun _ _ => linkPoint) points _ (pointItem v coordinates)
    fun i => pointItem_work v coordinates i
  rwa [work_same _ _ fun _ => rfl] at this

/-- The wires of one round's decoding. -/
inductive RecordRoundWire where
  | rounds | name | json | unit | count | digest | items | coins | kept | round
  deriving DecidableEq

def coinReads : PartWire → RecordRoundWire
  | .from_ => .items
  | _ => .unit

/-- Round k of a stream, S12, with the number of coins the setting's has. -/
def recordRoundFlow (spec : SessionSpec) (k coins : Nat) : Flow (Kind.type v) RecordRoundWire Unit :=
  Flow.bind .json (.unary "round" .jsons .json fun (rs : Array Json) => pure rs[k]!) #v[.rounds] <|
  Flow.bind .unit (.binary "round order" .text .json .unit fun (name : String) (r : Json) => roundOrderOk name k r)
    #v[.name,.json] <|
  Flow.bind .count (.unary "coin count" .json .index fun (r : Json) => nat r "n") #v[.json] <|
  Flow.bind .digest (.unary "message digest" .json .bytes (roundDigest spec)) #v[.json] <|
  Flow.bind .items (.unary "coins" .json .jsons fun (r : Json) => arr r "coins") #v[.json] <|
  Flow.sub (elementsFlow v coins) coinReads (onto .coins) <|
  Flow.bind .unit (.quinary "round shape" .text .json .index .bytes .elements .unit
    fun (name : String) (r : Json) (n : Nat) (sha : ByteArray) (coins : Array F128) => roundOk spec name k r n sha coins)
    #v[.name,.json,.count,.digest,.coins] <|
  Flow.bind .kept (.ternary "retained bytes" .text .json .bytes .retained
    fun (name : String) (r : Json) (sha : ByteArray) => retained spec name k r sha) #v[.name,.json,.digest] <|
  Flow.bind .round (.quaternary "round record" .index .bytes .elements .retained .round
    fun (n : Nat) (sha : ByteArray) (coins : Array F128) (bytes : Option ByteArray) => pure ⟨n,sha,coins,bytes⟩)
    #v[.count,.digest,.coins,.kept] <|
  .ret fun _ => .round

theorem recordRoundFlow_eval (spec : SessionSpec) (k coins : Nat) (rs : Array Json) (name : String)
    (x : RecordRoundWire → Val (Kind.type v)) (hr : x .rounds = ⟨.jsons,rs⟩) (hn : x .name = ⟨.text,name⟩) :
    Flow.eval (truth v) (recordRoundFlow v spec k coins) x =
      (fun r _ => (⟨.round,r⟩ : Val (Kind.type v))) <$> roundOf spec name k rs[k]! := by
  evaluate [recordRoundFlow,roundOf,hr,hn]
  refine bind_congr fun _ => bind_congr fun _ => bind_congr fun _ => bind_congr fun items => ?_
  rw [Flow.eval_sub,elementsFlow_eval v coins items _ (by rfl) (by rfl)]
  evaluate [onto,hn]
  rfl

theorem recordRoundFlow_work (spec : SessionSpec) (k coins : Nat) :
    workOf (recordRoundFlow v spec k coins) = 8 + elementsWork coins ∧ Even (recordRoundFlow v spec k coins) := by
  simp only [recordRoundFlow,work_bind,work_sub,work_ret,even_bind,even_sub,even_ret,elementsFlow_work,and_self,and_true]
  omega

/-- The rounds' own list, and the name of their stream. -/
def recordRoundReads : RecordRoundWire → PartWire
  | .rounds => .from_
  | _ => .first

def roundItem (spec : SessionSpec) (plan : List Nat) (k : Nat) : Flow (Kind.type v) PartWire Unit :=
  Flow.sub (recordRoundFlow v spec k (plan.getD k 0)) recordRoundReads (onto .got) <|
  .ret fun _ => .got

/-- A stream's rounds: `plan` lists the coins of each. -/
def roundsFlow (spec : SessionSpec) (plan : List Nat) : Flow (Kind.type v) PartWire Unit :=
  listFlow v .text .rounds .round #[] Array.push (roundOf spec) plan.length (fun k => 8 + elementsWork (plan.getD k 0))
    (roundItem v spec plan)

theorem roundsFlow_eval (spec : SessionSpec) (plan : List Nat) (rs : Array Json) (name : String)
    (x : PartWire → Val (Kind.type v)) (hr : x .from_ = ⟨.jsons,rs⟩) (hn : x .first = ⟨.text,name⟩) :
    Flow.eval (truth v) (roundsFlow v spec plan) x =
      (fun s _ => (⟨.rounds,s⟩ : Val (Kind.type v))) <$> rs.mapIdxM (roundOf spec name) := by
  rw [roundsFlow,listFlow_eval v .text .rounds .round _ _ _ _ _ _ rs name x hr hn,mapIdx_steps]
  intro k y h n
  rw [roundItem,Flow.eval_sub,recordRoundFlow_eval v spec k _ rs name _ (by exact h) (by exact n)]
  evaluate [onto]
  rfl

def roundsWork (plan : List Nat) : Nat :=
  3 + ((List.finRange plan.length).map fun k => 8 + elementsWork (plan.getD k.val 0) + 2).sum

theorem roundsFlow_work (spec : SessionSpec) (plan : List Nat) :
    workOf (roundsFlow v spec plan) = roundsWork plan ∧ Even (roundsFlow v spec plan) :=
  listFlow_work v .text .rounds .round _ _ _ _ _ _ fun k => by
    simp only [roundItem,work_sub,work_ret,even_sub,even_ret,recordRoundFlow_work,and_self,Nat.add_zero]

/-- The wires of one stream's decoding. -/
inductive StreamWire where
  | streams | json | name | items | rounds | stream
  deriving DecidableEq

def streamRounds : PartWire → StreamWire
  | .from_ => .items
  | _ => .name

/-- Stream i of the record, S12. -/
def streamFlow (spec : SessionSpec) (plan : List Nat) (i : Nat) : Flow (Kind.type v) StreamWire Unit :=
  Flow.bind .json (.unary "stream" .jsons .json fun (ss : Array Json) => pure ss[i]!) #v[.streams] <|
  Flow.bind .name (.unary "stream name" .json .text fun (s : Json) => str s "stream") #v[.json] <|
  Flow.bind .items (.unary "rounds" .json .jsons fun (s : Json) => arr s "rounds") #v[.json] <|
  Flow.sub (roundsFlow v spec plan) streamRounds (onto .rounds) <|
  Flow.bind .stream (.ternary "stream record" .json .text .rounds .stream (streamWith spec)) #v[.json,.name,.rounds] <|
  .ret fun _ => .stream

def streamItem (spec : SessionSpec) (plan : List Nat) (i : Nat) : Flow (Kind.type v) PartWire Unit :=
  Flow.sub (streamFlow v spec plan i) (fun _ => .from_) (onto .got) <|
  .ret fun _ => .got

/-- The record's streams, one for each repetition of the tables. -/
def streamsFlow (spec : SessionSpec) (streams : Nat) (plan : List Nat) : Flow (Kind.type v) PartWire Unit :=
  listFlow v .unit .streams .stream #[] Array.push (fun _ _ => streamIn spec) streams (fun _ => 4 + roundsWork plan)
    (streamItem v spec plan)

theorem streamsFlow_eval (spec : SessionSpec) (streams : Nat) (plan : List Nat) (ss : Array Json)
    (x : PartWire → Val (Kind.type v)) (hs : x .from_ = ⟨.jsons,ss⟩) (hu : x .first = ⟨.unit,()⟩) :
    Flow.eval (truth v) (streamsFlow v spec streams plan) x =
      (fun s _ => (⟨.streams,s⟩ : Val (Kind.type v))) <$> ss.mapM (streamIn spec) := by
  rw [streamsFlow,listFlow_eval v .unit .streams .stream _ _ _ _ _ _ ss () x hs hu,map_steps]
  intro i y h _
  rw [streamItem,Flow.eval_sub]
  evaluate [streamFlow,streamIn,h]
  refine bind_congr fun name => bind_congr fun items => ?_
  rw [Flow.eval_sub,roundsFlow_eval v spec plan items name _ (by rfl) (by rfl)]
  evaluate [onto]
  rfl

def streamsWork (streams : Nat) (plan : List Nat) : Nat := 3 + streams*(4 + roundsWork plan + 2)

theorem streamsFlow_work (spec : SessionSpec) (streams : Nat) (plan : List Nat) :
    workOf (streamsFlow v spec streams plan) = streamsWork streams plan ∧ Even (streamsFlow v spec streams plan) := by
  have := listFlow_work v .unit .streams .stream #[] Array.push (fun _ _ => streamIn spec) streams
    (fun _ => 4 + roundsWork plan) (streamItem v spec plan) fun i => by
      simp only [streamItem,streamFlow,work_bind,work_sub,work_ret,even_bind,even_sub,even_ret,roundsFlow_work,and_self,and_true]
      omega
  rwa [work_same _ _ fun _ => rfl] at this

/-- The digests of the proof files, one for each stream. -/
def digestsFlow (spec : SessionSpec) (streams : Nat) : Flow (Kind.type v) PartWire Unit :=
  listFlow v .unit .digests .digest #[] Array.push (fun _ _ => proofDigest spec) streams (fun _ => 1)
    (oneStep v "proof digest" .digest (proofDigest spec))

theorem digestsFlow_eval (spec : SessionSpec) (streams : Nat) (ps : Array Json) (x : PartWire → Val (Kind.type v))
    (hp : x .from_ = ⟨.jsons,ps⟩) (hu : x .first = ⟨.unit,()⟩) :
    Flow.eval (truth v) (digestsFlow v spec streams) x =
      (fun s _ => (⟨.digests,s⟩ : Val (Kind.type v))) <$> ps.mapM (proofDigest spec) := by
  rw [digestsFlow,listFlow_eval v .unit .digests .digest _ _ _ _ _ _ ps () x hp hu,map_steps]
  exact fun i y h _ => oneStep_eval v _ .digest (proofDigest spec) i ps y h

theorem digestsFlow_work (spec : SessionSpec) (streams : Nat) :
    workOf (digestsFlow v spec streams) = 3 + streams*3 ∧ Even (digestsFlow v spec streams) := by
  have := listFlow_work v .unit .digests .digest #[] Array.push (fun _ _ => proofDigest spec) streams (fun _ => 1) _
    (oneStep_work v "proof digest" .digest (proofDigest spec))
  rwa [work_same _ _ fun _ => rfl] at this

section Tables
variable (value : String → Json → V ByteArray) (test : String → Json → ByteArray → V Unit)

def tableFlow (t : String) : Flow (Kind.type v) PartWire Unit :=
  Flow.bind .got (.unary "table value" .json .bytes (value t)) #v[.from_] <|
  Flow.bind .second (.binary "table digest" .json .bytes .unit (test t)) #v[.first,.got] <|
  Flow.bind .list (.binary "append" .files .bytes .files fun (s : Array ByteArray) (b : ByteArray) => pure (s.push b))
    #v[.list,.got] <|
  .ret fun _ => .list

/-- One value for each table of the statement, from wire `from_`, and its
    test against wire `first`. -/
def tablesFlow (tables : Array String) : Flow (Kind.type v) PartWire Unit :=
  Flow.bind .list (.const "no tables" .files (pure #[])) #v[] <|
  Flow.rounds (S := Unit) (n := tables.size)
    (fun i => tableFlow v value test tables[i.val]!)
    (fun | .list => .inl () | w => .inr w) (fun _ => .list) (onto .list) <|
  .ret fun _ => .list

theorem tablesFlow_eval (tables : Array String) (a b : Json) (x : PartWire → Val (Kind.type v)) (ha : x .from_ = ⟨.json,a⟩)
    (hb : x .first = ⟨.json,b⟩) :
    Flow.eval (truth v) (tablesFlow v value test tables) x = (fun s _ => (⟨.files,s⟩ : Val (Kind.type v))) <$>
      tables.mapM (fun t => (do let p ← value t a; test t b p; pure p : V ByteArray)) := by
  rw [map_steps]
  evaluate [tablesFlow]
  rw [Flow.eval_rounds (truth v) (fun s (_ : Unit) => (⟨.files,s⟩ : Val (Kind.type v)))
    (nextItem (fun _ t => do let p ← value t a; test t b p; pure p) Array.push tables) _ _ _ _ _ _ #[] (by rfl)]
  · evaluate [onto]
    rfl
  · intro i s
    evaluate [tableFlow,nextItem,ha,hb,Sum.elim_inr,Sum.elim_inl]
    rfl

theorem tablesFlow_work (tables : Array String) :
    workOf (tablesFlow v value test tables) = 1 + tables.size*3 ∧ Even (tablesFlow v value test tables) := by
  simp only [tablesFlow,tableFlow,work_bind,work_rounds,work_ret,even_bind,even_rounds,even_ret,implies_true,and_self,
    work_same _ _ fun _ => rfl,Nat.add_zero,Nat.reduceAdd]
end Tables

/-- The wires of the check that a stream is a repetition's. -/
inductive OwnWire where
  | streams | roots | stream | unit
  deriving DecidableEq

/-- S11 and S13 for repetition i of the tables. -/
def ownFlow (spec : SessionSpec) (i : Nat) : Flow (Kind.type v) OwnWire Empty :=
  Flow.bind .stream (.unary "stream named" .streams .stream (streamNamed spec.repStreams[i]!.2.2)) #v[.streams] <|
  Flow.bind .unit (.unary "root stream" .stream .unit (rootStreamOk spec spec.repStreams[i]!)) #v[.stream] <|
  Flow.bind .unit (.binary "bound root" .stream .files .unit (boundRootOk spec spec.repStreams[i]!)) #v[.stream,.roots] <|
  .ret Empty.elim

theorem ownFlow_eval (spec : SessionSpec) (i : Nat) (streams : Array StreamRec) (roots : Array ByteArray)
    (x : OwnWire → Val (Kind.type v)) (hs : x .streams = ⟨.streams,streams⟩) (hr : x .roots = ⟨.files,roots⟩) :
    Flow.eval (truth v) (ownFlow v spec i) x = (fun _ => Empty.elim) <$> repStreamOk spec streams roots spec.repStreams[i]! := by
  evaluate [ownFlow,repStreamOk,hs,hr]
  exact bind_congr fun _ => bind_congr fun _ => bind_congr fun _ => congrArg Except.ok (funext fun i => i.elim)

/-- The wires of the record's decoding. -/
inductive RecordWire where
  | text | json | link | unit | rootB | rootF | words | digests | publics | items | points | values | streams | exchanged
  | proofs | session
  deriving DecidableEq

def linkReads : PartWire → RecordWire := fun _ => .link

def publicReads : PartWire → RecordWire
  | .first => .digests
  | _ => .words

def itemReads : PartWire → RecordWire
  | .from_ => .items
  | _ => .unit

def ownReads : OwnWire → Empty ⊕ RecordWire
  | .streams => .inr .streams
  | .roots => .inr .rootB
  | _ => .inr .unit

/-- Decode the session record and run S1 to S14. `plan` lists the coins of
    a repetition's rounds. -/
def recordFlow (spec : SessionSpec) (plan : List Nat) : Flow (Kind.type v) RecordWire Unit :=
  Flow.bind .json (.unary "parse" .text .json parseRecord) #v[.text] <|
  Flow.bind .unit (.unary "record kind" .json .unit kindOk) #v[.json] <|
  Flow.bind .unit (.unary "hello" .json .unit (helloOk spec)) #v[.json] <|
  Flow.bind .unit (.unary "link required" .json .unit exchangeOk) #v[.json] <|
  Flow.bind .link (.unary "link" .json .json (linkOf spec)) #v[.json] <|
  Flow.bind .unit (.unary "unit draw" .json .unit (drawOk spec)) #v[.json] <|
  Flow.sub (tablesFlow v rootOf (rootDigestOk spec) spec.tables) linkReads (onto .rootB) <|
  Flow.bind .rootF (.unary "root_F" .json .bytes freeRoot) #v[.link] <|
  Flow.bind .unit (.binary "root_F digest" .json .bytes .unit (freeRootOk spec)) #v[.link,.rootF] <|
  Flow.bind .words (.unary "publics" .json .json fun (l : Json) => fld l "publics") #v[.link] <|
  Flow.bind .digests (.unary "publics' digests" .json .json fun (l : Json) => fld l s!"publics_{spec.dk}") #v[.link] <|
  Flow.sub (tablesFlow v publicOf (publicDigestOk spec) spec.tables) publicReads (onto .publics) <|
  Flow.bind .items (.unary "points" .json .jsons fun (l : Json) => arr l "points") #v[.link] <|
  Flow.sub (pointsFlow v spec.points spec.mPts) itemReads (onto .points) <|
  Flow.bind .unit (.unary "points' shape" .rows .unit (pointsOk spec)) #v[.points] <|
  Flow.bind .items (.unary "values" .json .jsons fun (l : Json) => arr l "y") #v[.link] <|
  Flow.sub (elementsFlow v (spec.points*spec.tables.size)) itemReads (onto .values) <|
  Flow.bind .unit (.unary "values are zero" .elements .unit (valuesOk spec)) #v[.values] <|
  Flow.bind .items (.unary "streams" .json .jsons fun (j : Json) => arr j "streams") #v[.json] <|
  Flow.sub (streamsFlow v spec spec.repStreams.size plan) itemReads (onto .streams) <|
  Flow.bind .unit (.unary "streams' names" .streams .unit (streamsOk spec)) #v[.streams] <|
  Flow.rounds (S := Empty) (n := spec.repStreams.size) (fun i => ownFlow v spec i.val) ownReads Empty.elim (fun _ => none) <|
  Flow.bind .exchanged (.quaternary "exchanged bytes" .bytes .files .rows .elements .bytes (exchanged spec))
    #v[.rootF,.rootB,.points,.values] <|
  Flow.bind .unit (.binary "exchange digest" .json .bytes .unit (exchangedOk spec)) #v[.json,.exchanged] <|
  Flow.bind .items (.unary "proof digests" .json .jsons fun (j : Json) => arr j s!"proof_{spec.dk}") #v[.json] <|
  Flow.sub (digestsFlow v spec spec.repStreams.size) itemReads (onto .proofs) <|
  Flow.bind .session (.quinary "session" .bytes .files .files .rows .elements .session
    fun (rootF : ByteArray) (rootB publics : Array ByteArray) (points : Array (Array F128)) (y : Array F128) =>
      pure { rootF, rootB, publics, points, y, streams := #[], proofSha := #[] })
    #v[.rootF,.rootB,.publics,.points,.values] <|
  Flow.bind .session (.ternary "session streams" .session .streams .digests .session
    fun (r : RunRecord) (streams : Array StreamRec) (proofSha : Array (String × String)) => pure { r with streams, proofSha })
    #v[.session,.streams,.proofs] <|
  .ret fun _ => .session

theorem record_flow (spec : SessionSpec) (plan : List Nat) (text : String) (x : RecordWire → Val (Kind.type v))
    (h : x .text = ⟨.text,text⟩) :
    Flow.eval (truth v) (recordFlow v spec plan) x =
      (fun r _ => (⟨.session,r⟩ : Val (Kind.type v))) <$> Record.decode spec text := by
  rw [decode_steps]
  evaluate [recordFlow,decodeSteps,h]
  refine bind_congr fun j => bind_congr fun _ => bind_congr fun _ => bind_congr fun _ =>
    bind_congr fun l => bind_congr fun _ => ?_
  rw [Flow.eval_sub,tablesFlow_eval v _ _ spec.tables l l _ (by rfl) (by rfl)]
  evaluate [onto]
  refine bind_congr fun rootB => bind_congr fun rootF => bind_congr fun _ => bind_congr fun pubs => bind_congr fun shas => ?_
  rw [Flow.eval_sub,tablesFlow_eval v _ _ spec.tables pubs shas _ (by rfl) (by rfl)]
  evaluate [onto]
  refine bind_congr fun publics => bind_congr fun items => ?_
  rw [Flow.eval_sub,pointsFlow_eval v _ _ items _ (by rfl) (by rfl)]
  evaluate [onto]
  refine bind_congr fun points => bind_congr fun _ => bind_congr fun items => ?_
  rw [Flow.eval_sub,elementsFlow_eval v _ items _ (by rfl) (by rfl)]
  evaluate [onto]
  refine bind_congr fun y => bind_congr fun _ => bind_congr fun items => ?_
  rw [Flow.eval_sub,streamsFlow_eval v spec _ plan items _ (by rfl) (by rfl)]
  evaluate [onto]
  refine bind_congr fun streams => bind_congr fun _ => ?_
  rw [Flow.eval_rounds (truth v) (fun _ => Empty.elim) (fun i _ => repStreamOk spec streams rootB spec.repStreams[i]!)
    _ _ _ _ _ _ () (by funext i; exact i.elim) fun i _ => ownFlow_eval v spec i.val streams rootB _ (by rfl) (by rfl)]
  evaluate []
  refine bind_congr fun _ => bind_congr fun lb => bind_congr fun _ => bind_congr fun items => ?_
  rw [Flow.eval_sub,digestsFlow_eval v spec _ items _ (by rfl) (by rfl)]
  evaluate [onto]
  rfl

/-- The steps of a record's decoding: of so many tables, points of so many
    coordinates, streams, and rounds of a stream with their coins. -/
def recordWork (tables points coordinates streams : Nat) (plan : List Nat) : Nat :=
  26 + 6*tables + pointsWork points coordinates + elementsWork (points*tables) + streamsWork streams plan + 6*streams

theorem recordFlow_work (spec : SessionSpec) (plan : List Nat) : workOf (recordFlow v spec plan) =
    recordWork spec.tables.size spec.points spec.mPts spec.repStreams.size plan ∧ Even (recordFlow v spec plan) := by
  have own : ∀ i, workOf (ownFlow v spec i) = 3 ∧ Even (ownFlow v spec i) := fun i => by
    simp only [ownFlow,work_bind,work_ret,even_bind,even_ret,and_self]
  constructor
  · simp only [recordFlow,work_bind,work_sub,work_ret,work_rounds,tablesFlow_work,pointsFlow_work,elementsFlow_work,
      streamsFlow_work,digestsFlow_work,own,work_same _ _ fun _ => rfl,recordWork]
    omega
  · simp only [recordFlow,even_bind,even_sub,even_ret,even_rounds,tablesFlow_work,pointsFlow_work,elementsFlow_work,
      streamsFlow_work,digestsFlow_work,own,implies_true,and_self]

end Verity.Flock.Argument.Verifier
