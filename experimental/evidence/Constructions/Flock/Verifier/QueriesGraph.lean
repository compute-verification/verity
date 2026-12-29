import evidence.Constructions.Flock.Verifier.MerkleCheck
import evidence.Constructions.Flock.Verifier.Positions
import evidence.Constructions.Flock.Verifier.SumcheckGraph
import evidence.Constructions.Flows.Loops

/-! One level's lane rounds and queries as Core dataflows. A step of the
    opening runs on its state and the transcript together, one wire. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open _root_.Flock.Transcript
open _root_.Flock.Zk (Level0)
open Verity.Local

theorem go_demand {α : Type} (x : V α) (s : LState × Transcript) : go (demand x) s = x >>= fun a => pure ((a,s.1),s.2) := by
  cases x <;> rfl

/-- A level's queries are as many as its strata say. -/
theorem drawn_count (p : LigeritoProof) (lv : Level) (s : LState × Transcript) (d : (Queries × LState) × Transcript)
    (h : go (drawQueries p lv) s = .ok d) : d.1.1.1.size = queryCount lv := by
  rw [drawQueries,go_bind,bind_eq_ok] at h
  obtain ⟨c,_,h⟩ := h
  cases h
  exact positions_size lv _

variable (v : Variant)

/-- The wires of the opening, of a level and of its queries. -/
inductive OpeningWire where
  | proof | switched | live | lanes | cap | openings | queries | sum | levels | unit | opened
  | positions | rows | siblings | salts | weights | folds | normalisers | row | value | extra
  deriving DecidableEq

/-- What the lane rounds pass on. -/
inductive LaneCarry where
  | lanes | live
  deriving DecidableEq

def ligeritoOf (p : v.Proof) : LigeritoProof := (v.inner p).ligerito

/-- A step of the opening that leaves only its state. -/
def advance {O : Type} (name : String) (x : LigeritoProof → LM Unit) (rest : Flow (Kind.type v) OpeningWire O) :
    Flow (Kind.type v) OpeningWire O :=
  Flow.bind .live (.binary name .proof .live .live fun (p : v.Proof) (s : LState × Transcript) =>
    after_ <$> go (x (ligeritoOf v p)) s) #v[.proof,.live] rest

/-- Run one step of the opening at each place below n. -/
def advances {O : Type} (name : String) (n : Nat) (x : LigeritoProof → Nat → LM Unit)
    (rest : Flow (Kind.type v) OpeningWire O) : Flow (Kind.type v) OpeningWire O :=
  Flow.fold (n := n) .live (fun i => advance v name (fun p => x p i.val) (.ret fun _ => .live)) rest

theorem advances_eval {O : Type} (t : Val (Kind.type v) → Option Bool) (name : String) (n : Nat)
    (f : LigeritoProof → Nat → LM Unit) (rest : Flow (Kind.type v) OpeningWire O) (p : v.Proof) (s : LState × Transcript)
    (x : OpeningWire → Val (Kind.type v)) (hp : x .proof = ⟨.proof,p⟩) (hs : x .live = ⟨.live,s⟩) :
    Flow.eval t (advances v name n f rest) x =
      go (steps (fun i _ => f (ligeritoOf v p) i) n ()) s >>= fun r => Flow.eval t rest (bound x .live ⟨.live,after_ r⟩) := by
  have moved := steps_map (m := V) (after_ (α := Unit)) n (((),s.1),s.2)
    (fun i r => go (f (ligeritoOf v p) i) (after_ r)) (fun i s => after_ <$> go (f (ligeritoOf v p) i) s) fun _ _ => rfl
  rw [go_steps]
  unfold advances
  refine (Flow.eval_fold t OpeningWire.live .live (fun i s => after_ <$> go (f (ligeritoOf v p) i) s) _ _ _ s hs fun i s => by
    evaluate [advance,hp]
    rfl).trans ((congrArg (· >>= _) moved).trans ?_)
  simp only [map_eq_pure_bind,bind_assoc,pure_bind]

/-- What a draw of the opening leaves: its value, and the state after it. -/
@[reducible] def lanesDrawn : Drawn (Kind.type v) := ⟨.drawnLanes,.lanes,.live,fun d => d.1.1,after_,"state"⟩
@[reducible] def queriesDrawn : Drawn (Kind.type v) := ⟨.drawnQueries,.queries,.live,fun d => d.1.1,after_,"state"⟩

/-- One lane round. -/
def laneFlow (hide : v.Proof → Option Level0) (last : Bool) : Flow (Kind.type v) OpeningWire LaneCarry :=
  Flow.bind2 (lanesDrawn v) .lanes .live "lanes" (.ternary "lane round" .proof .lanes .live .drawnLanes
    fun (p : v.Proof) (now : Lanes) (s : LState × Transcript) => go (laneRound (hide p) (ligeritoOf v p) last now) s)
    #v[.proof,.lanes,.live] <|
  .ret fun | .lanes => .lanes | .live => .live

def laneWires (r : (Lanes × LState) × Transcript) : LaneCarry → Val (Kind.type v)
  | .lanes => ⟨.lanes,r.1.1⟩
  | .live => ⟨.live,after_ r⟩

def laneCarry : LaneCarry → OpeningWire
  | .lanes => .lanes
  | .live => .live

def laneLeaves : OpeningWire → Option LaneCarry
  | .lanes => some .lanes
  | .live => some .live
  | _ => none

theorem lane_eval (t : Val (Kind.type v) → Option Bool) (hide : v.Proof → Option Level0) (last : Bool) (p : v.Proof)
    (r : (Lanes × LState) × Transcript) (x : OpeningWire → Val (Kind.type v)) (hp : x .proof = ⟨.proof,p⟩) :
    Flow.eval t (laneFlow v hide last) (Sum.elim (laneWires v r) x ∘ fed laneLeaves) =
      laneWires v <$> go (laneRound (hide p) (ligeritoOf v p) last r.1.1) (after_ r) := by
  evaluate [laneFlow,Flow.eval_bind2,fed,laneLeaves,laneWires,Sum.elim_inl,Sum.elim_inr,hp]
  exact bind_congr fun d => congrArg Except.ok (funext fun w => by cases w <;> rfl)

/-- n lane rounds from no coins. -/
def lanesFlow {O : Type} (hide : v.Proof → Option Level0) (n : Nat) (last : Nat → Bool)
    (rest : Flow (Kind.type v) OpeningWire O) : Flow (Kind.type v) OpeningWire O :=
  Flow.bind .lanes (.const "no lanes" .lanes (pure (#[],(0,0)))) #v[] <|
  Flow.rounds (n := n) (fun i => laneFlow v hide (last i.val)) (fed laneLeaves) laneCarry laneLeaves rest

/-- The lane rounds, and the environment they leave. -/
theorem lanes_eval {O : Type} (t : Val (Kind.type v) → Option Bool) (hide : v.Proof → Option Level0) (n : Nat)
    (last : Nat → Bool) (rest : Flow (Kind.type v) OpeningWire O) (p : v.Proof) (s : LState × Transcript)
    (x : OpeningWire → Val (Kind.type v)) (hp : x .proof = ⟨.proof,p⟩) (hs : x .live = ⟨.live,s⟩) :
    Flow.eval t (lanesFlow v hide n last rest) x =
      go (steps (fun i => laneRound (hide p) (ligeritoOf v p) (last i)) n (#[],(0,0))) s >>= fun r =>
        Flow.eval t rest fun i => match laneLeaves i with
          | some c => laneWires v r c
          | none => x i := by
  evaluate [lanesFlow]
  rw [Flow.eval_rounds t (laneWires v) (fun i r => go (laneRound (hide p) (ligeritoOf v p) (last i) r.1.1) (after_ r))
    _ _ _ _ _ _ (((#[],(0,0)),s.1),s.2) (by funext w; cases w; rfl; exact hs)
    (fun i r => by exact lane_eval v t hide _ p r _ hp),go_steps]
  refine bind_congr fun r => ?_
  exact congrArg _ (funext fun i => by cases i <;> rfl)

def merkleReads : MerkleWire → OpeningWire
  | .cap => .cap
  | .positions => .positions
  | .rows => .rows
  | .siblings => .siblings
  | .salts => .salts
  | .unit => .unit

/-- A row folded by the lanes' coins over `width` lanes. -/
def foldedRow (width : Array F128 → Nat) (table : Array F256) (row : Array F128) : F256 :=
  (List.range' 0 (width row)).foldl (fun (acc : F256) l => acc + (table[l]!).smul (row[l]!)) 0

/-- Row j of the enforced sum. -/
def enforcedRow (width : Array F128 → Nat) (j : Nat) : Flow (Kind.type v) OpeningWire Unit :=
  Flow.bind .row (.unary "opened row" .rows .elements fun (rows : Array (Array F128)) => pure rows[j]!) #v[.rows] <|
  Flow.bind .value (.binary "folded row" .elements .words .sum fun (row : Array F128) (table : Array F256) =>
    pure (foldedRow width table row)) #v[.row,.folds] <|
  Flow.bind .sum (.ternary "add row" .sum .sum .elements .sum fun (e a : F256) (weights : Array F128) =>
    pure (e + a.smul weights[j]!)) #v[.sum,.value,.weights] <|
  .ret fun _ => .sum

/-- What a level's queries leave. -/
inductive Queried where
  | queries | sum | live
  deriving DecidableEq

/-- Draw a level's queries, open them, and sum the opened rows. -/
def queriesFlow (ms : MerkleScheme) (lv : Level) (lanes : Nat) (width : Array F128 → Nat) :
    Flow (Kind.type v) OpeningWire Queried :=
  Flow.bind2 (queriesDrawn v) .queries .live "queries" (.binary "draw queries" .proof .live .drawnQueries fun (p : v.Proof) (s : LState × Transcript) =>
    go (drawQueries (ligeritoOf v p) lv) s) #v[.proof,.live] <|
  Flow.bind .positions (.unary "positions" .queries .indices fun (q : Queries) => pure q.1) #v[.queries] <|
  Flow.bind .rows (.unary "rows" .openings .rows fun (o : LevelProof) => pure o.rows) #v[.openings] <|
  Flow.bind .siblings (.unary "siblings" .openings .files fun (o : LevelProof) => pure o.siblings) #v[.openings] <|
  Flow.bind .salts (.unary "salts" .openings .files fun (o : LevelProof) => pure o.salts) #v[.openings] <|
  Flow.sub (merkleFlow v ms lv.cap lv.d lanes (queryCount lv)) merkleReads (fun _ => none) <|
  Flow.bind .weights (.unary "row weights" .queries .elements fun (q : Queries) => pure (eqTable q.2)) #v[.queries] <|
  Flow.bind .folds (.unary "lane weights" .lanes .words fun (l : Lanes) => pure (eqTableK l.1)) #v[.lanes] <|
  Flow.bind .sum (.const "no rows" .sum (pure 0)) #v[] <|
  Flow.fold (n := lv.q) .sum (fun j => enforcedRow v width j.val) <|
  .ret fun | .queries => .queries | .sum => .sum | .live => .live

def queried (r : ((Queries × F256) × LState) × Transcript) : Queried → Val (Kind.type v)
  | .queries => ⟨.queries,r.1.1.1⟩
  | .sum => ⟨.sum,r.1.1.2⟩
  | .live => ⟨.live,after_ r⟩

theorem queries_eval (ms : MerkleScheme) (lv : Level) (lanes : Nat) (width : Array F128 → Nat) (p : v.Proof)
    (s : LState × Transcript) (cap : Array ByteArray) (o : LevelProof) (l : Lanes) (x : OpeningWire → Val (Kind.type v))
    (hp : x .proof = ⟨.proof,p⟩) (hs : x .live = ⟨.live,s⟩) (hc : x .cap = ⟨.files,cap⟩)
    (ho : x .openings = ⟨.openings,o⟩) (hl : x .lanes = ⟨.lanes,l⟩) :
    Flow.eval (truth v) (queriesFlow v ms lv lanes width) x =
      queried v <$> go (queries ms (ligeritoOf v p) lv cap o lanes width l.1) s := by
  unfold queries
  evaluate [queriesFlow,Flow.eval_bind2,Flow.eval_sub,hp,hs,ho,go_bind,go_pure,go_demand]
  cases h : go (drawQueries (ligeritoOf v p) lv) s with
  | error e => rfl
  | ok d =>
    simp only [ok_bind]
    rw [merkle_eval v ms cap lv.cap lv.d lanes (queryCount lv) d.1.1.1 o.rows o.siblings o.salts (drawn_count _ _ _ _ h) _ hc rfl rfl rfl rfl]
    evaluate [ho,hl]
    refine bind_congr fun _ => ?_
    rw [Flow.eval_fold (truth v) OpeningWire.sum .sum (fun j e => pure (e + (foldedRow width (eqTableK l.1) o.rows[j]!).smul
      ((eqTable d.1.1.2)[j]!))) _ _ _ 0 (by rfl) (fun j e => by
        evaluate [enforcedRow]
        rfl),steps_pure]
    exact congrArg Except.ok (funext fun w => by cases w <;> rfl)

end Verity.Flock.Argument.Verifier
