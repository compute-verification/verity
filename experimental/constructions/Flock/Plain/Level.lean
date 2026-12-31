module

public import constructions.Flock.Plain.Reduce

/- Opening one level. Only fixed-size bundles cross the graph. All lengths
   are functions of the public level, including the sibling count. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.Flock.Plain.PCS
open Verity.Dataflow FlockTyped Party
open scoped Verity.Dataflow.Named
local infixr:25 " ⟶ " => Flow

abbrev Cap (l : Level) := Vector Hash (2^l.cap)
abbrev Salts (l : Level) := Vec (2^l.d) (Vec saltBits Bool)
abbrev Path (l : Level) := Vec (2^l.lanes) Word × Vec saltBits Bool × Vector Hash (l.d-l.cap)
abbrev Tree (l : Level) := Vec (2^l.d) (Path l)
abbrev Answers (l : Level) := Vector (Path l) l.queries
abbrev Queries (l : Level) := Vec l.queries E × Vec (Nat.log2 (l.queries-1)+1) E
abbrev QueryDraws (l : Level) := Queries l × E
abbrev SampleDraws (b : Level) := Vec (b.cols+4) E × E
abbrev Draws (a b : Level) := Vec a.lanes K × SampleDraws b × SampleDraws b × QueryDraws a
abbrev Packet (a b : Level) := Vec a.lanes (Said E) × Cap b × (E × Said E) × (E × Said E) × Said E

/-- The table of words and weights at a public dimension. -/
abbrev State (n : Nat) := Vector (K × K) (2^n)
def save (n : Nat) (f : Front E) : State n := Vector.ofFn fun i => (f.word i.val,f.weight i.val)
def read {n : Nat} (s : State n) : Front E :=
  let atIndex := entryOr ((0,0) : K × K) s
  ⟨2^n, Prod.fst ∘ atIndex, Prod.snd ∘ atIndex⟩

def commit (l : Level) (table : Nat → E) (salt : Salts l) : Tree l × Cap l :=
  let (cm,cap) := commitLevel domain node leaf packing.bit l table (List.ofFn fun i => List.ofFn (salt i))
  let rows := cm.rows.toArray.map List.toArray
  let caps := cap.toArray
  let tree := Vector.ofFn fun i : Fin (2^l.d) =>
    let path := (siblings cm.layers (l.d-l.cap) i.val).toArray
    let row := rows[i.val]!
    ((fun j : Fin (2^l.lanes) => row[j.val]!), salt i, Vector.ofFn fun j : Fin (l.d-l.cap) => path[j.val]!)
  (entry tree, Vector.ofFn fun i => caps[i.val]!)

def queryAt (l : Level) (tree : Tree l) (q : Queries l) : Answers l :=
  let pos := (positions low l (List.ofFn q.1)).toArray
  Vector.ofFn fun i => tree (Fin.ofNat _ pos[i.val]!)

def laneStep (cols : Nat) (split : Bool) (n : Nat) :
    (State (cols+(n+1)) × K) ⟶ (State (cols+n) × Said E) :=
  program (state, r) do
    let (next, msg) ← atParty prover (named "lane" (compute (A := State (cols+(n+1)) × K) fun x =>
      let f := ((read x.1).halve x.2).tabled
      (save (cols+n) f, (if split && n == 0 then f.split else f).message))) (state, r)
    let sent ← receive (Said E) msg
    return (next, sent)

def lanes (a : Level) (split : Bool) :=
  descend (fun n => State (a.cols+n)) (laneStep a.cols split) a.lanes

/-- Batch a new linear observation only after its prover message has crossed. -/
def addWeight (n : Nat) : (State n × Vector K (2^n) × E) ⟶ State n :=
  atParty prover (compute fun (s,aux,r) => save n ((read s).join (entryOr 0 aux) r))

def observe (b : Level) : (State (b.cols+b.lanes) × SampleDraws b) ⟶ (State (b.cols+b.lanes) × E × Said E) :=
  named "sample" <|
  program (state, point, batch) do
    let (aux, value, message) ← atParty prover (compute (A := State (b.cols+b.lanes) × Vec (b.cols+4) E)
      fun x =>
        let f := read x.1
        let (more,y) := sample f.table (List.ofFn x.2)
        let g := {f with weight := more}
        (Vector.ofFn (fun i => more i.val), y, g.message)) (state, point)
    let msg ← receive (E × Said E) (value, message)
    let next ← addWeight (b.cols+b.lanes) (state, aux, batch)
    return (next, msg)

def consistency (a b : Level) :
    (State (b.cols+b.lanes) × Tree a × QueryDraws a) ⟶ (State (b.cols+b.lanes) × Answers a × Said E) :=
  named "consistency" <|
  program (state, tree, queries, batch) do
    let (aux, answers, message) ← atParty prover (compute
      (A := State (b.cols+b.lanes) × Tree a × Queries a) fun (s,t,q) =>
        let more := consistencyTable domain a (positions low a (List.ofFn q.1)) (List.ofFn q.2)
        let g := {read s with weight := more.fn}
        (Vector.ofFn (fun i => more.fn i.val), queryAt a t q, g.message)) (state, tree, queries)
    let msg ← receive (Said E) message
    let next ← addWeight (b.cols+b.lanes) (state, aux, batch)
    return (next, answers, msg)

def reduce (a b : Level) :
    (State (a.cols+a.lanes) × Tree a × Salts b × Draws a b) ⟶
    (State (b.cols+b.lanes) × Tree b × Answers a × Packet a b) :=
  named "level" <|
  program (state, tree, salt, rounds, firstPoint, secondPoint, queries) do
    let (folded, messages) ← lanes a true (state, rounds)
    let (fresh, nextTree, cap) ← atParty prover (named "commitLevel" (compute
      (A := State a.cols × Salts b) fun (s,t) =>
        let f := (read s).split.tabled
        (save (b.cols+b.lanes) f,commit b f.table t))) (folded, salt)
    let root ← receive (Cap b) cap
    let (s, x) ← observe b (fresh, firstPoint)
    let (u, y) ← observe b (s, secondPoint)
    let (next, answers, msg) ← consistency a b (u, tree, queries)
    return (next, nextTree, answers, messages, root, x, y, msg)
end Constructions.Flock.Plain.PCS
