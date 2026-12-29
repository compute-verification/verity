import evidence.Constructions.Flock.Prover.Kinds
import evidence.Constructions.Flows.Loops
import evidence.Constructions.Flock.Verifier.MerkleCheck

/-! The honest prover's commitment as Core dataflows: the codeword of a
    table, its Merkle tree, and the openings of positions. The tree's rounds
    are the verifier's climb from the other side. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Prover
open _root_.Flock
open Verity.Local
export FlockComplete (xhats encodeRows)

variable {C : Type}

/-- The prover's graphs have no conditional. -/
def truth : Val (Kind.type C) → Option Bool := fun _ => none

section Lists
/-- Pushing n values in order is tabulating them. -/
theorem pushes {α : Type} (f : Nat → α) (n : Nat) (a : Array α) :
    (List.range' 0 n).foldl (fun a i => a.push (f i)) a = a ++ (Array.range n).map f := by
  apply Array.ext'
  have h : ∀ (l : List Nat) (a : Array α), (l.foldl (fun a i => a.push (f i)) a).toList = a.toList ++ l.map f := by
    intro l
    induction l with
    | nil => simp
    | cons i l ih => intro a; rw [List.foldl_cons,ih]; simp
  rw [h]
  simp [List.range_eq_range']

theorem tabulated {α : Type} [Inhabited α] (f : Nat → α) {n i : Nat} (h : i < n) : ((Array.range n).map f)[i]! = f i := by
  rw [getElem!_pos _ i (by simpa using h)]
  simp
end Lists

section Codeword
/-- Row q of a table's codeword: each lane is a column of the table. -/
def codeRow (lv : Level) (sv g : Array F128) (q : Nat) : Array F128 :=
  let xh := xhats sv q lv.cols
  (Array.range (2 ^ lv.lanes)).map fun l => sumF (2 ^ lv.cols) fun c => g[c * 2 ^ lv.lanes + l]! * xh[c]!

inductive CodeWire where
  | table | normalisers | row | rows
  deriving DecidableEq

/-- A level's codeword, a row for each position, from what a row is on the
    normalisers and the table. -/
def codeFlow (lv : Level) (row : Array F128 → Array F128 → Nat → Array F128) : Flow (Kind.type C) CodeWire Unit :=
  Flow.bind .normalisers (.const "normalisers" .elements (pure (svTable (lv.cols + 1)))) #v[] <|
  Flow.bind .rows (.const "no rows" .rows (pure #[])) #v[] <|
  Flow.fold (n := 2 ^ lv.d) .rows (fun q =>
    Flow.bind .row (.binary "codeword row" .elements .elements .elements fun (sv g : Array F128) =>
      pure (row sv g q.val)) #v[.normalisers,.table] <|
    Flow.bind .rows (.binary "add row" .rows .elements .rows fun (rows : Array (Array F128)) (row : Array F128) =>
      pure (rows.push row)) #v[.rows,.row] <|
    .ret fun _ => .rows) <|
  .ret fun _ => .rows

/-- The rows of a level's codeword. -/
def rowsOf (lv : Level) (row : Array F128 → Array F128 → Nat → Array F128) (g : Array F128) : Array (Array F128) :=
  (Array.range (2 ^ lv.d)).map (row (svTable (lv.cols + 1)) g)

theorem code_eval (lv : Level) (row : Array F128 → Array F128 → Nat → Array F128) (g : Array F128) (x : CodeWire → Val (Kind.type C)) (hg : x .table = ⟨.elements,g⟩) :
    Flow.eval truth (codeFlow lv row) x = .ok fun _ => ⟨.rows,rowsOf lv row g⟩ := by
  evaluate [codeFlow]
  rw [Flow.eval_fold truth CodeWire.rows .rows (fun q rows => pure (rows.push (row (svTable (lv.cols + 1)) g q)))
    _ _ _ #[] (by rfl) (fun q rows => by evaluate [hg]; rfl),steps_pure,pushes]
  evaluate []
  simp [rowsOf]
end Codeword

variable (ms : MerkleScheme)

section Tree
/-- The leaf of each row under its salt. -/
def leafLayer (n : Nat) (rows : Array (Array F128)) (salts : Array ByteArray) : Array ByteArray :=
  (Array.range n).map fun q => ms.leaf rows[q]! salts[q]!

/-- The n nodes above a layer. -/
def above (n : Nat) (layer : Array ByteArray) : Array ByteArray :=
  (Array.range n).map fun i => ms.node layer[2 * i]! layer[2 * i + 1]!

/-- Layer h of the tree over 2^d leaves. -/
def layerAt (d : Nat) (bottom : Array ByteArray) : Nat → Array ByteArray
  | 0 => bottom
  | h + 1 => above ms (2 ^ (d - h - 1)) (layerAt d bottom h)

/-- The layers from the leaves to height w. -/
def layersTo (d : Nat) (bottom : Array ByteArray) (w : Nat) : Array (Array ByteArray) :=
  (Array.range (w + 1)).map (layerAt ms d bottom)

/-- The tree of a codeword, down from a cap of depth c. -/
def committed (c d : Nat) (rows : Array (Array F128)) (salts : Array ByteArray) : Commit :=
  let bottom := leafLayer ms (2 ^ d) rows salts
  ⟨rows,salts,layersTo ms d bottom (d - c),layerAt ms d bottom (d - c)⟩

inductive TreeWire where
  | rows | salts | row | salt | digest | layer | layers | next | left | right
  deriving DecidableEq

/-- What a round of the tree passes up. -/
inductive Grown where
  | layers | layer
  deriving DecidableEq

/-- Leaf q. -/
def leafFlow (q : Nat) : Flow (Kind.type C) TreeWire Unit :=
  Flow.bind .row (.unary "row" .rows .elements fun (rows : Array (Array F128)) => pure rows[q]!) #v[.rows] <|
  Flow.bind .salt (.unary "salt" .files .bytes fun (salts : Array ByteArray) => pure salts[q]!) #v[.salts] <|
  Flow.bind .digest (.binary "leaf" .elements .bytes .bytes fun (row : Array F128) (salt : ByteArray) =>
    pure (ms.leaf row salt)) #v[.row,.salt] <|
  Flow.bind .layer (.binary "add digest" .files .bytes .files fun (layer : Array ByteArray) (digest : ByteArray) =>
    pure (layer.push digest)) #v[.layer,.digest] <|
  .ret fun _ => .layer

/-- Node i of the next layer. -/
def nodeFlow (i : Nat) : Flow (Kind.type C) TreeWire Unit :=
  Flow.bind .left (.unary "left" .files .bytes fun (layer : Array ByteArray) => pure layer[2 * i]!) #v[.layer] <|
  Flow.bind .right (.unary "right" .files .bytes fun (layer : Array ByteArray) => pure layer[2 * i + 1]!) #v[.layer] <|
  Flow.bind .digest (.binary "node" .bytes .bytes .bytes fun (l r : ByteArray) => pure (ms.node l r)) #v[.left,.right] <|
  Flow.bind .next (.binary "add digest" .files .bytes .files fun (layer : Array ByteArray) (digest : ByteArray) =>
    pure (layer.push digest)) #v[.next,.digest] <|
  .ret fun _ => .next

/-- One layer of n nodes. -/
def layerFlow (n : Nat) : Flow (Kind.type C) TreeWire Grown :=
  Flow.bind .next (.const "no nodes" .files (pure #[])) #v[] <|
  Flow.fold (n := n) .next (fun i => nodeFlow ms i.val) <|
  Flow.bind .layers (.binary "add layer" .layers .files .layers fun (layers : Array (Array ByteArray)) (next : Array ByteArray) =>
    pure (layers.push next)) #v[.layers,.next] <|
  .ret fun | .layers => .layers | .layer => .next

def layerCarry : Grown → TreeWire
  | .layers => .layers
  | .layer => .layer

def layerLeaves : TreeWire → Option Grown
  | .layers => some .layers
  | .layer => some .layer
  | _ => none

def grown (s : Array (Array ByteArray) × Array ByteArray) : Grown → Val (Kind.type C)
  | .layers => ⟨.layers,s.1⟩
  | .layer => ⟨.files,s.2⟩

/-- The tree over 2^d rows, down from a cap of depth c: the leaves as one
    counted loop, then a round for each layer. -/
def treeFlow (c d : Nat) : Flow (Kind.type C) TreeWire Unit :=
  Flow.bind .layer (.const "no leaves" .files (pure #[])) #v[] <|
  Flow.fold (n := 2 ^ d) .layer (fun q => leafFlow ms q.val) <|
  Flow.bind .layers (.unary "leaf layer" .files .layers fun (layer : Array ByteArray) => pure #[layer]) #v[.layer] <|
  Flow.rounds (n := d - c) (fun h => layerFlow ms (2 ^ (d - h.val - 1))) (fed layerLeaves) layerCarry layerLeaves <|
  Flow.bind .rows (.quaternary "committed" .rows .files .layers .files .committed
    fun (rows : Array (Array F128)) (salts : Array ByteArray) (layers : Array (Array ByteArray)) (cap : Array ByteArray) =>
      pure (⟨rows,salts,layers,cap⟩ : Commit)) #v[.rows,.salts,.layers,.layer] <|
  .ret fun _ => .rows

theorem layer_eval (n : Nat) (s : Array (Array ByteArray) × Array ByteArray) (x : TreeWire → Val (Kind.type C)) :
    Flow.eval truth (layerFlow ms n) (Sum.elim (grown s) x ∘ fed layerLeaves) =
      .ok (grown (s.1.push (above ms n s.2),above ms n s.2)) := by
  evaluate [layerFlow]
  rw [Flow.eval_fold truth TreeWire.next .files (fun i next => pure (next.push (ms.node s.2[2 * i]! s.2[2 * i + 1]!)))
    _ _ _ #[] (by rfl) (fun i next => by evaluate [nodeFlow,fed,layerLeaves,grown,Sum.elim_inl]; rfl),steps_pure,pushes]
  evaluate [fed,layerLeaves,grown,Sum.elim_inl]
  refine congrArg Except.ok ?_
  funext w
  cases w <;> simp [grown,above]

/-- The layers' rounds, from height k. -/
theorem layers_run (d : Nat) (bottom : Array ByteArray) (w : Nat) :
    (List.range' 0 w).foldl (fun s h => (s.1.push (above ms (2 ^ (d - h - 1)) s.2),above ms (2 ^ (d - h - 1)) s.2))
      (#[bottom],bottom) = (layersTo ms d bottom w,layerAt ms d bottom w) := by
  induction w with
  | zero => simp [layersTo,show Array.range 1 = #[0] from rfl,layerAt]
  | succ w ih =>
    rw [List.range'_concat,List.foldl_append,ih]
    simp [layersTo,layerAt,Array.range_succ (n := w + 1)]

theorem tree_eval (c d : Nat) (rows : Array (Array F128)) (salts : Array ByteArray) (x : TreeWire → Val (Kind.type C))
    (hr : x .rows = ⟨.rows,rows⟩) (hs : x .salts = ⟨.files,salts⟩) :
    Flow.eval truth (treeFlow ms c d) x = .ok fun _ => ⟨.committed,committed ms c d rows salts⟩ := by
  evaluate [treeFlow]
  rw [Flow.eval_fold truth TreeWire.layer .files (fun q layer => pure (layer.push (ms.leaf rows[q]! salts[q]!)))
    _ _ _ #[] (by rfl) (fun q layer => by evaluate [leafFlow,hr,hs]; rfl),steps_pure,pushes]
  evaluate []
  rw [Flow.eval_rounds truth grown
    (fun h s => .ok (s.1.push (above ms (2 ^ (d - h - 1)) s.2),above ms (2 ^ (d - h - 1)) s.2)) _ _ _ _ _ _
    (#[leafLayer ms (2 ^ d) rows salts],leafLayer ms (2 ^ d) rows salts) (by funext w; cases w <;> simp [bound,layerCarry,grown,leafLayer])
    (fun h s => by exact layer_eval ms _ s _)]
  refine (congrArg (· >>= _) (steps_pure (m := V) _ _ _)).trans ?_
  rw [layers_run]
  evaluate [layerLeaves,grown,hr,hs]
  rfl
end Tree

section Path
inductive PathWire where
  | committed | positions | position | index | siblings | sibling | rows | salts | opened
  deriving DecidableEq

/-- What a round of the path passes up. -/
inductive Walked where
  | siblings | index
  deriving DecidableEq

/-- One level of the path: the digest beside the climb's, and the index of
    the level above. -/
def siblingFlow (h : Nat) : Flow (Kind.type C) PathWire Walked :=
  Flow.bind .sibling (.binary "sibling" .committed .index .bytes fun (cm : Commit) (i : Nat) =>
    pure (cm.layers[h]!)[i ^^^ 1]!) #v[.committed,.index] <|
  Flow.bind .siblings (.binary "add sibling" .files .bytes .files fun (all : Array ByteArray) (one : ByteArray) =>
    pure (all.push one)) #v[.siblings,.sibling] <|
  Flow.bind .index (.unary "half" .index .index fun (i : Nat) => pure (i / 2)) #v[.index] <|
  .ret fun | .siblings => .siblings | .index => .index

def pathCarry : Walked → PathWire
  | .siblings => .siblings
  | .index => .position

def pathLeaves : PathWire → Option Walked
  | .siblings => some .siblings
  | .index => some .index
  | _ => none

/-- Add the w siblings of the position's path. -/
def pathP {O : Type} (w : Nat) (rest : Flow (Kind.type C) PathWire O) : Flow (Kind.type C) PathWire O :=
  Flow.rounds (n := w) (fun h => siblingFlow h.val) (fed pathLeaves) pathCarry pathLeaves rest

/-- The digest beside position p's climb at height h. -/
def siblingAt (layers : Array (Array ByteArray)) (p h : Nat) : ByteArray := (layers[h]!)[(p >>> h) ^^^ 1]!

def walked (s : Array ByteArray × Nat) : Walked → Val (Kind.type C)
  | .siblings => ⟨.files,s.1⟩
  | .index => ⟨.index,s.2⟩

theorem walk_run (layers : Array (Array ByteArray)) (p w : Nat) (all : Array ByteArray) :
    (List.range' 0 w).foldl (fun (s : Array ByteArray × Nat) h => (s.1.push (layers[h]!)[s.2 ^^^ 1]!,s.2 / 2)) (all,p) =
      (all ++ (Array.range w).map (siblingAt layers p),p >>> w) := by
  induction w with
  | zero => simp
  | succ w ih =>
    rw [List.range'_concat,List.foldl_append,ih]
    simp [siblingAt,Array.range_succ,Nat.shiftRight_succ]

theorem pathP_eval {O : Type} (w : Nat) (rest : Flow (Kind.type C) PathWire O) (x : PathWire → Val (Kind.type C))
    (cm : Commit) (p : Nat) (all : Array ByteArray) (hc : x .committed = ⟨.committed,cm⟩)
    (hp : x .position = ⟨.index,p⟩) (hs : x .siblings = ⟨.files,all⟩) :
    Flow.eval truth (pathP w rest) x =
      Flow.eval truth rest (bound (bound x .siblings ⟨.files,all ++ (Array.range w).map (siblingAt cm.layers p)⟩)
        .index ⟨.index,p >>> w⟩) := by
  unfold pathP
  rw [Flow.eval_rounds truth walked (fun h s => pure (s.1.push (cm.layers[h]!)[s.2 ^^^ 1]!,s.2 / 2)) _ _ _ _ _ _ (all,p)
    (by funext w; cases w; exact hs; exact hp) (fun h s => by
      evaluate [siblingFlow,fed,pathLeaves,walked,Sum.elim_inl,Sum.elim_inr,hc]
      refine congrArg Except.ok ?_
      funext w
      cases w <;> rfl),steps_pure,walk_run,pure_bind]
  congr 1
  funext i
  cases i <;> rfl

/-- What the openings add for one query. -/
inductive Answered where
  | rows | siblings | salts
  deriving DecidableEq

/-- Query j: its row, its path's w siblings, and its salt. -/
def answerFlow (w j : Nat) : Flow (Kind.type C) PathWire Answered :=
  Flow.bind .position (.unary "position" .indices .index fun (ps : Array Nat) => pure ps[j]!) #v[.positions] <|
  Flow.bind .rows (.ternary "add row" .rows .committed .index .rows
    fun (rows : Array (Array F128)) (cm : Commit) (p : Nat) => pure (rows.push cm.rows[p]!))
    #v[.rows,.committed,.position] <|
  Flow.bind .salts (.ternary "add salt" .files .committed .index .files
    fun (salts : Array ByteArray) (cm : Commit) (p : Nat) =>
      pure (if ms.saltBytes = 0 then salts else salts.push cm.salts[p]!)) #v[.salts,.committed,.position] <|
  pathP w <|
  .ret fun | .rows => .rows | .siblings => .siblings | .salts => .salts

def answerCarry : Answered → PathWire
  | .rows => .rows
  | .siblings => .siblings
  | .salts => .salts

def answerLeaves : PathWire → Option Answered
  | .rows => some .rows
  | .siblings => some .siblings
  | .salts => some .salts
  | _ => none

/-- The openings of n positions, each of w siblings. -/
def openFlow (w n : Nat) : Flow (Kind.type C) PathWire Unit :=
  Flow.bind .rows (.const "no rows" .rows (pure #[])) #v[] <|
  Flow.bind .siblings (.const "no siblings" .files (pure #[])) #v[] <|
  Flow.bind .salts (.const "no salts" .files (pure #[])) #v[] <|
  Flow.rounds (n := n) (fun j => answerFlow ms w j.val) (fed answerLeaves) answerCarry answerLeaves <|
  Flow.bind .opened (.ternary "opened" .rows .files .files .openings
    fun (rows : Array (Array F128)) (siblings salts : Array ByteArray) => pure (⟨rows,siblings,salts⟩ : LevelProof))
    #v[.rows,.siblings,.salts] <|
  .ret fun _ => .opened

def answered (o : LevelProof) : Answered → Val (Kind.type C)
  | .rows => ⟨.rows,o.rows⟩
  | .siblings => ⟨.files,o.siblings⟩
  | .salts => ⟨.files,o.salts⟩

/-- Query j added to the openings. -/
def answer (cm : Commit) (w : Nat) (positions : Array Nat) (j : Nat) (o : LevelProof) : LevelProof where
  rows := o.rows.push cm.rows[positions[j]!]!
  siblings := o.siblings ++ (Array.range w).map (siblingAt cm.layers positions[j]!)
  salts := if ms.saltBytes = 0 then o.salts else o.salts.push cm.salts[positions[j]!]!

/-- The openings of the first n positions. -/
def openings (cm : Commit) (w n : Nat) (positions : Array Nat) : LevelProof :=
  (List.range' 0 n).foldl (fun o j => answer ms cm w positions j o) ⟨#[],#[],#[]⟩

theorem open_eval (w n : Nat) (cm : Commit) (positions : Array Nat) (x : PathWire → Val (Kind.type C))
    (hc : x .committed = ⟨.committed,cm⟩) (hp : x .positions = ⟨.indices,positions⟩) :
    Flow.eval truth (openFlow ms w n) x = .ok fun _ => ⟨.openings,openings ms cm w n positions⟩ := by
  evaluate [openFlow]
  rw [Flow.eval_rounds truth answered (fun j o => pure (answer ms cm w positions j o)) _ _ _ _ _ _ ⟨#[],#[],#[]⟩
    (by funext w; cases w <;> rfl) (fun j o => by
      evaluate [answerFlow,fed,answerLeaves,answered,Sum.elim_inl,Sum.elim_inr,hc,hp]
      rw [pathP_eval w _ _ cm positions[j.val]! o.siblings (by simp [bound,hc]) (by rfl) (by rfl)]
      evaluate []
      refine congrArg Except.ok ?_
      funext w
      cases w <;> rfl),steps_pure]
  evaluate [answerLeaves,answered]
  rfl
end Path

end Verity.Flock.Argument.Prover
