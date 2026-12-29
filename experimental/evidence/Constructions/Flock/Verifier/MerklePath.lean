import evidence.Constructions.Flock.Verifier.Variant

/-! A Merkle path as a Core loop: the carry is the digest so far and the
    index, each round reads one sibling, and a conditional on the index's
    last bit picks the side. The node hash stays a pure function: it is
    SHA-512 of two digests, two compressions. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open Verity.Local

variable (v : Variant) (ms : MerkleScheme)

inductive Climb where
  | digest | index
  deriving DecidableEq

inductive LevelWire where
  | digest | index | siblings | sibling | even
  deriving DecidableEq

def nodeFlow (l r : LevelWire) : Flow (Kind.type v) LevelWire Unit :=
  Flow.bind .digest (.binary "node" .bytes .bytes .bytes fun (l r : ByteArray) => pure (ms.node l r)) #v[l,r] <|
  .ret fun _ => .digest

/-- One level: the node of the digest and sibling `at`, on the side the
    index says, and the index of the level above. -/
def levelFlow (at_ : Nat) : Flow (Kind.type v) LevelWire Climb :=
  Flow.bind .sibling (.unary "sibling" .files .bytes fun (siblings : Array ByteArray) => pure siblings[at_]!) #v[.siblings] <|
  Flow.bind .even (.unary "even" .index .bit fun (i : Nat) => pure (decide (i % 2 = 0))) #v[.index] <|
  Flow.choose .digest .even (nodeFlow v ms .digest .sibling) (nodeFlow v ms .sibling .digest) <|
  Flow.bind .index (.unary "half" .index .index fun (i : Nat) => pure (i / 2)) #v[.index] <|
  .ret fun | .digest => .digest | .index => .index

def climbing (s : ByteArray × Nat) : Climb → Val (Kind.type v)
  | .digest => ⟨.bytes,s.1⟩
  | .index => ⟨.index,s.2⟩

/-- One level of the climb. -/
def climbStep (sibling : ByteArray) (s : ByteArray × Nat) : ByteArray × Nat :=
  (if s.2 % 2 = 0 then ms.node s.1 sibling else ms.node sibling s.1,s.2 / 2)

theorem level_eval (at_ : Nat) (s : ByteArray × Nat) (siblings : Array ByteArray) (x : LevelWire → Val (Kind.type v))
    (hd : x .digest = ⟨.bytes,s.1⟩) (hi : x .index = ⟨.index,s.2⟩) (hs : x .siblings = ⟨.files,siblings⟩) :
    Flow.eval (truth v) (levelFlow v ms at_) x = .ok (climbing v (climbStep ms siblings[at_]! s)) := by
  evaluate [levelFlow,hd,hi,hs]
  rw [Flow.eval_choose _ _ _ _ _ _ _ (decide (s.2 % 2 = 0)) rfl]
  by_cases h : s.2 % 2 = 0 <;>
  · simp only [h,decide_true,decide_false,Bool.false_eq_true]
    evaluate [nodeFlow,hd,hi]
    refine congrArg Except.ok ?_
    funext w
    cases w <;> simp [climbing,climbStep,h]

/-- Both arms of the conditional are listed. An evaluation runs one. -/
theorem level_names (at_ : Nat) : Flow.names (levelFlow v ms at_) = ["sibling","even","node","node","half"] := by
  simp [Flow.names,levelFlow,nodeFlow,Flow.bind,Flow.choose,Dataflow.actions_action,Dataflow.actions_cond,Dataflow.actions_ret,Dataflow.actions_rewire,
    Dataflow.actions_comp,Step.unary,Step.binary]

theorem climb_steps (siblings : Nat → ByteArray) (n k : Nat) (s : ByteArray × Nat) :
    ∃ i, (List.range' k n).foldlM (fun s i => (Except.ok (climbStep ms (siblings i) s) : V _)) s =
      .ok (climb ms s.1 s.2 ((List.range' k n).map siblings),i) := by
  induction n generalizing k s with
  | zero => exact ⟨s.2,rfl⟩
  | succ n ih =>
    simp only [List.range'_succ,List.foldlM_cons,List.map_cons,climb,ok_bind]
    exact ih (k+1) _

/-- The wires of one opening: a query's of a Merkle check, or a column's of
    the inner proof. -/
inductive QueryWire where
  | cap | positions | rows | siblings | salts | position | row | salt | digest | entry | unit
  | inner | coin | pair
  deriving DecidableEq

def pathReads : LevelWire → Climb ⊕ QueryWire
  | .digest => .inl .digest
  | .index => .inl .index
  | _ => .inr .siblings

/-- The climb starts at the leaf and the query's position. -/
def pathCarry : Climb → QueryWire
  | .digest => .digest
  | .index => .position

def pathLeaves : QueryWire → Option Climb
  | .digest => some .digest
  | _ => none

/-- Climb w levels from the leaf on the digest wire. The path starts at
    place `first` of the siblings. -/
def pathFlow {O : Type} (w first : Nat) (rest : Flow (Kind.type v) QueryWire O) : Flow (Kind.type v) QueryWire O :=
  Flow.rounds (n := w) (fun i => levelFlow v ms (first+i.val)) pathReads pathCarry pathLeaves rest

theorem path_eval {O : Type} (w first : Nat) (rest : Flow (Kind.type v) QueryWire O) (x : QueryWire → Val (Kind.type v))
    (leaf : ByteArray) (position : Nat) (siblings : Array ByteArray) (hd : x .digest = ⟨.bytes,leaf⟩)
    (hp : x .position = ⟨.index,position⟩) (hs : x .siblings = ⟨.files,siblings⟩) :
    Flow.eval (truth v) (pathFlow v ms w first rest) x =
      Flow.eval (truth v) rest (bound x .digest
        ⟨.bytes,climb ms leaf position ((List.range' 0 w).map fun i => siblings[first+i]!)⟩) := by
  unfold pathFlow
  rw [Flow.eval_rounds (truth v) (climbing v) (fun i s => .ok (climbStep ms siblings[first+i]! s)) _ _ _ _ _ _
    (leaf,position) (by funext w; cases w; exact hd; exact hp)
    (fun i s => by exact level_eval v ms _ s siblings _ rfl rfl hs)]
  obtain ⟨last,run⟩ := climb_steps ms (fun i => siblings[first+i]!) w 0 (leaf,position)
  rw [steps,run,ok_bind]
  congr 1
  funext i
  cases i <;> rfl

end Verity.Flock.Argument.Verifier
