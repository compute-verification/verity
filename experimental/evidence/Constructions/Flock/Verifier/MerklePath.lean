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
  simp [Flow.names,levelFlow,nodeFlow,Flow.bind,Flow.choose,Dataflow.operations,Dataflow.operations_rewire,
    operations_pipe,Step.unary,Step.binary]

theorem climb_steps (siblings : Nat → ByteArray) (n k : Nat) (s : ByteArray × Nat) :
    ∃ i, (List.range' k n).foldlM (fun s i => (Except.ok (climbStep ms (siblings i) s) : V _)) s =
      .ok (climb ms s.1 s.2 ((List.range' k n).map siblings),i) := by
  induction n generalizing k s with
  | zero => exact ⟨s.2,rfl⟩
  | succ n ih =>
    simp only [List.range'_succ,List.foldlM_cons,List.map_cons,climb,ok_bind]
    exact ih (k+1) _

end Verity.Flock.Argument.Verifier
