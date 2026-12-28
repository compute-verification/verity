import Flock.Merkle
import evidence.Constructions.Flock.Verifier.Flow

/-! A Merkle path check as a Core scan: the carry is the digest so far and
    the index, each item is one sibling, and a conditional on the index's
    last bit picks the side. The node hash stays a pure function: it is
    SHA-512 of two digests, two compressions. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier.MerklePath
open _root_.Flock
open Verity.Local Verity

inductive Kind where
  | digest | index | bit
  deriving DecidableEq

@[reducible] def Kind.type : Kind → Type
  | .digest => ByteArray
  | .index => Nat
  | .bit => Bool

inductive Carry where
  | digest | index
  deriving DecidableEq

def truth : Val Kind.type → Option Bool
  | ⟨.bit,b⟩ => some b
  | _ => none

variable (ms : MerkleScheme)

def node : Step Kind.type 2 := .binary "node" .digest .digest .digest fun l r => pure (ms.node l r)
def even : Step Kind.type 1 := .unary "even" .index .bit fun i => pure (decide (i % 2 = 0))
def half : Step Kind.type 1 := .unary "half" .index .index fun i => pure (i / 2)

/-- One level: the node of the digest and the sibling, on the side the
    index says, and the index of the level above. -/
def level : Flow Kind.type (Carry ⊕ Unit) (Carry ⊕ Empty) :=
  .apply even #v[.inl .index].get <|
  .cond (.inr ())
    (.apply (node ms) #v[.inl (.inl .digest),.inl (.inr ())].get (.ret fun _ => .inr ()))
    (.apply (node ms) #v[.inl (.inr ()),.inl (.inl .digest)].get (.ret fun _ => .inr ())) <|
  .apply half #v[.inl (.inl (.inl .index))].get <|
  .ret (Sum.elim (fun | .digest => .inl (.inr (0 : Fin 1)) | .index => .inr ()) Empty.elim)

/-- The path of n siblings, leaf side first. -/
def path (n : Nat) : Flow Kind.type (Dataflow.Batch Carry n Unit) (Dataflow.Batch Carry n Empty) :=
  (level ms).scan n

/-- Both arms of the conditional are listed. An evaluation runs one. -/
theorem level_names : Flow.names (level ms) = ["even","node","node","half"] := rfl

theorem level_eval (x : Carry ⊕ Unit → Val Kind.type) (acc sibling : ByteArray) (index : Nat)
    (ha : x (.inl .digest) = ⟨.digest,acc⟩) (hi : x (.inl .index) = ⟨.index,index⟩)
    (hs : x (.inr ()) = ⟨.digest,sibling⟩) :
    ∃ y, Flow.eval truth (level ms) x = .ok y ∧
      y (.inl .digest) = ⟨.digest,if index % 2 = 0 then ms.node acc sibling else ms.node sibling acc⟩ ∧
      y (.inl .index) = ⟨.index,index / 2⟩ := by
  by_cases h : index % 2 = 0 <;>
    simp [level,Flow.eval,Dataflow.foldM,node,even,half,Step.unary,Step.binary,ha,hi,hs,truth,h] <;>
    exact ⟨_,rfl,rfl,rfl⟩

/-- The scan's last digest is the deployed `climb` on the same siblings. -/
theorem path_eval (n : Nat) (x : Dataflow.Batch Carry n Unit → Val Kind.type) (leaf : ByteArray) (index : Nat)
    (siblings : Fin n → ByteArray) (ha : x (.inl .digest) = ⟨.digest,leaf⟩)
    (hi : x (.inl .index) = ⟨.index,index⟩) (hs : ∀ j, x (.inr (j,())) = ⟨.digest,siblings j⟩) :
    ∃ y, Flow.eval truth (path ms n) x = .ok y ∧
      y (.inl .digest) = ⟨.digest,climb ms leaf index (List.ofFn siblings)⟩ := by
  unfold path
  rw [Flow.eval,Dataflow.foldM_scan]
  induction n generalizing leaf index with
  | zero => exact ⟨_,rfl,by simpa [climb] using ha⟩
  | succ n ih =>
    obtain ⟨first,run,da,di⟩ := level_eval ms (Sum.elim (fun s => x (.inl s)) fun a => x (.inr (0,a)))
      leaf (siblings 0) index ha hi (hs 0)
    obtain ⟨tail,rest,out⟩ := ih (Sum.elim (fun s => first (.inl s)) fun (i,a) => x (.inr (i.succ,a)))
      _ _ (fun j => siblings j.succ) da di (fun j => hs j.succ)
    refine ⟨_,by simp only [Dataflow.iterateM]; rw [show Dataflow.foldM _ _ _ (level ms) _ = Except.ok first from run]; rw [ok_bind,rest]; rfl,?_⟩
    simpa [List.ofFn_succ,climb] using out

end Verity.Flock.Argument.Verifier.MerklePath
