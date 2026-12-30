module

public import constructions.Flock.Verifier.Steps

/-! The two proof files as a map over their two frames. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open Verity.Local

variable (v : Variant) (s : Setting)

inductive FrameWire where
  | bytes | unit | frame | proof | proof0 | proof1 | proofs
  deriving DecidableEq

def frameFlow (r : Nat) : Flow (Kind.type v) FrameWire Unit :=
  Flow.bind .frame (.unary "frame" .files .bytes fun (m : Array ByteArray) => pure (frameOf s r m)) #v[.bytes] <|
  Flow.bind .proof (.unary "proof file" .bytes .bytes (readFrame s r)) #v[.frame] <|
  .ret fun _ => .proof

def frameReads : Dataflow.Batch Empty 2 FrameWire → FrameWire := Sum.elim Empty.elim Prod.snd

def frameLeaves : FrameWire → Option (Dataflow.Batch Empty 2 Unit)
  | .proof0 => some (.inr (0,()))
  | .proof1 => some (.inr (1,()))
  | _ => none

def framesFlow : Flow (Kind.type v) FrameWire Unit :=
  Flow.bind .unit (.unary "frame length" .files .unit (frameLength s)) #v[.bytes] <|
  Flow.loop (fun r : Fin 2 => Flow.item (frameFlow v s r.val)) frameReads frameLeaves <|
  Flow.bind .proofs (.binary "proofs" .bytes .bytes .files fun (a b : ByteArray) => pure #[a,b]) #v[.proof0,.proof1] <|
  .ret fun _ => .proofs

theorem framesFlow_eval (truth : Val (Kind.type v) → Option Bool) (m : Array ByteArray)
    (x : FrameWire → Val (Kind.type v)) (hm : x .bytes = ⟨.files,m⟩) :
    Flow.eval truth (framesFlow v s) x =
      (fun p _ => (⟨.files,p⟩ : Val (Kind.type v))) <$> readFrames s m := by
  evaluate [framesFlow,readFrames,Flow.eval_loop,Dataflow.iterateM,Flow.eval_item,frameFlow,frameReads,frameLeaves,Sum.elim_inr,hm,
    Fin.val_zero,Fin.val_succ,Nat.zero_add,id]
  rfl

end Verity.Flock.Argument.Verifier
