import evidence.Constructions.Flock.Verifier.Steps

/-! The two proof files as a map over their two frames. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open Verity.Local

variable (v : Variant) (s : Setting)

inductive FrameWire where
  | bytes | unit | frame | proof | proof0 | proof1 | proofs
  deriving DecidableEq

def frameOf (r : Nat) (m : Array ByteArray) : ByteArray := m.getD (s.schedule.place 2 0 + r) .empty

def frameLength (m : Array ByteArray) : V Unit :=
  if 8*(frameOf s 0 m).size = 8*s.schedule.bound ∧ 8*(frameOf s 1 m).size = 8*s.schedule.bound then pure ()
  else throw "frame length"

/-- Repetition r's proof, from a frame of the setting's length. -/
def readFrame (r : Nat) (b : ByteArray) : V ByteArray :=
  if h : 8*b.size = 8*s.schedule.bound then
    Verity.Flock.decodeProof s.schedule.bound s.profile.files.tags.table r (bitsOfBytes b ∘ Fin.cast h.symm)
  else throw "frame length"

def frameFlow (r : Nat) : Flow (Kind.type v) FrameWire Unit :=
  Flow.bind .frame (.unary "frame" .files .bytes fun (m : Array ByteArray) => pure (frameOf s r m)) #v[.bytes] <|
  Flow.bind .proof (.unary "proof file" .bytes .bytes (readFrame s r)) #v[.frame] <|
  .ret fun _ => .proof

/-- A body of a loop with no carry: it reads its own inputs alone. -/
def item {X Y : Type} (p : Flow (Kind.type v) X Y) : Flow (Kind.type v) (Empty ⊕ X) (Empty ⊕ Y) :=
  (Dataflow.ret (Sum.elim Empty.elim id)).comp (p.rewire Sum.inr)

theorem item_eval {X Y : Type} (truth : Val (Kind.type v) → Option Bool) (p : Flow (Kind.type v) X Y)
    (y : Empty ⊕ X → Val (Kind.type v)) :
    Flow.eval truth (item v p) y =
      Flow.eval truth p (y ∘ Sum.inr) >>= fun z => pure (z ∘ Sum.elim Empty.elim id) := by
  simp only [item,Flow.eval,Dataflow.foldActions_comp,Dataflow.foldActions_rewire]
  rfl

def frameReads : Dataflow.Batch Empty 2 FrameWire → FrameWire := Sum.elim Empty.elim Prod.snd

def frameLeaves : FrameWire → Option (Dataflow.Batch Empty 2 Unit)
  | .proof0 => some (.inr (0,()))
  | .proof1 => some (.inr (1,()))
  | _ => none

def framesFlow : Flow (Kind.type v) FrameWire Unit :=
  Flow.bind .unit (.unary "frame length" .files .unit (frameLength s)) #v[.bytes] <|
  Flow.loop (fun r : Fin 2 => item v (frameFlow v s r.val)) frameReads frameLeaves <|
  Flow.bind .proofs (.binary "proofs" .bytes .bytes .files fun (a b : ByteArray) => pure #[a,b]) #v[.proof0,.proof1] <|
  .ret fun _ => .proofs

theorem readFrames_eq (m : Array ByteArray) : readFrames s m = (do
    frameLength s m
    let a ← readFrame s 0 (frameOf s 0 m)
    let b ← readFrame s 1 (frameOf s 1 m)
    pure #[a,b]) := by
  unfold readFrames frameLength
  by_cases h : 8*(frameOf s 0 m).size = 8*s.schedule.bound ∧ 8*(frameOf s 1 m).size = 8*s.schedule.bound
  · refine (dite_eq_left h).trans ?_
    simp only [readFrame,h.1,h.2,and_self,↓reduceIte,↓reduceDIte,pure_bind]
    rfl
  · refine (dite_eq_right h).trans ?_
    simp only [h,↓reduceIte]
    rfl

theorem framesFlow_eval (truth : Val (Kind.type v) → Option Bool) (m : Array ByteArray)
    (x : FrameWire → Val (Kind.type v)) (hm : x .bytes = ⟨.files,m⟩) :
    Flow.eval truth (framesFlow v s) x =
      (fun p _ => (⟨.files,p⟩ : Val (Kind.type v))) <$> readFrames s m := by
  rw [readFrames_eq]
  evaluate [framesFlow,Flow.eval_loop,Dataflow.iterateM,item_eval,frameFlow,frameReads,frameLeaves,Sum.elim_inr,hm,
    Fin.val_zero,Fin.val_succ,Nat.zero_add,id]
  rfl

end Verity.Flock.Argument.Verifier
