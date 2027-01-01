module

public import constructions.FlockTyped.ReplyChecks
public import Proofs.Constructions.FlockTyped.OpeningFormat

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Circuit Rounds

namespace Replies
variable {X Y : Type} {a b : List Frame.Check}

/-- Checking ignores the value, but must leave exactly the same unread messages. -/
def Checks (r : Replies X) (ps : List Frame.Check) : Prop :=
  ∀ ms, (r ms).map Prod.snd = Frame.consume ps ms

theorem Checks.pure (x : X) : Checks (pure x) [] := fun _ => rfl

theorem Checks.bind {r : Replies X} {f : X → Replies Y} (h : Checks r a)
    (k : ∀ x, Checks (f x) b) : Checks (r >>= f) (a ++ b) := by
  intro ms
  rw [Frame.consume_append, ← h ms]
  simp only [Bind.bind, StateT.bind]
  cases r ms with
  | none => rfl
  | some z => exact k z.1 z.2

theorem Checks.all {r : Replies X} (h : Checks r a) (ms : List Message) :
    (r.all ms).isSome = decide (Frame.consume a ms = some []) := by
  rw [← h ms, Replies.all]
  cases r ms with
  | none => rfl
  | some z =>
    obtain ⟨_,t⟩ := z
    cases t <;> simp

end Replies

namespace Phase
variable {R C U V X : Type}

structure Checks (p : Phase R C) where
  tests : List Frame.Check
  correct : p.reply.Checks tests

namespace Checks
variable {p : Phase R C} {q : Phase U V}

def send {f : Format R} (test : Frame.Check)
    (ok : ∀ m : Message, (test m.length).run @BoolGate.eval id (Frame.delivered m.length m) 0 =
      (f.codec.decode m).isSome) : Checks (.send f) where
  tests := [test]
  correct := by
    intro ms
    cases ms with
    | nil => rfl
    | cons m ms =>
      simp only [reply, Replies.next, Frame.consume, ok]
      cases f.codec.decode m <;> rfl

def draw {n : Nat} {f : Format C} : Checks (.draw n f) := ⟨[], Replies.Checks.pure ()⟩

def append (x : Checks p) (y : Checks q) : Checks (.append p q) where
  tests := x.tests ++ y.tests
  correct := by
    rw [reply, ← List.append_nil y.tests]
    exact x.correct.bind fun _ => y.correct.bind fun _ => .pure _

def via {r : R → U} {s : U → R} {c : C → V} {d : V → C}
    {hr : ∀ a, s (r a) = a} {hc : ∀ a, d (c a) = a} (x : Checks p) :
    Checks (.via p r s c d hr hc) where
  tests := x.tests
  correct := by
    rw [reply, ← List.append_nil x.tests]
    exact x.correct.bind fun _ => .pure _

def each {n : Nat} (x : Checks p) : Checks (.each n p) where
  tests := (List.replicate n x.tests).flatten
  correct := by
    rw [reply]
    induction n with
    | zero => exact .pure _
    | succ n ih =>
      rw [List.replicate_succ, List.flatten_cons, vectorM]
      exact x.correct.bind fun _ => by
        rw [← List.append_nil (List.replicate n x.tests).flatten]
        exact ih.bind fun _ => .pure _

def list {xs : List X} {f : X → Phase R C} (x : ∀ i, Checks (f i)) :
    Checks (.list xs f) where
  tests := xs.flatMap fun i => (x i).tests
  correct := by
    rw [reply]
    induction xs with
    | nil => exact .pure _
    | cons i xs ih =>
      rw [List.flatMap_cons, List.mapM_cons]
      exact (x i).correct.bind fun _ => by
        rw [← List.append_nil (xs.flatMap fun j => (x j).tests)]
        exact ih.bind fun _ => .pure _

theorem valid_eq (x : Checks p) (ms : List Message) :
    Frame.validate x.tests ms = (p.reply.all ms).isSome := by
  rw [Frame.validate_eq, x.correct.all]

end Checks
end Phase
end Constructions.FlockTyped
