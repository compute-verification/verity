module

public import constructions.FlockTyped.BitChannel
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

/-- Agreement up to the remaining input budget gives equality of endpoints,
including every interruption and every continuation after a received bit. -/
theorem receiveUntil_eq (f g : Message → Bool) (n : Nat) (xs : Message)
    (eq : ∀ m : Message, m.length ≤ xs.length + n → f m = g m) :
    receiveUntil f n xs = receiveUntil g n xs := by
  induction n generalizing xs with
  | zero => rw [receiveUntil, receiveUntil, eq xs (by omega)]
  | succ n ih =>
    rw [receiveUntil, receiveUntil, eq xs (by omega)]
    split
    · rfl
    congr 1
    funext b
    exact ih _ fun m hm => eq m (by simp only [List.length_append,List.length_cons,List.length_nil] at hm; omega)

/-- A circuit per reply, correct on complete messages and on every
interrupted reception. Structural instances assemble these proofs from
the formats at the leaves. -/
class Checks (p : Phase R C) where
  tests : List Frame.Check
  correct : p.reply.Checks tests
  frames : ∀ limit, tests.map (receiveChecked limit) = p.frames limit

namespace Checks
variable {p : Phase R C} {q : Phase U V}

@[implicit_reducible] def send {f : Format R} (test : Frame.Check)
    (ok : ∀ n (m : Message), m.length ≤ n → (test n).run @BoolGate.eval id (Frame.delivered n m) 0 =
      (f.codec.decode m).isSome) : Checks (.send f) where
  tests := [test]
  correct := by
    intro ms
    cases ms with
    | nil => rfl
    | cons m ms =>
      simp only [reply, Replies.next, Frame.consume, ok _ m (Nat.le_refl _)]
      cases f.codec.decode m <;> rfl
  frames := by
    intro limit
    simp only [Phase.frames, readers, List.map_cons, List.map_nil]
    congr 1
    apply receiveUntil_eq
    intro m fit
    rw [Frame.runCheck_eq, ok _ _ (by simpa using fit)]
    dsimp only [Format.codec]
    have eq : ∀ r : Option (R × Message), f.read m = r →
        (f.codec.decode m).isSome = decide ((f.read m).map Prod.snd = some []) := by
      intro r hr
      dsimp only [Format.codec]
      cases r with
      | none => simp [hr]
      | some z =>
        obtain ⟨x,t⟩ := z
        cases t <;> simp [hr]
    exact eq _ rfl

scoped instance draw {n : Nat} {f : Format C} : Checks (.draw n f) := ⟨[], Replies.Checks.pure (), fun _ => rfl⟩

scoped instance append [x : Checks p] [y : Checks q] : Checks (.append p q) where
  tests := x.tests ++ y.tests
  frames := by
    intro limit
    rw [List.map_append,x.frames,y.frames]
    simp only [Phase.frames,readers,List.map_append]
  correct := by
    rw [reply, ← List.append_nil y.tests]
    exact x.correct.bind fun _ => y.correct.bind fun _ => .pure _

scoped instance via {r : R → U} {s : U → R} {c : C → V} {d : V → C}
    {hr : ∀ a, s (r a) = a} {hc : ∀ a, d (c a) = a} [x : Checks p] :
    Checks (.via p r s c d hr hc) where
  tests := x.tests
  frames := x.frames
  correct := by
    rw [reply, ← List.append_nil x.tests]
    exact x.correct.bind fun _ => .pure _

scoped instance each {n : Nat} [x : Checks p] : Checks (.each n p) where
  tests := (List.replicate n x.tests).flatten
  frames := by
    intro limit
    have one := x.frames limit
    unfold Phase.frames at one ⊢
    rw [readers]
    induction n with
    | zero => rfl
    | succ n ih =>
      rw [List.replicate_succ,List.replicate_succ,List.flatten_cons,List.flatten_cons,
        List.map_append,List.map_append,one,ih]
  correct := by
    rw [reply]
    induction n with
    | zero => exact .pure _
    | succ n ih =>
      rw [List.replicate_succ, List.flatten_cons, vectorM]
      exact x.correct.bind fun _ => by
        rw [← List.append_nil (List.replicate n x.tests).flatten]
        exact ih.bind fun _ => .pure _

scoped instance list {xs : List X} {f : X → Phase R C} [x : ∀ i, Checks (f i)] :
    Checks (.list xs f) where
  tests := xs.flatMap fun i => (x i).tests
  frames := by
    intro limit
    rw [Phase.frames,readers,List.map_flatMap,List.map_flatMap]
    exact congrArg (fun g => xs.flatMap g) (funext fun i => (x i).frames limit)
  correct := by
    rw [reply]
    induction xs with
    | nil => exact .pure _
    | cons i xs ih =>
      rw [List.flatMap_cons, List.mapM_cons]
      exact (x i).correct.bind fun _ => by
        rw [← List.append_nil (xs.flatMap fun j => (x j).tests)]
        exact ih.bind fun _ => .pure _

/-- One checked phase fixes the order, the circuit for each reply and
the encoding of every challenge. The runtime receives only an endpoint. -/
def endpoint (x : Checks p) (limit : Nat) (c : C) : Endpoint Party Bool (Option (List Message)) :=
  requestBits p.turns (x.tests.map (receiveChecked limit)) (p.draws c)

/-- Equality before connecting any peer includes every interrupted run. -/
theorem endpoint_eq (x : Checks p) (limit : Nat) (c : C) :
    x.endpoint limit c = requestBits p.turns (p.frames limit) (p.draws c) := by
  rw [endpoint,x.frames]

theorem valid_eq (x : Checks p) (ms : List Message) :
    Frame.validate x.tests ms = (p.reply.all ms).isSome := by
  rw [Frame.validate_eq, x.correct.all]

end Checks
end Phase
end Constructions.FlockTyped
