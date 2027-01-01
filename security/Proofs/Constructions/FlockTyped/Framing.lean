module

public import security.Proofs.Transmission
public import Proofs.Constructions.FlockTyped.PrefixRead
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

theorem Checks.next {x : Format X} (h : x.Framing) : Checks (Replies.next x) [h.test] := by
  intro ms
  cases ms with
  | nil => rfl
  | cons m ms =>
    simp only [Replies.next, Frame.consume, h.correct _ m (Nat.le_refl _)]
    cases x.codec.decode m <;> rfl

theorem Checks.map {r : Replies X} (h : Checks r a) (pack : X → Y) :
    Checks (do Pure.pure (pack (← r))) a := by
  rw [← List.append_nil a]
  exact h.bind fun _ => .pure _

theorem Checks.pair {r : Replies X} {s : Replies Y} (h : Checks r a) (k : Checks s b) :
    Checks (do Pure.pure (← r,← s)) (a ++ b) :=
  h.bind fun x => k.map (Prod.mk x)

theorem Checks.vector {r : Replies X} (h : Checks r a) (n : Nat) :
    Checks (vectorM r n) (List.replicate n a).flatten := by
  induction n with
  | zero => exact .pure _
  | succ n ih =>
    rw [List.replicate_succ,List.flatten_cons,vectorM]
    exact h.bind fun x => ih.map (prepend x)

theorem Checks.indexed {r : X → Replies Y} {tests : X → List Frame.Check}
    (h : ∀ i, Checks (r i) (tests i)) (xs : List X) :
    Checks (xs.mapM r) (xs.flatMap tests) := by
  induction xs with
  | nil => exact .pure _
  | cons i xs ih =>
    rw [List.flatMap_cons,List.mapM_cons]
    exact (h i).bind fun y => ih.map (List.cons y)

end Replies

/-- The circuit and the format reader agree even if transmission stops
inside a value. The sender can choose arbitrary bits. -/
theorem Format.Framing.receive_eq {L R : Type} {f : Format R} (reader : f.Framing)
    (peer : L) (limit : Nat) :
    Frame.receiveChecked peer limit reader.test =
      Endpoint.receiveUntil peer (fun m => decide ((f.read m).map Prod.snd = some [])) limit [] := by
  apply Endpoint.receiveUntil_eq
  intro m fit
  rw [Frame.runCheck_eq, reader.correct _ _ (by simpa using fit)]
  exact Format.Suffix.decode (f := f) (fun _ => rfl) m

/-- The circuit stops at the end of every accepted frame, including
noncanonical inputs. No assumption about the following frame is needed. -/
theorem Format.Framing.follows {L R : Type} [DecidableEq L] {f : Format R}
    (reader : f.Framing) (stable : Format.Stable f.read) {l s : L} (ne : l ≠ s)
    {limit : Nat} {m : Message} (fit : m.length ≤ limit) {x : R} (ok : f.read m = some (x,[])) :
    Endpoint.Follows l (Frame.receiveChecked s limit reader.test)
      (m.map fun b => ⟨s,l,b⟩) (some m) := by
  rw [reader.receive_eq]
  apply Endpoint.follows_receiveUntil ne _ _ _ fit
  intro i le
  rw [decide_eq_true_eq]
  refine Endpoint.first_complete (read := fun p => (f.read p).map Prod.snd) ?_ (by simp [ok]) i le
  intro p h tail
  obtain ⟨⟨y,t⟩,hy,e⟩ := Option.map_eq_some_iff.mp h
  change t = [] at e
  subst t
  exact congrArg (Option.map Prod.snd) (stable _ _ _ hy tail)

/-- Expand a typed execution using the format's own circuit. Only
incoming values on this execution must fit and decode correctly. -/
theorem Format.Framing.transmit {L R A : Type} [DecidableEq L] {f : Format R}
    (reader : f.Framing) (stable : Format.Stable f.read) {l : L} {limit : Nat}
    {p : Endpoint L R A} {t : List (Endpoint.Delivery L R)} {a : A} (run : Endpoint.Follows l p t a)
    (valid : ∀ s x, (⟨s,l,x⟩ : Endpoint.Delivery L R) ∈ t →
      (f.write x).length ≤ limit ∧ f.read (f.write x) = some (x,[])) :
    Endpoint.Follows l (p.transmit f.write fun s =>
      Frame.receiveChecked s limit reader.test >>= fun m => .done (m.bind f.codec.decode))
      (t.flatMap (Endpoint.Delivery.expand f.write)) (some a) := by
  apply run.transmit_of_mem
  intro s x ne mem
  obtain ⟨fit,ok⟩ := valid s x mem
  apply (reader.follows stable ne fit ok).map
  simp [Format.codec,ok]

namespace Format
variable {X Y I : Type} {f : Format X Message} {g : Format Y Message}

/-- Derive the circuits for the frames of a message format from the
individual value codecs. The list is fixed before reading any input. -/
class Framed (f : Format X Message) where
  tests : List Frame.Check
  correct : Replies.Checks f.parse tests

namespace Framed

scoped instance one {x : Format X} [h : x.Framing] : Framed x.frame where
  tests := [h.test]
  correct := .next h

scoped instance pair [x : Framed f] [y : Framed g] : Framed (f.pair g) where
  tests := x.tests ++ y.tests
  correct := by rw [parse_pair]; exact x.correct.pair y.correct

scoped instance map {pack : X → Y} {back : Y → X} [x : Framed f] :
    Framed (f.map pack back) where
  tests := x.tests
  correct := by rw [parse_map]; exact x.correct.map pack

scoped instance many {x : Format X} {n : Nat} [h : x.Framing] : Framed (x.frames n) where
  tests := (List.replicate n [h.test]).flatten
  correct := (Replies.Checks.next h).vector n

scoped instance indexed {xs : List I} {F : I → Format X Message} [x : ∀ i, Framed (F i)] :
    Framed (Format.indexed xs F) where
  tests := xs.flatMap fun i => (x i).tests
  correct := Replies.Checks.indexed (fun i => (x i).correct) xs
end Framed
end Format

end Constructions.FlockTyped
