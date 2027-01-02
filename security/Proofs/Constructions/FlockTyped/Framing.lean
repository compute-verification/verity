module

public import security.Proofs.Endpoint.Framing
public import Proofs.Constructions.FlockTyped.PrefixRead
public import Proofs.Constructions.FlockTyped.OpeningFormat

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Circuit Rounds

/-- Compare a finite exchange to one with enough room for every reply.
This bound depends on the replies and is only used inside proofs. -/
theorem Frame.exists_limit (k : Nat) (ms : List Message) :
    ∃ n ≥ k, ∀ m ∈ ms, m.length ≤ n := by
  let xs := k :: ms.map List.length
  exact ⟨xs.max (by simp [xs]),List.le_max_of_mem (List.mem_cons_self ..),fun m h =>
    List.le_max_of_mem (List.mem_cons_of_mem _ (List.mem_map_of_mem h))⟩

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

/-- The decision on a prefix depends only on the prefix, even if the
two buffers are compiled with different capacities. -/
theorem Framing.agree {x : Format X} (h : x.Framing) (k n : Nat) (m : Message)
    (hk : m.length ≤ k) (hn : m.length ≤ n) :
    Frame.runCheck (h.test k) (Frame.delivered k m) = Frame.runCheck (h.test n) (Frame.delivered n m) := by
  rw [Frame.runCheck_eq,Frame.runCheck_eq,h.correct k m hk,h.correct n m hn]

/-- Derive the circuits for the frames of a message format from the
individual value codecs. The list is fixed before reading any input. -/
class Framed (f : Format X Message) where
  tests : List Frame.Check
  correct : Replies.Checks f.parse tests
  agree : ∀ t ∈ tests, ∀ k n (m : Message), m.length ≤ k → m.length ≤ n →
    Frame.runCheck (t k) (Frame.delivered k m) = Frame.runCheck (t n) (Frame.delivered n m)

namespace Framed

scoped instance one {x : Format X} [h : x.Framing] : Framed x.frame where
  tests := [h.test]
  correct := .next h
  agree := by
    intro t ht
    obtain rfl := List.mem_singleton.mp ht
    exact h.agree

scoped instance pair [x : Framed f] [y : Framed g] : Framed (f.pair g) where
  tests := x.tests ++ y.tests
  correct := by rw [parse_pair]; exact x.correct.pair y.correct
  agree := fun t ht => (List.mem_append.mp ht).elim (x.agree t) (y.agree t)

scoped instance map {pack : X → Y} {back : Y → X} [x : Framed f] :
    Framed (f.map pack back) where
  tests := x.tests
  correct := by rw [parse_map]; exact x.correct.map pack
  agree := x.agree

scoped instance many {x : Format X} {n : Nat} [h : x.Framing] : Framed (x.frames n) where
  tests := (List.replicate n [h.test]).flatten
  correct := (Replies.Checks.next h).vector n
  agree := by
    intro t ht
    obtain ⟨a,ha,ht⟩ := List.mem_flatten.mp ht
    obtain rfl := (List.mem_replicate.mp ha).2
    obtain rfl := List.mem_singleton.mp ht
    exact h.agree

scoped instance indexed {xs : List I} {F : I → Format X Message} [x : ∀ i, Framed (F i)] :
    Framed (Format.indexed xs F) where
  tests := xs.flatMap fun i => (x i).tests
  correct := Replies.Checks.indexed (fun i => (x i).correct) xs
  agree := by
    intro t ht
    obtain ⟨i,_,ht⟩ := List.mem_flatMap.mp ht
    exact (x i).agree t ht

open Endpoint

/-- Buffer size changes the stopping point only. On each prefix the
circuit gives the same answer as the circuit sized for that prefix. -/
private theorem readers_eq {L : Type} (framing : Framed f) (sender : L) (k : Nat) :
    framing.tests.map (Frame.receiveChecked sender k) =
      (framing.tests.map fun t m => Frame.runCheck (t m.length) (Frame.delivered m.length m)).map
        (fun test => receiveUntil sender test k []) := by
  rw [List.map_map]
  apply List.map_congr_left
  intro t ht
  apply receiveUntil_eq
  intro m fit
  exact framing.agree t ht k m.length m (by simpa using fit) (Nat.le_refl _)

/-- Buffer capacity can filter out oversized frames only. The request
may depend on previous replies and the peer may choose arbitrary bits. -/
theorem budget {L A : Type} [DecidableEq L] (framing : Framed f) (receiver sender : L)
    (req : Endpoint L Message Bool) (k n : Nat) (le : k ≤ n)
    (p : Endpoint L Bool A) (ms : List Message) :
    let receive := fun limit => req.readFrames (fun _ f => f)
      (framing.tests.map (Frame.receiveChecked sender limit))
    (runAgainst receiver sender (receive k) p).bind Prod.fst = some ms ↔
      (runAgainst receiver sender (receive n) p).bind Prod.fst = some ms ∧
        ∀ m ∈ ms, m.length ≤ k := by
  intro receive
  unfold receive
  rw [framing.readers_eq sender k,framing.readers_eq sender n]
  exact readFrames_filter receiver sender (fun t => receiveUntil sender t k [])
    (fun t => receiveUntil sender t n []) (fun m => m.length ≤ k)
    (fun t m u v => by simpa using receiveUntil_budget sender receiver t n k le [] m u v)
    req _ p ms

/-- A full exchange has two independent requirements. The sender has
to release its reply, and the receiver needs space for each frame.
It suffices to establish the sender's behavior at adequate capacities. -/
theorem complete_iff {L A : Type} [DecidableEq L] (framing : Framed f) (receiver sender : L)
    (req : Endpoint L Message Bool) (k : Nat) (p : Endpoint L Bool A)
    (go : Prop) (sent got : List Message) :
    let replies := fun n => (runAgainst receiver sender (req.readFrames (fun _ r => r)
      (framing.tests.map (Frame.receiveChecked sender n))) p).bind Prod.fst
    (∀ n, (∀ m ∈ sent, m.length ≤ n) → go → replies n = some sent) →
    (∀ n, (∀ m ∈ sent, m.length ≤ n) → ¬go → replies n = none) →
    (replies k = some got ↔ go ∧ got = sent ∧ ∀ m ∈ got, m.length ≤ k) := by
  intro replies full stop
  obtain ⟨n,le,fits⟩ := Frame.exists_limit k sent
  have eq : replies k = some got ↔ replies n = some got ∧ ∀ m ∈ got, m.length ≤ k :=
    framing.budget receiver sender req k n le p got
  rw [eq]
  by_cases h : go
  · rw [full n fits h,Option.some.injEq,and_iff_right h,eq_comm]
  · simp [stop n fits h,h]

/-- The same frame checks give an exact account of partial delivery. -/
theorem delivery {L A : Type} [DecidableEq L] (framing : Framed f) (receiver sender : L)
    (req : Endpoint L Message Bool) (k : Nat)
    (p : Endpoint L Bool A) (ms : List Message)
    (full : ∀ n, (∀ m ∈ ms, m.length ≤ n) →
      (runAgainst receiver sender (req.readFrames (fun _ r => r)
      (framing.tests.map (Frame.receiveChecked sender n))) p).bind Prod.fst = some ms) :
    (connect receiver sender (req.readFrames (fun _ r => r)
      (framing.tests.map (Frame.receiveChecked sender k))) p).1 =
      framedLog receiver sender k req ms := by
  obtain ⟨n,le,fits⟩ := Frame.exists_limit k ms
  have ok := full n fits
  rw [framing.readers_eq sender n] at ok
  rw [framing.readers_eq sender k]
  exact readFrames_log receiver sender req _ n k le p ms ok

end Framed
end Format

end Constructions.FlockTyped
