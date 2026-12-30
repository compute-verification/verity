module

public import verity.protocols.Dataflow

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

/- Normalize a two-party public transcript for recursion. Every transmitted
   message is shared by both parties. A computation on those messages is
   reproducible by both parties and introduces no new message. -/
set_option autoImplicit false
namespace Rounds
open Verity
variable {I : Inputs} {p v : Party} {n : Nat}

namespace Normalized

/-- A slot is active when the source interaction uses it. Both parties
    compute this from the prefix. Every challenge is still issued. -/
inductive Slot (I : Inputs) (p v : Party) where
  | reply {α : Type} (width : Nat) (request : I p α) (active : List Message → Bool)
      (f : α → List Message → Option Message)
  | challenge (slot : I v Message × Nat) (active : List Message → Bool)

def Slot.active : Slot I p v → List Message → Bool
  | .reply _ _ use _ | .challenge _ use => use

def Slot.canonical (xs : List Message) (msg : Message) : Slot I p v → Bool
  | .challenge (_,w) _ => msg.length == w
  | .reply w _ active _ =>
    msg.length == w && (active xs || msg == List.replicate w false)

def Slot.challenge? : Slot I p v → Option (I v Message × Nat)
  | .challenge slot _ => some slot
  | .reply .. => none

end Normalized

namespace Normalize

/-- A reply carries no challenge request. A challenge retains its request and width. -/
abbrev Transcript (I : Inputs) (v : Party) := List (Option (I v Message × Nat) × Message)

/-- Project any prefix, starting after the public inputs. The decision to
    use position i sees exactly the messages preceding that position. -/
def project (start : Nat) (slots : List (Normalized.Slot I p v)) (xs : List Message) :
    Transcript I v :=
  (slots.zipIdx start).filterMap fun (s,i) =>
    if s.active (xs.take i) then xs[i]?.map (s.challenge?, ·) else none

end Normalize

def Normalized.canonicalSlots (n : Nat) (slots : List (Normalized.Slot I p v)) (xs : List Message) : Bool :=
  xs.length == n + slots.length && (slots.zipIdx n).all fun (s,i) =>
    xs[i]?.any (s.canonical (xs.take i))

/-- Public statement inputs occupy the first n positions. -/
structure Normalized (I : Inputs) (p v : Party) (n : Nat) where
  slots : List (Normalized.Slot I p v)
  decide : List Message → Bool
  canonical_of_decide : ∀ xs, decide xs → Normalized.canonicalSlots n slots xs

namespace Normalized
variable (a : Normalized I p v n)

def canonical (xs : List Message) : Bool :=
  canonicalSlots n a.slots xs

def challenges := a.slots.filterMap Slot.challenge?

def project (xs : List Message) := Normalize.project n a.slots xs

end Normalized

namespace Normalize
open Normalized
-- The runtime requires every prefix position before dispatch. The
-- final check also requires exactly the public transcript length.
abbrev Wire := List Message → Message

-- The same fold as the direct interpreter. Instead of running either
-- party, record the slots and build a checker over their transcript.
structure Layout (I : Inputs) (p v : Party) where
  next : Nat
  slots : List (Slot I p v) := []
  valid : List Message → Bool := fun _ => true

-- Layout contains typed private requests, one universe above messages.
def Build (I : Inputs) (p v : Party) (α : Type) :=
  (List Message → Bool) → Layout I p v → α × Layout I p v

instance instMonadBuild : Monad (Build I p v) where
  pure x _ a := (x,a)
  bind f g active a := let (x,b) := f active a; g x active b

/-- A pure binding reads only the messages fixed when it was defined.
    Keep this definition transparent for proofs on symbolic messages. -/
def share {k : Type} (limit : Nat) (_snapshot : Option (List Message)) (f : WireFn n k)
    (args : Fin n → Wire) : Thunk (k → Wire) :=
  .pure fun i ys =>
    let past := ys.take limit
    (f fun j => args j past).get i

-- Comparing the prefix directly avoids walking the graph of parent
-- computations just to check whether a cached result applies.
private def reuse {k : Type} (limit : Nat) (snapshot : Option (List Message)) (f : WireFn n k)
    (args : Fin n → Wire) : Thunk (k → Wire) :=
  match snapshot with
  | none => share limit none f args
  | some xs =>
    let past := Thunk.mk fun _ => xs.take limit
    let values := Thunk.mk fun _ => f fun j => args j past.get
    .pure fun i ys =>
      letI : DecidableEq Message := fun a b => withPtrEqDecEq a b (fun _ => inferInstance)
      let current := ys.take limit
      if current = past.get then values.get.get i else (f fun j => args j current).get i

/-- The compiler may substitute the lazy implementation on every input,
    even when a caller supplies a different transcript. -/
@[csimp] theorem share_eq : @share = @reuse := by
  funext n k limit snapshot f args
  cases snapshot with
  | none => rfl
  | some xs =>
    simp only [share,reuse]
    congr 1
    funext i ys
    split
    · rename_i agree
      rw [agree]
      rfl
    · rfl

def single (f : (Fin n → Message) → Message) : WireFn n Unit := fun x =>
  let y := f x
  .pure fun _ => y

def perform (input : Option (List Message)) (op : Protocol.Op I (.publicCoin p v) n) (args : Fin n → Wire) : Build I p v Wire := fun active a =>
  let emit := fun slot =>
    ((fun xs : List Message => xs[a.next]?.getD []),
      {a with slots := slot :: a.slots, next := a.next + 1})
  match op with
  | .challenge slot => emit (.challenge slot active)
  | .reply w req f => emit (.reply w req active fun x xs => f x fun i => args i xs)
  | .compute f => ((share a.next input (single f) args).get (),a)

theorem perform_eq (xs : List Message) :
    @perform I p v n (some xs) = @perform I p v n none := by
  funext op args active a
  cases op <;> rfl

def compute {k : Type} (transcript : Option (List Message)) (f : WireFn n k)
    (args : Fin n → Wire) : Build I p v (Thunk (k → Wire)) :=
  fun _ a => (share a.next transcript f args,a)

theorem compute_eq {K : Type} (xs : List Message) :
    @compute I p v n K (some xs) = @compute I p v n K none := rfl

def choose (b : Wire) (yes no : Unit → Build I p v (Fin n → Wire)) :
    Build I p v (Fin n → Wire) := fun active a =>
  let valid := fun xs => a.valid xs && (!active xs || (b xs).length == 1)
  let arm := fun bit => fun xs => active xs && b xs == [bit]
  let (t,taken) := yes () (arm true) {a with valid}
  let (f,both) := no () (arm false) taken
  (fun i xs => if b xs == [true] then t i xs else f i xs, both)

-- A concealed prover evaluates a slot on a growing prefix. With no
-- snapshot, a shared local subexpression could be recomputed once per
-- path to a reply. Rebuild the lazy bindings with this prefix as their
-- snapshot. The typed private request and width stay fixed.
private def Arg : Slot I p v → Type
  | @Slot.reply _ _ _ α .. => α
  | .challenge .. => Unit

private def call (s : Slot I p v) : Arg s → List Message → Option Message :=
  match s with
  | .reply _ _ _ f => f
  | .challenge .. => fun _ _ => none

private def cachedSlot (s : Slot I p v) (atPrefix : List Message → Slot I p v)
    (same : ∀ xs, atPrefix xs = s) : Slot I p v :=
  match s with
  | .challenge slot active => .challenge slot active
  | .reply width req _ _ =>
    .reply width req (fun xs => (atPrefix xs).active xs)
      (fun a xs => call (atPrefix xs) (cast (congrArg Arg (same xs).symm) a) xs)

private theorem cachedSlot_eq (s : Slot I p v) (atPrefix : List Message → Slot I p v)
    (same : ∀ xs, atPrefix xs = s) : cachedSlot s atPrefix same = s := by
  have h : atPrefix = fun _ => s := funext same
  subst atPrefix
  cases s <;> rfl

private def cached : (ss : List (Slot I p v)) →
    (build : List Message → List (Slot I p v)) → (∀ xs, build xs = ss) → List (Slot I p v)
  | [], _, _ => []
  | s :: ss, build, eq =>
    cachedSlot s (fun xs => (build xs).headD s) (by intro xs; rw [eq]; rfl) ::
      cached ss (fun xs => (build xs).tail) (by intro xs; rw [eq]; rfl)

def prepareSlots (ss : List (Slot I p v)) (build : List Message → List (Slot I p v))
    (_same : ∀ xs, build xs = ss) := ss

@[csimp] theorem prepareSlots_eq : @prepareSlots = @cached := by
  funext I p v ss build same
  induction ss generalizing build with
  | nil => rfl
  | cons s ss ih =>
    rw [cached,cachedSlot_eq]
    exact congrArg (s :: ·) (ih _ _)

end Normalize

open Normalize in
/-- Reserve slots in source order. Both arms start with the same earlier
    wires. Only the selected outputs enter the shared continuation. -/
def Normalize.schedule (graph : Protocol I (Fin n) Unit (.publicCoin p v)) : Normalized I p v n :=
  let build := fun input =>
    graph.foldActions (m := Build I p v) (perform input) (compute input) (fun _ => choose)
      (fun i xs => xs[i.val]?.getD []) (fun _ => true) {next := n}
  let layout := prepareSlots (build none).2.slots.reverse (fun xs => (build (some xs)).2.slots.reverse)
    (by intro xs; simp only [build,perform_eq,compute_eq])
  ⟨layout, (fun xs =>
    let (out,a) := build (some xs)
    Normalized.canonicalSlots n a.slots.reverse xs && (a.valid xs && out () xs == [true])), by
      intro xs h
      simp only [build,perform_eq,compute_eq,Bool.and_eq_true] at h
      exact h.1⟩

namespace Normalized
/-- A scheduled reply is computed on the prefix. Inactive replies need no
    private input. Challenges are issued even on the inactive arm. -/
def Slot.action : Slot I p v → Protocol.Op I .any n
  | .challenge slot _ => (.atParty v (.ask slot.1) (fun bits _ => Message.sized slot.2 bits))
  | .reply width req active f =>
    (.atParty p (.whenActive req active) (fun x xs =>
      match x with
      | none => some (List.replicate width false)
      | some y => (f y xs).bind (Message.sized width)))

/-- Wire each slot to the preceding messages. The first n wires are the
    statement. Only the remaining k wires form the transcript. -/
def emit (n k : Nat) : (ss : List (Slot I p v)) → {X : Type} → (past : List X) →
    past.length + ss.length = n + k →
    Protocol I X (Fin k)
  | [], _, past, size =>
    .ret ((past.drop n).get ∘ Fin.cast (by simp; simp at size; omega))
  | slot :: ss, _, past, size =>
    .letOp (.action slot.action) past.get
      (emit n k ss (past.map Sum.inl ++ [.inr ()]) (by simp; simp at size; omega))

def transcript (a : Normalized I p v n) :
    Protocol I (Fin n) (Fin a.slots.length) :=
  emit n a.slots.length a.slots (List.finRange n) (by simp)

/-- Both arms reserve messages. The verifier checks the full transcript,
    including padding. -/
def graph (a : Normalized I p v n) : Protocol I (Fin n) Unit :=
  Verity.Dataflow.comp (.letOp (.action (n := n + a.slots.length) (.test v a.decide))
    (Fin.addCases Sum.inl Sum.inr) (.ret Sum.inr)) a.transcript.withInput

end Normalized

/-- Compile the inner graph to a fixed schedule with a verifier verdict. -/
def normalize (source : Protocol I (Fin n) Unit (.publicCoin p v)) : Protocol I (Fin n) Unit :=
  (Normalize.schedule source).graph

end Rounds
