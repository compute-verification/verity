module

public import verity.protocols.proof.Normalize
public import verity.protocols.Composition

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

set_option autoImplicit false
namespace Rounds
open Verity
variable {I : Inputs} {p v : Party} {n : Nat}

namespace Move

-- Each public slot can carry up to n bits, including an empty message.
-- Keep the delimiter inside the commitment, after the leading padding.
def pad (n : Nat) (m : Message) := List.replicate (n - m.length) false ++ true :: m

def unpad : Message → Option Message
  | [] => none
  | true :: m => some m
  | false :: rest => unpad rest

-- Interpret a declared reply width as a capacity. Move.sized will
-- reject a padded result longer than cap + 1.
-- An absent delimiter produces an invalid selector, so even an unused reply fails.
def bounded (op : Move I p v Nat n) :
    Interaction I p v (Fin n) Unit :=
  match op with
  | .reply cap req f =>
    .letOp (.action (.reply (cap+1) req fun x xs => (f x xs).map (pad cap))) id <|
    .letOp (.compute (n := 1) (K := Bool) (fun xs =>
      let m := unpad (xs 0)
      .pure fun output => if output then m.getD [] else if m.isSome then [true] else []))
      (fun _ => .inr ()) <|
    .cond (k := 0) (.inr false) (.ret Fin.elim0) (.ret Fin.elim0)
      (.ret fun _ => .inl (.inr true))
  | other => .atom (.action other)

end Move

namespace Recursion
-- Each opening is two consecutive private messages, the reply and its blinding.
abbrev Commit := Nat → Message → Message → Message

/-- Recover the inputs to the inner verdict. An unobserved local step
    has no opening and its placeholder is never read by the verifier. -/
def restore {S : Type 1} (isChallenge : S → Bool) (seen : Nat → Bool) (commit : Commit) :
    List S → Nat → Nat → List Message → List Message → Option (List Message)
  | [] => fun _ _ s w => if s.isEmpty && w.isEmpty then some [] else none
  | r :: rs => fun i k s w =>
    if !isChallenge r && !seen i then
      (restore isChallenge seen commit rs (i+1) k s w).map ([] :: ·)
    else match s with
      | [] => none
      | d :: rest =>
        if isChallenge r then (restore isChallenge seen commit rs (i+1) k rest w).map (d :: ·)
        else match w with
          | m :: blinding :: openings =>
            if commit k m blinding == d then
              (restore isChallenge seen commit rs (i+1) (k+1) rest openings).map (m :: ·)
            else none
          | _ => none

end Recursion

namespace Normalized
private abbrev Body (I : Inputs) (X R : Type) := Dataflow (Instruction (Action I) WireFn) X R

-- The continuation receives the enlarged scope, the result wires and
-- the transcript. Local bindings never occupy a transcript position.
private abbrev Next (I : Inputs) (X B R : Type) :=
  ∀ {Z : Type}, (X → Z) → (B → Z) → List Z → Except String (Body I Z R)

private def localWork {K : Type} (f : WireFn n K) : WireFn (n+1) K := fun xs =>
  if xs 0 == [true] then f (xs ∘ Fin.succ)
  else .pure fun _ => []

private def padded {α : Type} (width : Nat) (req : I p α)
    (f : α → (Fin n → Message) → Option Message) (prior : Nat) :
    Action I ((n+1)+prior) :=
  .ofFn p (.whenActive req fun xs => xs.head? == some [true]) fun x xs =>
    match x with
    | none => some (List.replicate width false)
    | some a => (f a fun j => xs (Fin.castAdd prior j.succ)).bind (Move.sized width)

-- Emit each copy directly into the growing scope. Repeatedly rewiring an
-- already expanded scan makes large fixed schedules expensive to construct.
private abbrev Emit (I : Inputs) (A B R : Type) :=
  ∀ {X : Type}, (A → X) → X → List X → Next I X B R → Except String (Body I X R)

private def copies {S A B R : Type} : {m : Nat} →
    (Fin m → Emit I (S ⊕ A) (S ⊕ B) R) → Emit I (Dataflow.Batch S m A) (Dataflow.Batch S m B) R
  | 0, _, _, input, _, past, done =>
    done id (Sum.elim (input ∘ Sum.inl) fun z => Fin.elim0 z.1) past
  | _+1, body, _, input, active, past, done =>
    body 0 (input ∘ Sum.map id (fun a => (0,a))) active past fun left first h =>
      copies (fun i => body i.succ)
        (Sum.elim (first ∘ Sum.inl) fun (i,a) => left (input (.inr (i.succ,a))))
        (left active) h fun right tail h' =>
          done (right ∘ left) (Sum.elim (tail ∘ Sum.inl) fun (i,b) =>
            match i with
            | ⟨0,_⟩ => right (first (.inr b))
            | ⟨j+1,hj⟩ => tail (.inr (⟨j,Nat.lt_of_succ_lt_succ hj⟩,b))) h'

private def compile {A B X R : Type} (g : Interaction I p v A B) (env : A → X)
    (active : X) (history : List X) (done : Next I X B R) : Except String (Body I X R) := do
  match g with
  | .ret refs => done id (env ∘ refs) history
  | .letOp (.action op) args rest =>
    let extend := Sum.elim (Sum.inl ∘ env) (fun _ : Unit => Sum.inr ())
    let resume := fun h => compile rest extend (.inl active) h
      (fun lift => done (lift ∘ Sum.inl))
    let inputs := Fin.cases active (env ∘ args)
    let past := history.map (Sum.inl (β := Unit))
    match op with
    | .compute f =>
      return .letOp (.compute (localWork (Normalize.single f))) inputs (← resume past)
    | .reply w req f =>
      return .letOp (.action (padded w req f history.length)) (Fin.addCases inputs history.get)
        (← resume (past ++ [.inr ()]))
    | .challenge slot =>
      return .letOp (.action ⟨v,.ask slot.1,fun bits _ => Move.sized slot.2 bits⟩) history.get
        (← resume (past ++ [.inr ()]))
  | .letOp (.compute f) args rest =>
    let next ← compile rest (Sum.map env id) (.inl active) (history.map Sum.inl)
      (fun lift => done (lift ∘ Sum.inl))
    return .letOp (.compute (localWork f)) (Fin.cases active (env ∘ args)) next
  | @Dataflow.cond _ _ _ k b yes no rest =>
    let flags : WireFn 2 Bool := fun xs => .pure fun bit => [xs 0 == [true] && xs 1 == [bit]]
    let select : WireFn ((k+k)+1) (Fin k) := fun xs =>
      .pure fun i => if xs 0 == [true] then xs (Fin.castAdd k i).succ else xs (Fin.natAdd k i).succ
    let next ← compile yes (Sum.inl ∘ env) (.inr true) (history.map Sum.inl) fun left t taken =>
      compile no (left ∘ Sum.inl ∘ env) (left (.inr false)) taken fun right f both => do
        let lift := right ∘ left ∘ Sum.inl
        let suffix ← compile rest (Sum.map (lift ∘ env) id) (.inl (lift active))
          (both.map Sum.inl) (fun r => done (r ∘ Sum.inl ∘ lift))
        return .letOp (.compute select) (Fin.cases (lift (env b)) (Fin.addCases (right ∘ t) f)) suffix
    return .letOp (.compute flags) #v[active,env b].get next
  | .loop body args rest =>
    copies (fun i => compile (body i)) (env ∘ args) active history fun lift refs h =>
      compile rest (Sum.elim (lift ∘ env) refs) (lift active) h (fun f => done (f ∘ lift))

/-- Return the messages for the final check. The original statement
    is wired separately. Local expressions are not transcript entries. -/
def transcript (a : Normalized I p v n) :
    Except String (Dataflow (Instruction (Action I) WireFn) (Fin n) (Fin a.slots.length)) := do
  let body ← compile a.source Sum.inl (.inr ()) ((List.finRange n).map Sum.inl)
    fun _ _ messages =>
      if h : a.slots.length = (messages.drop n).length then
        .ok (.ret ((messages.drop n).get ∘ Fin.cast h))
      else .error "inconsistent normalized transcript width"
  return .letOp (.compute (n := 0) (fun _ => .pure fun _ => [true])) Fin.elim0 body

/-- Both arms reserve messages. The verifier checks the full transcript,
    including padding. -/
def graph (a : Normalized I p v n) : Except String (Protocol I n) := do
  return Verity.Dataflow.comp (.letOp (.action (n := n + a.slots.length) (.test v a.decide))
    (Fin.addCases Sum.inl Sum.inr) (.ret Sum.inr)) (← a.transcript).withInput

end Normalized

namespace Protocol

/-- Only these outputs can become inputs of the outer argument. -/
structure Concealed (I : Inputs) (p v : Party) (n : Nat) where
  publicSize : Nat
  privateSize : Nat
  body : Dataflow (Instruction (Action I) WireFn) (Fin n) (Fin publicSize ⊕ Fin privateSize)
  check : List Message → List Message → Bool

/-- The prover sees the unsealed prefix. The verifier receives the
    commitments since its last turn, together with its preceding answer
    (or the public inputs on the first turn). Only statement and witness
    cross the boundary to the outer proof. -/
structure Ports (X : Type) where
  history : List X
  statement : List X
  witness : List X
  pending : List X

def Ports.challenge {X : Type} (a : Ports X) : Ports (X ⊕ Unit) :=
  ⟨a.history.map Sum.inl ++ [.inr ()], a.statement.map Sum.inl ++ [.inr ()],
    a.witness.map Sum.inl, [.inr ()]⟩

def Ports.reply {X : Type} (a : Ports X) : Ports (((X ⊕ Unit) ⊕ Unit) ⊕ Unit) :=
  let lift := fun x => Sum.inl (Sum.inl (Sum.inl x))
  let m := Sum.inl (Sum.inl (Sum.inr ()))
  ⟨a.history.map lift ++ [m], a.statement.map lift ++ [.inr ()],
    a.witness.map lift ++ [m,.inl (.inr ())], a.pending.map lift ++ [.inr ()]⟩

open Normalized

/-- Compile the same slots that projection and the opening check use.
    A missing dependency suppresses the whole suffix. A malformed but
    delivered challenge remains in the history, including on inactive arms. -/
def routeSlots (blinding : Nat → I p Message) (commit : Recursion.Commit) (s w : Nat) :
    List (Slot I p v) → Nat → {X : Type} → Ports X →
      Except String (Dataflow (Instruction (Action I) WireFn) X (Fin s ⊕ Fin w))
  | [], _, _, a =>
    if hs : s = a.statement.length then
      if hw : w = a.witness.length then
        .ok (.ret (Sum.elim (a.statement.get ∘ Fin.cast hs) (a.witness.get ∘ Fin.cast hw)))
      else .error "inconsistent opening count"
    else .error "inconsistent statement width"
  | .challenge slot _ :: ss, k, _, a => do
    let next ← routeSlots blinding commit s w ss k a.challenge
    return .letOp (.action ⟨v,.ask slot.1,fun bits _ => Move.sized slot.2 bits⟩) a.pending.get next
  | .reply width req active f :: ss, k, _, a => do
    let next ← routeSlots blinding commit s w ss (k+1) a.reply
    let send : Action I a.history.length := ⟨p,.whenActive req active,fun x xs =>
      match x with
      | none => some (List.replicate width false)
      | some y => (f y xs).bind (Move.sized width)⟩
    let sample : Action I 1 := ⟨p,.ask (blinding k),fun x _ => some x⟩
    let bindReply : Action I 2 := .ofFn p .none fun _ xs => some (commit k (xs 0) (xs 1))
    return .letOp (.action send) a.history.get <|
      .letOp (.action sample) (fun _ => .inr ()) <|
        .letOp (.action bindReply) #v[Sum.inl (.inr ()), .inr ()].get next

end Protocol

namespace Normalized
open Protocol

/-- Every reply in a normalized transcript is read by the final verdict. -/
def openTranscript (a : Normalized I p v n) (commit : Recursion.Commit)
    (statement witness : List Message) : Option (List Message) := do
  guard (n ≤ statement.length)
  let body ← Recursion.restore (fun slot : Slot I p v => slot.challenge?.isSome) (fun _ => true)
    commit a.slots n 0 (statement.drop n) witness
  return statement.take n ++ body

def conceal (a : Normalized I p v n) (blinding : Nat → I p Message)
    (commit : Recursion.Commit) : Except String (Protocol.Concealed I p v n) := do
  unless p != v do throw "expected distinct prover and verifier"
  let inputs := List.finRange n
  let s := n + a.slots.length
  let w := 2 * a.slots.countP (fun slot => slot.challenge?.isNone)
  let body ← routeSlots blinding commit s w a.slots 0 ⟨inputs,inputs,[],inputs⟩
  return ⟨s,w,body,fun xs ys => (a.openTranscript commit xs ys).any a.decide⟩

end Normalized

namespace Protocol

/-- The outer construction receives the public and private input counts
    and the relation on those inputs. -/
abbrev Outer (I : Inputs) := (s w : Nat) → (List Message → List Message → Bool) →
  Dataflow (Instruction (Action I) WireFn) (Fin s ⊕ Fin w) Unit

namespace Scope

inductive Origin where
  | statement (i : Nat)
  | witness
  | message (index : Nat) (verdict : Bool)
  | localValue
  deriving BEq, ReflBEq, LawfulBEq

def Origin.isMessage : Origin → Bool
  | .message .. => true
  | _ => false

def inspect (p v : Party) (s : Nat) (op : Action I n) (args : Fin n → Origin) :
    StateT Nat Option Origin := fun i =>
  let inputs := List.ofFn args
  let publicData := ((List.range s).map Origin.statement).isPrefixOf inputs
  let allowed := op.party == p || (op.party == v && !inputs.contains .witness)
  if allowed && (publicData || inputs.any Origin.isMessage) then
    some (.message (i+1) (op.party == v && publicData),i+1)
  else none

-- Interpret just the wiring, including fixed maps and scans. Opening
-- dependencies propagate through local expressions until a prover action.
def scan (p v : Party) (s : Nat) {X Y : Type}
    (g : Dataflow (Instruction (Action I) WireFn) X Y) (env : X → Origin) :
    StateT Nat Option (Y → Origin) :=
  g.foldActions (inspect p v s)
    (fun _ args => do
      let hidden := (List.ofFn args).contains .witness
      return .pure fun _ => if hidden then .witness else .localValue)
    (fun _ _ _ _ => failure) env

def wellScoped (p v : Party) (s : Nat) {w : Nat}
    (g : Dataflow (Instruction (Action I) WireFn) (Fin s ⊕ Fin w) Unit) : Bool :=
  match (scan p v s g (Sum.elim (Origin.statement ∘ Fin.val) (fun _ => .witness))).run 0 with
  | some (out,last) => out () == .message last true
  | none => false

end Scope

/-- Every outer action waits for the statement or a previous outer message.
    Only the prover may read openings. The final verifier reads the statement. -/
def Concealed.recurse (a : Concealed I p v n) (outer : Outer I) : Except String (Protocol I n) := do
  let proof := outer a.publicSize a.privateSize a.check
  unless Scope.wellScoped p v a.publicSize proof do
    throw "expected a fixed outer argument with a scoped verifier verdict"
  return proof.comp a.body

end Protocol
end Rounds
