import security.Proofs.Protocols.Transfer
import constructions.PearlPlus.Sound
import constructions.ForcedReads.Sound

/-! A compatibility test on two specific graphs. Their source operations
are challenges, unconditional replies and one final test. Keep the original
wires, prover functions and verifier. No general Action to Move conversion
is assumed. In particular neither graph has a whenActive request. -/
set_option autoImplicit false
namespace Constructions.Examples
open Common Rounds

-- Each public slot can carry up to n bits, including an empty message.
-- Keep the delimiter inside the commitment, after the leading padding.
private def pad (n : Nat) (m : Message) := List.replicate (n - m.length) false ++ true :: m

private def unpad : Message → Option Message
  | [] => none
  | true :: m => some m
  | false :: rest => unpad rest

private theorem unpad_pad (n : Nat) (m : Message) : unpad (pad n m) = some m := by
  unfold pad
  generalize n - m.length = k
  induction k with
  | zero => rfl
  | succ k ih => simpa [List.replicate_succ,unpad] using ih

private theorem pad_fits (n : Nat) (m : Message) :
    (pad n m).length = n + 1 ↔ m.length ≤ n := by
  simp [pad]
  omega

-- Interpret a declared reply width as a capacity. Move.sized will
-- reject a padded result longer than cap + 1.
-- An absent delimiter produces an invalid selector, so even an unused reply fails.
private def bounded {I : Inputs} {p v : Party} {n : Nat} (op : Move I p v n) :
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

-- Check an arbitrary reply against y. The width must match and the
-- delimiter must decode to y. An all-zero string fails even for y = [].
example {I : Inputs} {p v : Party} {α : Type} (req : I p α)
    (f : α → (Fin 0 → Message) → Option Message) (n : Nat) (x y : Message) :
    let send := bounded (v := v) (.reply n req f)
    let check : Interaction I p v Unit Unit :=
      .letOp (.action (n := 1) (.compute fun args => [args 0 == y])) (fun _ => ()) (.ret Sum.inr)
    (normalize (check.comp send)).decide [x] = true ↔ x.length = n+1 ∧ unpad x = some y := by
  intro send check
  let flag : Message := if (unpad x).isSome then [true] else []
  change ((true && ((x.length == n+1 && true) && true)) &&
    ((true && (!true || flag.length == 1)) && ([((unpad x).getD [] == y)] == [true]))) = true ↔ _
  cases h : unpad x <;> simp [flag,h]

-- Keep masks separate from the construction's private inputs.
private inductive Mask : Inputs where
  | atReply (i : Nat) : Mask "prover" Message

private abbrev Request (I : Inputs) : Inputs := fun q α => I q α ⊕ Mask q α

-- Transparent outer argument for testing. Send each witness field
-- through a prover turn and have the verifier run Core's actual check.
-- This deliberately reveals the entire witness.
private def reveal {I : Inputs} : Graph.Outer I := fun s w check =>
  let send : Graph I (s+1) :=
    .atom (.action (.ofFn "prover" .none fun _ xs => some (xs (Fin.last s))))
  let fields := (send.map w).rewire fun (i,j) => Fin.addCases Sum.inl (fun _ => Sum.inr i) j
  let verify : Graph I (s+w) := .atom (.action (.test "verifier" fun xs => check (xs.take s) (xs.drop s)))
  (verify.rewire (Fin.addCases (Sum.inl ∘ Sum.inl) (fun j => .inr (j,())))).comp fields.withInput

-- The identity commitment is a test fixture. The verifier sees the
-- entire message, and the mask is unused.
private def recursive {I : Inputs} (source : Interaction (Request I) "prover" "verifier" (Fin 1) Unit)
    (give : Provider I Id) (d : Message) : Option Message := do
  let .ok a := (normalize source).conceal (fun i => .inr (.atReply i)) (fun _ m _ => m) | none
  let .ok g := a.recurse reveal | none
  let supply : Provider (Request I) Id := fun {_ _} req => match req with
    | .inl q => give q
    | .inr (.atReply _) => some []
  (runFlow (m := Id) g (fun op => op) supply (fun _ _ => ()) (fun _ => some d)) ()

-- Both graphs end in a total public test. The two input vocabularies
-- determine which actions are replies and which are challenges.
private def moves {I : Inputs} (g : Graph I 1)
    (rule : ∀ {n q α}, I q α → (α → (Fin n → Message) → Option Message) →
      Move (Request I) "prover" "verifier" n) :
    Interaction (Request I) "prover" "verifier" (Fin 1) Unit :=
  g.mapActions fun a => match a with
    | ⟨_, .ask req, f⟩ => rule req (fun x args => f x (List.ofFn args))
    | ⟨_, .none, f⟩ => .compute fun args => (f () (List.ofFn args)).getD []
    | ⟨_, .whenActive .., _⟩ => .compute fun _ => []

-- A change to conditional requests requires an explicit treatment of skips.
private def direct {I : Inputs} (g : Graph I 1) := g.actions.all fun op =>
  match op.2 with
  | ⟨_, .whenActive .., _⟩ => false
  | _ => true

namespace Reads
open ForcedReads

-- In the read chain, n counts the declaration and all earlier messages.
private def inner (S : Scheme) (passes : List (List Event)) (replyBits : Nat → Nat) :
    Interaction (Request Ask) "prover" "verifier" (Fin 1) Unit :=
  moves (passGraph S passes "prover" "verifier") fun {n _ _} req =>
    match req with
    | .coin _ w => fun _ => .challenge (.inl (.coin "verifier" w),w)
    | .plan _ => .reply (replyBits (n-1)) (.inl (.plan "prover"))

-- The same two passes, run by the native prover and checked by normalization.
-- Each pass opens one triple. All other replies contain one word.
private def passes := [Toy.events, Toy.events]

private def width (i : Nat) :=
  let n := (turns Toy.events).length
  if (i+1) % n == 0 then 3*64 else 64

private def run (P : Execution.Strategy) : Option (Bool × Bool) := do
  let native ← passVerdict Toy.scheme passes P Toy.coin
  let ms ← (passTranscript Toy.scheme passes P Toy.coin).mapM id
  let N := normalize (inner Toy.scheme passes width)
  return (native == [true], N.decide ([] :: ms))

#guard direct (passGraph Toy.scheme passes "prover" "verifier")

private def honestProver := honestPasses Toy.scheme passes Toy.plan
#guard run honestProver == some (true,true)
#guard run (fun h => (honestProver h).map fun m =>
  if h.length = 1 then word 64 0 else m) == some (false,false)

private def give (plan : Witness) : Provider Ask Id := fun {_ _} req => match req with
  | .coin _ w => some (word w 5)
  | .plan _ => some plan

-- Check the full route with a constant challenge tape. An unwritten
-- block makes the prover abort, which must survive recursion.
#guard recursive (inner Toy.scheme passes width) (give Toy.plan) [] == some [true]
#guard recursive (inner Toy.scheme passes width) (give {Toy.plan with index := fun _ => 9}) [] == none

end Reads

namespace Matmul
open PearlPlus

-- In Rounds.pouw the ticket reads one challenge, the opening reads both.
private def inner (S : Scheme) (first second ticketBits openingBits : Nat) :
    Interaction (Request Ask) "prover" "verifier" (Fin 1) Unit :=
  moves (graph S "prover" "verifier" first second) fun {n _ _} req =>
    match req with
    | .salt _ => fun _ => .challenge (.inl (.salt "verifier"),first)
    | .sample _ => fun _ => .challenge (.inl (.sample "verifier"),second)
    | .work _ => .reply (if n = 1 then ticketBits else openingBits) (.inl (.work "prover"))

open Recursion.Evidence

-- On the exact-width graph, transfer_recurse supplies Accepted after
-- accounting for the outer proof and alignment. Reading those same four
-- messages from the log recovers the original check for any prover.
example (S : Scheme) (a b t o : Nat) (d c x r y : Message) (h : Log)
    (ok : Accepted (normalize (inner S a b t o)) (fun _ => d) h)
    (read : messages .raw (normalize (inner S a b t o)).slots h = some [c,x,r,y]) :
    accepts S d c x r y = true := by
  obtain ⟨ms,raw,yes⟩ := ok
  have eq : ms = [c,x,r,y] := Option.some.inj (raw.symm.trans read)
  subst ms
  change (_ && (true && ([accepts S d c x r y] == [true]))) = true at yes
  simpa using (Bool.and_eq_true_iff.mp yes).2

-- Two challenges following exactly the same ticket. Compare the native
-- verdict, exact-width replay and replay with the same public capacities.
private def trial (i length : Nat) : Option Message := do
  let c := word 32 i
  let t ← Toy.work.form Toy.scheme Toy.c1
  let o ← Toy.work.openings Toy.scheme Toy.c1 c
  let yes ← verdict Toy.scheme 32 32 (honest Toy.scheme Toy.work) Toy.d Toy.c1 c
  let source := inner Toy.scheme 32 32 448 5184
  guard (yes == [true] && o.length == length)
  guard ((normalize source).decide [Toy.d,Toy.c1,t,c,o] == (length == 5184))
  let framed := interact bounded source
  let N := normalize framed
  guard (N.decide [Toy.d,Toy.c1,pad 448 t,c,pad 5184 o])
  guard (!N.decide [Toy.d,Toy.c1,pad 448 t,c,List.replicate 5185 false])
  let give : Provider Ask Id := fun {_ _} req => match req with
    | .salt _ => some Toy.c1
    | .sample _ => some c
    | .work _ => some Toy.work
  recursive framed give Toy.d

#guard direct (graph Toy.scheme "prover" "verifier" 32 32)
#guard trial 0 4800 == some [true]
#guard trial 2 5184 == some [true]
#guard unpad (pad 4 []) == some []
#guard unpad (List.replicate 5 false) == none
#guard Move.sized 5 (pad 4 (List.replicate 5 false)) == none

end Matmul
end Constructions.Examples
