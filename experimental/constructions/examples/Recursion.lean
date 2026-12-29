import security.Proofs.Protocols.Transfer
import constructions.PearlPlus.Sound
import constructions.ForcedReads.Sound

/-! Two uses of each construction's message graph. Run the protocol
directly, or choose widths and pass that same graph through recursion. -/
set_option autoImplicit false
namespace Constructions.Examples
open Common Rounds

open Rounds.Move (bounded pad unpad)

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

namespace Reads
open ForcedReads

private def inner (S : Scheme) (passes : List (List Event)) (openingWords : Nat) :
    Interaction (Request Ask) "prover" "verifier" (Fin 1) Unit :=
  Interaction.fixed (ForcedReads.messages S passes "prover" "verifier") (test S passes)
    (fun q => .inl q) fun
      | .commitment => S.widths.commitment
      | .index => S.widths.index
      | .digest => S.widths.digest
      | .opening => openingWords * S.widths.opening

-- The same two passes, run by the native prover and checked by normalization.
-- Each pass opens one triple. All other replies contain one word.
private def passes := [Toy.events, Toy.events]

private def run (P : Execution.Strategy) : Option (Bool × Bool) := do
  let native ← passVerdict Toy.scheme passes P Toy.coin
  let ms ← (passTranscript Toy.scheme passes P Toy.coin).mapM id
  let N := normalize (inner Toy.scheme passes 3)
  return (native == [true], N.decide ([] :: ms))

private def honestProver := honestPasses Toy.scheme passes Toy.plan
#guard run honestProver == some (true,true)
#guard run (fun h => (honestProver h).map fun m =>
  if h.length = 1 then word 64 0 else m) == some (false,false)

private def give (plan : Witness) : Provider Ask Id := fun {_ _} req => match req with
  | .coin _ w => some (word w 5)
  | .plan _ => some plan

-- Check the full route with a constant challenge tape. An unwritten
-- block makes the prover abort, which must survive recursion.
#guard recursive (inner Toy.scheme passes 3) (give Toy.plan) [] == some [true]
#guard recursive (inner Toy.scheme passes 3) (give {Toy.plan with index := fun _ => 9}) [] == none

end Reads

namespace Matmul
open PearlPlus

private def layout (S : Scheme) (ticketBits openingBits : Nat)
    (g : Interaction Ask "prover" "verifier" (Fin 1) (Fin 5) PoUWReply) :
    Interaction (Request Ask) "prover" "verifier" (Fin 1) Unit :=
  Interaction.fixed g (test S)
    (fun q => .inl q) fun
      | .ticket => ticketBits
      | .opening => openingBits

private def inner (S : Scheme) (a b t o : Nat) :=
  layout S t o (PearlPlus.messages S "prover" "verifier" a b)

-- Add a local input to the ticket. Both replies now read two wires, yet
-- still use different widths. No new message or challenge is introduced.
private def extraInput {n : Nat} (op : Move Ask "prover" "verifier" PoUWReply n) :
    Interaction Ask "prover" "verifier" (Fin n) Unit PoUWReply :=
  match op with
  | .reply .ticket req f =>
    .letOp (.compute (n := 0) (K := Unit) fun _ => .pure fun _ => []) Fin.elim0 <|
    .letOp (.action (n := n+1) (.reply .ticket req fun x xs => f x (xs ∘ Fin.succ)))
      (Fin.cases (.inr ()) Sum.inl) (.ret Sum.inr)
  | other => .atom (.action other)

open Recursion.Evidence

-- On the exact-width graph, transfer_recurse supplies Accepted after
-- accounting for the outer proof and alignment. Reading those same four
-- messages from the log recovers the original check for any prover.
example (S : Scheme) (a b t o : Nat) (d c x r y : Message) (h : Log)
    (ok : Accepted (normalize (inner S a b t o)) (fun _ => d) h)
    (read : Recursion.Evidence.messages .raw (normalize (inner S a b t o)).slots h = some [c,x,r,y]) :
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
  if i == 2 then
    let g := (PearlPlus.messages Toy.scheme "prover" "verifier" 32 32).expand
      (Verity.Dataflow.implement extraInput)
    guard (g.actions.map (·.1) == [1,2,1,2])
    let live := Interaction.live g (test Toy.scheme)
    let out := runFlow (m := Id) live (fun op => op) give (fun _ _ => ()) (fun _ => some Toy.d)
    guard (out () == some yes)
    guard (recursive (layout Toy.scheme 448 5184 g) give Toy.d == some yes)
    guard ((recursive (interact bounded (layout Toy.scheme 448 4800 g)) give Toy.d).isNone)
  recursive framed give Toy.d

#guard trial 0 4800 == some [true]
#guard trial 2 5184 == some [true]
#guard unpad (pad 4 []) == some []
#guard unpad (List.replicate 5 false) == none
#guard Move.sized 5 (pad 4 (List.replicate 5 false)) == none

end Matmul
end Constructions.Examples
