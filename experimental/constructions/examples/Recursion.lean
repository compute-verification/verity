module

public import security.Proofs.Protocols.Transfer
public import constructions.PearlPlus.Instance
public import constructions.Spot.Instance
public import constructions.ForcedReads.Sound
meta import security.Proofs.Protocols.Transfer
meta import constructions.PearlPlus.Instance
meta import constructions.Spot.Instance
meta import constructions.ForcedReads.Sound

/-! Run Pearl+, SPOT and forced reads directly, on a fixed schedule and
through a transparent outer proof. The inner graph is the same in each case. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Constructions.Examples
open Common Rounds

open Rounds.Protocol (bounded pad unpad)

namespace Reads
open ForcedReads

private def inner (S : Scheme) (passes : List (List Event)) (openingWords : Nat) :
    Protocol Ask (Fin 1) Unit (.publicCoin "prover" "verifier") :=
  Protocol.fixed (ForcedReads.messages S passes "prover" "verifier") (test S passes) fun
      | .commitment => S.widths.commitment
      | .index => S.widths.index
      | .digest => S.widths.digest
      | .opening => openingWords * S.widths.opening

end Reads

namespace Matmul
open PearlPlus Verity.Dataflow

private def layout (S : Scheme) (ticketBits openingBits : Nat)
    (g : Protocol Ask (Fin 1) (Fin 5) (.publicCoin "prover" "verifier" PoUWReply)) :
    Protocol Ask (Fin 1) Unit (.publicCoin "prover" "verifier") :=
  Protocol.fixed g (test S) fun
      | .ticket => ticketBits
      | .opening => openingBits

private def inner (S : Scheme) (challengeBits sampleBits ticketBits openingBits : Nat) :=
  PearlPlus.program S "prover" "verifier" challengeBits sampleBits
    |> expand Placed.body
    |> layout S ticketBits openingBits

end Matmul

-- Transparent outer argument for testing. Send each witness field
-- through a prover turn and have the verifier run Core's actual check.
-- This deliberately reveals the entire witness.
private def reveal {I : Inputs} (p v : Party) : Protocol.Outer I := fun s w check =>
  let send : Protocol I (Fin (s+1)) Unit :=
    .atom (.action (.ofFn p .none fun _ xs => some (xs (Fin.last s))))
  let fields := (send.map w).rewire fun (i,j) => Fin.addCases Sum.inl (fun _ => Sum.inr i) j
  let verify : Protocol I (Fin (s+w)) Unit := .atom (.action (.test v fun xs => check (xs.take s) (xs.drop s)))
  (verify.rewire (Fin.addCases (Sum.inl ∘ Sum.inl) (fun j => .inr (j,())))).comp fields.withInput

-- Only the recursive test needs blinding inputs. With the identity
-- commitment the verifier sees each reply and the randomness is unused.
private inductive Mask : Inputs where
  | atReply {p : Party} (i : Nat) : Mask p Message

private abbrev Request (I : Inputs) : Inputs := fun q α => I q α ⊕ Mask q α

private def agrees {I : Inputs} {p v : Party} (source : Protocol I (Fin 1) Unit (.publicCoin p v))
    (give : Provider I Id) (d : Message) (expected : Option Message) : Bool := Id.run do
  let inner : Protocol (Request I) (Fin 1) Unit (.publicCoin p v) :=
    source.mapActions (Protocol.Op.layout (fun q => .inl q) id)
  let .ok proof := inner |> recurse (fun i => .inr (.atReply i)) (fun _ m _ => m) (reveal p v)
    | return false
  let supply : Provider (Request I) Id := fun {_ _} req => match req with
    | .inl q => give q
    | .inr (.atReply _) => some []
  let run := fun {J : Inputs} (g : Protocol J (Fin 1) Unit) (inputs : Provider J Id) =>
    (runFlow (m := Id) g inputs (fun _ _ => ()) (fun _ => some d)) ()
  return run (Protocol.direct source) give == expected &&
    run (normalize source) give == expected && run proof supply == expected

namespace Sampling
open Spot.Toy

-- The first stage commits to a selection. The second narrows it to
-- two bits. A missing challenge must suppress the verdict on all paths.
private def source := Spot.spot Ask.work [inner, closing] select 8 fun _ => base
private def give (coin : Option Message) : Provider Ask Id := fun {_ _} req => match req with
  | .work => some ()
  | .coin => coin

#guard agrees source (give (some [false])) honest (some [true])
#guard agrees source (give (some [false])) (false :: honest.tail) (some [false])
#guard agrees source (give none) honest none

end Sampling

namespace Reads
open ForcedReads

-- The same two passes, run by the native prover and checked by normalization.
-- Each pass opens one triple. All other replies contain one word.
private def passes := [Toy.events, Toy.events]
private def source := inner Toy.scheme passes (openingWords := 3)

private def run (P : Execution.Strategy) : Option (Bool × Bool) := do
  let native ← passVerdict Toy.scheme passes P Toy.coin
  let ms ← (passTranscript Toy.scheme passes P Toy.coin).mapM id
  let replay := Normalize.schedule source
  return (native == [true], replay.decide ([] :: ms))

private def honestProver := honestPasses Toy.scheme passes Toy.plan
#guard run honestProver == some (true,true)
#guard run (fun h => (honestProver h).map fun m =>
  if h.length = 1 then word 64 0 else m) == some (false,false)

private def give (plan : Witness) : Provider Ask Id := fun {_ _} req => match req with
  | .coin _ w => some (word w 5)
  | .plan _ => some plan

-- Check the full route with a constant challenge tape. An unwritten
-- block makes the prover abort, which must survive recursion.
#guard agrees source (give Toy.plan) [] (some [true])
#guard agrees source (give {Toy.plan with index := fun _ => 9}) [] none

end Reads

namespace Matmul
open PearlPlus Verity.Dataflow

-- Add a local input to the ticket. Both replies now read two wires, yet
-- still use different widths. No new message or challenge is introduced.
private def extraInput {n : Nat} (op : Protocol.Op Ask (.publicCoin "prover" "verifier" PoUWReply) n) :
    Protocol Ask (Fin n) Unit (.publicCoin "prover" "verifier" PoUWReply) :=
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
example (S : Scheme) (challengeBits sampleBits ticketBits openingBits : Nat)
    (d c x r y : Message) (h : Log) :
    let replay := inner S challengeBits sampleBits ticketBits openingBits |> Normalize.schedule
    Accepted replay (fun _ => d) h →
    Recursion.Evidence.messages .raw replay.slots h = some [c,x,r,y] →
    c.length = challengeBits ∧ x.length = ticketBits ∧ r.length = sampleBits ∧
      y.length = openingBits ∧ accepts S d c x r y = true := by
  intro replay ok read
  obtain ⟨ms,raw,yes⟩ := ok
  have eq : ms = [c,x,r,y] := Option.some.inj (raw.symm.trans read)
  subst ms
  dsimp only [replay,inner,PearlPlus.program,ticketAndOpening,layout,Protocol.fixed,expand,
    Protocol.Op.placed,Placed.withInput,atom,withInput,Internal.splice,rewire,comp,mapActions] at yes
  change ((true && ((c.length == challengeBits) && (((x.length == ticketBits) && (true || _)) &&
    ((r.length == sampleBits) && (((y.length == openingBits) && (true || _)) && true))))) &&
      (true && ([accepts S d c x r y] == [true]))) = true at yes
  simpa [and_assoc] using yes

-- Two challenges following exactly the same ticket. Compare the native
-- verdict, exact-width replay and replay with the same public capacities.
private def trial (i length : Nat) : Option Message := do
  let sample := word 32 i
  let ticket ← Toy.work.form Toy.scheme Toy.c1
  let rows ← Toy.work.openings Toy.scheme Toy.c1 sample
  let result ← verdict Toy.scheme (saltBits := 32) (sampleBits := 32)
    (honest Toy.scheme Toy.work) Toy.d Toy.c1 sample
  let ticketBits := 448
  let openingBits := 5184
  let source := inner Toy.scheme (challengeBits := 32) (sampleBits := 32) ticketBits openingBits
  guard (result == [true] && rows.length == length)
  guard ((Normalize.schedule source).decide [Toy.d,Toy.c1,ticket,sample,rows] == (length == openingBits))
  let framed := source |> expand (implement bounded)
  let replay := Normalize.schedule framed
  let prefixMessages := [Toy.d, Toy.c1, pad ticketBits ticket, sample]
  guard (replay.decide (prefixMessages ++ [pad openingBits rows]))
  guard (!replay.decide (prefixMessages ++ [List.replicate (openingBits + 1) false]))
  let give : Provider Ask Id := fun {_ _} req => match req with
    | .salt _ => some Toy.c1
    | .sample _ => some sample
    | .work _ => some Toy.work
  if i == 2 then
    let g := PearlPlus.program Toy.scheme "prover" "verifier" 32 32
      |> expand Placed.body
      |> expand (implement extraInput)
    guard (g.actions.map (·.1) == [1,2,1,2])
    let live := Protocol.live g (test Toy.scheme)
    let out := runFlow (m := Id) live give (fun _ _ => ()) (fun _ => some Toy.d)
    guard (out () == some result)
    guard (agrees (layout Toy.scheme ticketBits openingBits g) give Toy.d (some result))
    let tooSmall := g |> layout Toy.scheme ticketBits (openingBits := 4800) |> expand (implement bounded)
    guard (agrees tooSmall give Toy.d none)
  guard (agrees framed give Toy.d (some result))
  return result

#guard trial 0 (length := 4800) == some [true]
#guard trial 2 (length := 5184) == some [true]

-- A refusal stops the exchange immediately. In particular, a missing ticket
-- blocks the second challenge, whereas a missing opening preserves the ticket.
private def prefixOf (P : Execution.Strategy) (c s : Message) :=
  (PearlPlus.run (program Toy.scheme "prover" "verifier" 32 32) P (test Toy.scheme) Toy.d c s).1.map Prod.fst

private def stopAfterTicket : Execution.Strategy
  | [[_]] => some []
  | _ => none

#guard prefixOf stopAfterTicket [] Toy.c2 == []
#guard prefixOf (fun _ => none) Toy.c1 Toy.c2 == ["verifier"]
#guard prefixOf stopAfterTicket Toy.c1 [] == ["verifier","prover"]
#guard prefixOf stopAfterTicket Toy.c1 Toy.c2 == ["verifier","prover","verifier"]
#guard ticketOf Toy.scheme 32 32 stopAfterTicket Toy.d Toy.c1 [] == some []
#guard verdict Toy.scheme 32 32 (fun _ => some []) Toy.d Toy.c1 Toy.c2 == some [false]
end Matmul

-- Check an arbitrary reply against y. The width must match and the
-- delimiter must decode to y. An all-zero string fails even for y = [].
example {I : Inputs} {p v : Party} {α : Type} (req : I p α)
    (f : α → (Fin 0 → Message) → Option Message) (n : Nat) (x y : Message) :
    let send := bounded (v := v) (.reply n req f)
    let check : Protocol I Unit Unit (.publicCoin p v) :=
      .letOp (.action (n := 1) (.compute fun args => [args 0 == y])) (fun _ => ()) (.ret Sum.inr)
    (Normalize.schedule (check.comp send)).decide [x] = true ↔ x.length = n+1 ∧ unpad x = some y := by
  intro send check
  let flag : Message := if (unpad x).isSome then [true] else []
  change ((true && ((x.length == n+1 && true) && true)) &&
    ((true && (!true || flag.length == 1)) && ([((unpad x).getD [] == y)] == [true]))) = true ↔ _
  cases h : unpad x <;> simp [flag,h]

#guard unpad (pad 4 []) == some []
#guard unpad (List.replicate 5 false) == none
#guard Message.sized 5 (pad 4 (List.replicate 5 false)) == none

end Constructions.Examples
