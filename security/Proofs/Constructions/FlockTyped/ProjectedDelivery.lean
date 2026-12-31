module

public import Proofs.Constructions.FlockTyped.PhaseDelivery
public import security.Proofs.Structured

/-! Read a projected circuit using the phase's own parsers. The prover
starts from the same local input across all verifier challenges. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Network
open Verity Endpoint Rounds
open Verity.Circuit Verity.Circuit.Program
open Verity.Dataflow.Projection (Here startAt localValues)

variable {L V : Type} [DecidableEq L] {Op : Nat → Type} [GateCodec Op]
  {I O : Shape} {circuit : Circuit.Program Op I O} {location : Nat → Option L}
  {src : I.Pos → L} {dst : O.Pos → L}
  {net : Dataflow.Projection.Network (Instruction Op GatesOnly) src dst}
  (eval : ∀ {n}, Op n → (Fin n → V) → V) (test : V → Bool)
  (built : circuit.project? location src dst = some net)

include built

private theorem finished (x : I.Pos → V) {log : List (Delivery L V)}
    (plan : circuit.deliveryPlan location @eval test src dst x = log) :
    ∃ z : ∀ l, Here dst l → V,
      executePrefix (Dataflow.Projection.start net (interpret @eval) test x)
        (log.map Delivery.src) = (log,fun l => .done (z l)) := by
  let _ := O.order
  unfold Circuit.Program.project? at built
  subst log
  refine ⟨localValues dst ((circuit.graph.filterMapAnnotations location).run (m := Id) (interpret @eval) test x),
    executePrefix_iff.mpr ⟨⟨[],by simp,by simp⟩,fun _ _ => rfl,?_⟩⟩
  exact (Dataflow.project_execute_iff (interpret @eval) test built x _ _).mpr ⟨fun _ => rfl,rfl⟩

/-- The route can depend on the verifier's inputs. The prover receives
only its local wires. Any message that parses exactly is allowed. -/
theorem Records.projected {R C : Type} {sends : Prop} (p v : L) (ne : p ≠ v)
    (x : I.Pos → V) (z : Here src p → V) (fixed : localValues src x p = z)
    (reply challenge : Message → List V) (encode : List V → Message)
    (append : ∀ a b, encode (a ++ b) = encode a ++ encode b) (empty : encode [] = [])
    (phase : Phase R C) (b : phase.Backs sends) (stable : phase.Stable) (c : C) (fit : phase.Fits c)
    {ms : List Message} (ok : List.Forall₂ (fun f m => f m = some []) phase.readers ms)
    (back : ∀ m ∈ ms, encode (reply m) = m)
    (plan : circuit.deliveryPlan location @eval test src dst x =
      packets p v reply challenge phase.turns ms (phase.draws c)) :
    Records (A := fun l => Here dst l → V) p phase.turns (List.flatMap challenge)
      (fun i ys => readBits phase.readers i (encode (ys.map Prod.snd))) phase.reply
      (startAt net p (interpret @eval) test z) (phase.draws c) (phase.reply.all ms) := by
  subst z
  obtain ⟨_,ran⟩ := finished @eval test built x plan
  exact Records.parsed p v ne reply challenge encode append empty phase b stable c fit ok back ran

/-- The circuit ends before the next reply parses. Since no sends remain,
only the delivered fragment must fail to parse. A paused circuit with a
pending send instead requires the residual check in `Records.unreadable`. -/
theorem Records.projectedStopped {R C : Type} {sends : Prop} (p v : L) (ne : p ≠ v)
    (x : I.Pos → V) (z : Here src p → V) (fixed : localValues src x p = z)
    (reply challenge : Message → List V) (encode : List V → Message)
    (append : ∀ a b, encode (a ++ b) = encode a ++ encode b) (empty : encode [] = [])
    (phase : Phase R C) (b : phase.Backs sends) (stable : phase.Stable) (c : C) (fit : phase.Fits c)
    (pre post : List Move) (turn : phase.turns = pre ++ .send :: post)
    (fs : List (Message → Option Message)) (next : Message → Option Message)
    (later : List (Message → Option Message)) (split : phase.readers = fs ++ next :: later)
    {ms : List Message} (hm : ms.length = sendCount pre)
    (ok : List.Forall₂ (fun f m => f m = some []) fs ms)
    (back : ∀ m ∈ ms, encode (reply m) = m)
    (fragment : List (Delivery L V)) (quiet : receivedBy p fragment = [])
    (plan : circuit.deliveryPlan location @eval test src dst x =
      packets p v reply challenge pre ms ((phase.draws c).take (drawCount pre)) ++ fragment)
    (fail : next (encode ((sentBy p fragment).map Prod.snd)) = none) :
    Records (A := fun l => Here dst l → V) p phase.turns (List.flatMap challenge)
      (fun i ys => readBits phase.readers i (encode (ys.map Prod.snd))) phase.reply
      (startAt net p (interpret @eval) test z) (phase.draws c) none := by
  subst z
  obtain ⟨_,ran⟩ := finished @eval test built x plan
  refine Records.unreadable p v ne reply challenge encode append empty phase b c fit pre post turn
    fs next later split hm (stable.closed_prefix split ok) back fragment quiet ran ?_
  simpa only [repliesTo,List.append_nil] using fail

end Constructions.FlockTyped.Network
