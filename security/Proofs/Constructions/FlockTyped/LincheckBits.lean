module

public import Proofs.Constructions.FlockTyped.Transmission
public import Proofs.Constructions.FlockTyped.LincheckProgram
public import Proofs.Constructions.FlockTyped.DeployedCodecs

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Linear
open Verity Verity.Dataflow Verity.Dataflow.Projection Endpoint Arithmetic
open Verity.Circuit.Program (interpret)
open _root_.Flock (F128)
open Deployed (numberCodec deployed_codecs)

local notation "bits" => Delivery.expand numberCodec.encode

/-- A public schedule for the entire round loop, independent of all
prover values and all challenges. -/
theorem bit_senders (n : Nat) (r : Fin n → F128) (q : Fin n → F128 × F128) :
    ((conversation n r q).flatMap bits).map Delivery.src =
      (List.replicate n (List.replicate 256 prover ++ List.replicate 128 verifier)).flatten := by
  have order (is : List (Fin n)) :
      (((is.flatMap fun i => exchange (q i) (r i)).flatMap bits).map Delivery.src) =
        (List.replicate is.length (List.replicate 256 prover ++ List.replicate 128 verifier)).flatten := by
    induction is with
    | nil => rfl
    | cons i is ih =>
      rw [List.flatMap_cons, List.flatMap_append, List.map_append, ih, List.length_cons,
        List.replicate_succ (n := is.length), List.flatten_cons]
      simp only [exchange, List.flatMap_cons, List.flatMap_nil, List.append_nil, List.map_append,
        Delivery.senders_expand deployed_codecs.long, ← List.append_assoc,
        List.replicate_append_replicate, Nat.reduceAdd]
  rw [conversation, order, List.length_finRange]

/-- Two evaluations and one challenge per round, including repeated
values. Only the round loop is counted here. -/
theorem bit_count (n : Nat) (r : Fin n → F128) (q : Fin n → F128 × F128) :
    ((conversation n r q).flatMap bits).length = n * 384 := by
  rw [Delivery.length_expand deployed_codecs.long]
  have count : ∀ is : List (Fin n), (is.flatMap fun i => exchange (q i) (r i)).length = is.length * 3 := by
    intro is
    induction is with
    | nil => rfl
    | cons i is ih =>
      rw [List.flatMap_cons, List.length_append, ih, List.length_cons]
      change 3 + _ = _
      omega
  rw [conversation, count, List.length_finRange]
  omega

/-- The order is derived by projecting the field program. For any
interruption, including between two bits of a field, the exact observed
trace is a prefix of the public encoding of the field transcript. -/
theorem bit_prefix (n : Nat) {net : Projection.Network (Instruction Gate GatesOnly) (source n) target}
    (built : projected n = some net) (c z : Nat → F128) (claim : F128) (r : Fin n → F128) (k : Nat) :
    let peers := Projection.start net (interpret eval) (fun _ => false) (input n c z claim r)
    let trace := (conversation n r (lincheckMessages n r c z)).flatMap bits
    let wire := fun l => (peers l).transmit numberCodec.encode (fun s => receiveFixed s numberCodec.decode 128)
    let senders := (List.replicate n (List.replicate 256 prover ++ List.replicate 128 verifier)).flatten
    (executePrefix wire (senders.take k)).1 = trace.take k := by
  intro peers trace wire senders
  rw [show senders = trace.map Delivery.src from (bit_senders n r (lincheckMessages n r c z)).symm]
  exact transmit_take (completed n built c z claim r) (reads_fixed deployed_codecs.long deployed_codecs.back) k

end Constructions.FlockTyped.Linear
