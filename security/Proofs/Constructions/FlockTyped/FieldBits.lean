module

public import Proofs.Constructions.FlockTyped.FieldDelivery
public import Proofs.Constructions.FlockTyped.PhaseDelivery
public import Proofs.Constructions.FlockTyped.Transmission

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Network
open Verity Endpoint Rounds
variable {E : Type} (c : Codec E) (bits : Nat) (pos : 0 < bits)
  (width : ∀ x, (c.encode x).length = bits) (back : ∀ x, c.decode (c.encode x) = some x)

private theorem expand_fields (a b : Nat) (xs : List E) :
    ((xs.map fun x => (⟨a,b,x⟩ : Delivery Nat E)).flatMap (Delivery.expand c.encode)) =
      (pack c xs).map fun x => ⟨a,b,x⟩ := by
  rw [List.flatMap_map, pack, List.map_flatMap]
  rfl

include width in
private theorem pack_length (xs : List E) : (pack c xs).length = xs.length * bits := by
  induction xs with
  | nil => simp [pack]
  | cons x xs ih =>
    change (c.encode x ++ pack c xs).length = _
    rw [List.length_append,width,ih,List.length_cons,Nat.succ_mul,Nat.add_comm]

/-- Keep every delivery and challenge bit, erasing just the prover payload. -/
def eraseReply (e : Delivery Nat Bool) : Delivery Nat Bool :=
  if e.src = Linear.prover then { e with value := false } else e

private theorem erase_packets (ts : List Move) (ms ds : List Message)
    (hm : ms.length = sendCount ts) (hd : ds.length = drawCount ts) :
    (packets Linear.prover Linear.verifier id id ts ms ds).map eraseReply =
      packets Linear.prover Linear.verifier id id ts (ms.map fun m => List.replicate m.length false) ds := by
  induction ts generalizing ms ds with
  | nil => rfl
  | cons t ts ih =>
    cases t with
    | send =>
      rw [sendCount_send] at hm
      rw [drawCount_send] at hd
      cases ms with
      | nil => simp at hm
      | cons m ms =>
        change ((m.map fun x => (⟨Linear.prover,Linear.verifier,x⟩ : Delivery Nat Bool)) ++
          packets Linear.prover Linear.verifier id id ts ms ds).map eraseReply = _
        rw [List.map_append,ih ms ds (Nat.succ.inj hm) hd]
        have eq : (m.map fun x => (⟨Linear.prover,Linear.verifier,x⟩ : Delivery Nat Bool)).map eraseReply =
            (List.replicate m.length false).map fun x => (⟨Linear.prover,Linear.verifier,x⟩ : Delivery Nat Bool) := by
          clear hm
          induction m with
          | nil => rfl
          | cons b m h => rw [List.length_cons,List.replicate_succ,List.map_cons,List.map_cons,h]; rfl
        rw [eq]
        rfl
    | draw w =>
      rw [sendCount_draw] at hm
      rw [drawCount_draw] at hd
      cases ds with
      | nil => simp at hd
      | cons d ds =>
        change ((d.map fun x => (⟨Linear.verifier,Linear.prover,x⟩ : Delivery Nat Bool)) ++
          packets Linear.prover Linear.verifier id id ts ms ds).map eraseReply = _
        rw [List.map_append,ih ms ds hm (Nat.succ.inj hd),List.map_map]
        rfl

include pos width back

/-- Splitting the mathematical messages into bits and encoding the individual
field deliveries give identical logs, including across empty challenges. -/
theorem fieldLog_bits (ts : List Move) (ms ds : List (List E))
    (hm : ms.length = sendCount ts) (hd : ds.length = drawCount ts) :
    (fieldLog c bits ts ms ds).flatMap (Delivery.expand c.encode) =
      packets Linear.prover Linear.verifier id id ts (ms.map (pack c)) (ds.map (pack c)) := by
  induction ts generalizing ms ds with
  | nil => rfl
  | cons t ts ih =>
    cases t with
    | send =>
      rw [sendCount_send] at hm
      rw [drawCount_send] at hd
      cases ms with
      | nil => simp at hm
      | cons m ms =>
        rw [field_send c bits pos width back, List.flatMap_append, expand_fields,
          ih ms ds (Nat.succ.inj hm) hd]
        rfl
    | draw w =>
      rw [sendCount_draw] at hm
      rw [drawCount_draw] at hd
      cases ds with
      | nil => simp at hd
      | cons d ds =>
        rw [field_draw c bits pos width back, List.flatMap_append, expand_fields,
          ih ms ds hm (Nat.succ.inj hd)]
        rfl

theorem FieldTrace.bitLog {R C : Type} {phase : Phase R C} {r : R} {ch : C}
    {sizes : List Nat} {log : List (Delivery Nat E)}
    (trace : FieldTrace c bits phase r ch sizes log) :
    log.flatMap (Delivery.expand c.encode) =
      packets Linear.prover Linear.verifier id id phase.turns (phase.messages r) (phase.draws ch) := by
  obtain ⟨ms,ds,hm,hd,_,msgs,draws,rfl⟩ := trace
  rw [← msgs,← draws]
  exact fieldLog_bits c bits pos width back _ _ _ hm hd

/-- The prover stream contains precisely the encoded replies, even
when the projected log has no delivery between consecutive replies. -/
theorem FieldTrace.stream {R C : Type} {phase : Phase R C} {r : R} {ch : C}
    {sizes : List Nat} {log : List (Delivery Nat E)}
    (trace : FieldTrace c bits phase r ch sizes log) :
    (log.flatMap fun e => if e.src == Linear.prover then c.encode e.value else []) =
      (phase.messages r).flatten := by
  have project (t : List (Delivery Nat E)) :
      (t.flatMap fun e => if e.src == Linear.prover then c.encode e.value else []) =
        (sentBy Linear.prover t).flatMap (fun e => c.encode e.2) := by
    induction t with
    | nil => rfl
    | cons e t ih =>
      by_cases h : Linear.prover = e.src
      · simp [sentBy, ← h] at ih ⊢; exact ih
      · simp [sentBy, h, Ne.symm h] at ih ⊢; exact ih
  rw [project]
  obtain ⟨ms,ds,hm,hd,_,msgs,_,rfl⟩ := trace
  unfold fieldLog
  rw [(packets_io Linear.prover Linear.verifier (by decide) _ _ _ _ _
    (by simpa using hm) (by simpa using hd)).2, ← msgs, List.flatMap_map, List.flatMap_map]
  have eq : (fun x => unpack c bits (pack c x)) = id := funext (unpack_pack c bits pos width back)
  rw [eq,List.flatMap_id]
  have join (ss : List (List E)) : ss.flatten.flatMap c.encode = (ss.map (pack c)).flatten := by
    induction ss with
    | nil => rfl
    | cons x xs ih => rw [List.flatten_cons,List.flatMap_append,ih,List.map_cons,List.flatten_cons]; rfl
  exact join ms

/-- Public sizes suffice to recover the order, direction and challenge
bits at every prefix. No reply value is an input to the right side. -/
theorem FieldTrace.publicPlan {R C : Type} {phase : Phase R C} {r : R} {ch : C}
    {sizes : List Nat} {log : List (Delivery Nat E)}
    (trace : FieldTrace c bits phase r ch sizes log) :
    (log.flatMap (Delivery.expand c.encode)).map eraseReply =
      packets Linear.prover Linear.verifier id id phase.turns
        (sizes.map fun n => List.replicate (n * bits) false) (phase.draws ch) := by
  obtain ⟨ms,ds,hm,hd,rfl,_,draws,rfl⟩ := trace
  rw [← draws, fieldLog_bits c bits pos width back _ _ _ hm hd,
    erase_packets _ _ _ (by simpa using hm) (by simpa using hd)]
  simp only [List.map_map,Function.comp_def,pack_length c bits width]

theorem FieldTrace.bits_framed {R C : Type} {phase : Phase R C} {r : R} {ch : C}
    {sizes : List Nat} {log : List (Delivery Nat E)}
    (trace : FieldTrace c bits phase r ch sizes log) :
    Framed Linear.prover phase.turns (phase.messages r) (phase.draws ch) (List.flatMap id)
      (readFields id (sizes.map (· * bits))) (log.flatMap (Delivery.expand c.encode)) := by
  obtain ⟨ms,ds,hm,hd,rfl,msgs,draws,rfl⟩ := trace
  rw [← msgs, ← draws, fieldLog_bits c bits pos width back _ _ _ hm hd]
  have h := Network.bits_framed Linear.prover Linear.verifier (by decide) phase.turns
    (ms.map (pack c)) (ds.map (pack c)) [] (by simpa using hm) (by simp [hd])
  simpa only [List.append_nil, List.map_map, Function.comp_def, pack_length c bits width,
    List.take_of_length_le (show (ds.map (pack c)).length ≤ drawCount phase.turns by simp [hd])] using h

end Constructions.FlockTyped.Network
