module

public import Proofs.Constructions.FlockTyped.SessionChecks
public import Proofs.Constructions.FlockTyped.BitChannel
public import Proofs.Constructions.FlockTyped.FieldBits

/-! A fixed-width verifier can follow the projected delivery order directly.
It takes all incoming bits from the peer, including replies that disagree
with the run used to calculate the order. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Phase
open Verity Endpoint Rounds

private theorem fixed_suffix (f : Message → Bool) (limit n : Nat) (xs : Message) :
    receiveUntil f limit xs = receiveFixed prover (fun ys => some (xs ++ ys)) n ↔
    n ≤ limit ∧ ∀ ys : Message, ys.length ≤ n → (f (xs ++ ys) = true ↔ ys.length = n) := by
  induction n generalizing limit xs with
  | zero =>
    cases limit <;> cases h : f xs <;>
      simp [receiveUntil, receiveFixed, h]
  | succ n ih =>
    cases limit with
    | zero => simp [receiveUntil, receiveFixed]
    | succ limit =>
      rw [receiveUntil,receiveFixed]
      split
      · rename_i h
        refine iff_of_false (by simp) ?_
        intro ⟨_,all⟩
        have := all [] (by simp)
        simp [h] at this
      · rename_i h
        rw [Endpoint.recv.injEq, and_iff_right rfl, funext_iff]
        have step (b : Bool) := ih limit (xs ++ [b])
        simp only [List.append_assoc, List.singleton_append] at step
        simp only [step]
        constructor
        · intro all
          refine ⟨Nat.succ_le_succ (all false).1, ?_⟩
          rintro (_ | ⟨b,bs⟩) fit
          · simp [h]
          · simpa using (all b).2 bs (by simpa using fit)
        · rintro ⟨fit,all⟩ b
          refine ⟨Nat.le_of_succ_le_succ fit, ?_⟩
          intro bs len
          simpa using all (b :: bs) (by simpa using len)

/-- Exact criterion for replacing a parser by a fixed receive, including
its behavior on arbitrary bit strings and at every interruption. -/
theorem receiveUntil_fixed_iff (f : Message → Bool) (limit n : Nat) :
    receiveUntil f limit [] = receiveFixed prover some n ↔
    n ≤ limit ∧ ∀ m : Message, m.length ≤ n → (f m = true ↔ m.length = n) := by
  simpa using fixed_suffix f limit n []

/-- A list of fixed-width items still needs a parser. The first bit
may terminate an empty list or begin a nonempty length. -/
theorem block_ne_fixed (w limit n : Nat) :
    receiveFrame (Frame.skipBlock w) limit [] ≠ receiveFixed prover some n := by
  intro eq
  have all := ((receiveUntil_fixed_iff _ _ _).mp eq).2
  cases n with
  | zero => simpa [Frame.skipBlock, Frame.read_nil] using all [] (by simp)
  | succ n =>
    have short := all [false] (by simp)
    have more := all [true] (by simp)
    simp [Frame.skipBlock, Frame.read_stop] at short
    simp [Frame.skipBlock, Frame.read_more, Frame.read_nil, short] at more

end Constructions.FlockTyped.Phase

namespace Constructions.FlockTyped.Network
open Verity Endpoint Rounds Phase

variable {A : Type}
local notation "Peer" => Endpoint Party Bool A
local notation "Plan" => List (Delivery Nat Bool)

/-- The verifier's side of a two-party delivery plan, with a continuation
on the incoming stream. No received value is fixed by the plan. -/
def receivePlan : Plan → (Message → Peer) → Peer
  | [], k => k []
  | e :: es, k =>
    if e.src = Linear.prover then
      .recv prover fun b => receivePlan es (fun bs => k (b :: bs))
    else .send prover e.value (receivePlan es k)

private theorem plan_draw (d : Message) (es : Plan) (k : Message → Peer) :
    receivePlan ((d.map fun x => ⟨Linear.verifier,Linear.prover,x⟩) ++ es) k =
      (sendAll prover d >>= fun _ => receivePlan es k) := by
  induction d with
  | nil => rfl
  | cons b bs ih =>
    rw [List.map_cons,List.cons_append,receivePlan,ite_eq_right (show Linear.verifier ≠ Linear.prover by decide),ih]
    rfl

private theorem plan_reply (xs m : Message) (es : Plan) (k : Message → Peer)
    (f : Option Message → Peer)
    (cont : ∀ a, f (some a) = receivePlan es (fun ys => k (a ++ ys))) :
    (receiveFixed prover (fun ys => some (xs ++ ys)) m.length >>= f) =
      receivePlan ((m.map fun b => ⟨Linear.prover,Linear.verifier,b⟩) ++ es)
        (fun ys => k (xs ++ ys)) := by
  induction m generalizing xs with
  | nil => simpa [receiveFixed,show ∀ a, (Endpoint.done a >>= f) = f a from fun _ => rfl] using cont xs
  | cons b bs ih =>
    simp only [List.length_cons,receiveFixed,List.map_cons,List.cons_append,receivePlan,ite_true]
    apply congrArg (Endpoint.recv prover)
    funext x
    simpa only [List.append_assoc,List.singleton_append] using! ih (xs ++ [x])

def fixedFrames (limit : Nat) (ms : List Message) :=
  ms.map fun m => receiveChecked limit (Frame.checkWidth m.length)

theorem request_plan (ts : List Move) (ms ds : List Message) (limit : Nat)
    (hm : ms.length = sendCount ts) (hd : ds.length = drawCount ts)
    (fit : ∀ m ∈ ms, m.length ≤ limit) (k : Option Message → Peer) :
    (requestBits ts (fixedFrames limit ms) ds >>= fun a => k (a.map List.flatten)) =
      receivePlan (packets Linear.prover Linear.verifier id id ts ms ds) (fun ys => k (some ys)) := by
  induction ts generalizing ms ds k with
  | nil => rfl
  | cons t ts ih =>
    cases t with
    | draw w =>
      rw [sendCount_draw] at hm
      rw [drawCount_draw] at hd
      cases ds with
      | nil => simp at hd
      | cons d ds =>
        rw [requestBits_draw,bind_assoc,ih ms ds hm (Nat.succ.inj hd) fit]
        exact (plan_draw d _ _).symm
    | send =>
      rw [sendCount_send] at hm
      rw [drawCount_send] at hd
      cases ms with
      | nil => simp at hm
      | cons m ms =>
        rw [fixedFrames,List.map_cons,requestBits_send,bind_assoc,receiveChecked]
        rw [receiveUntil_eq _ (fun a => decide (a.length = m.length)) _ _ (by
          intro a h
          rw [Frame.runCheck_eq,Frame.checkWidth_eq _ _ _ (by simpa using h)])]
        rw [(receiveUntil_fixed_iff _ _ m.length).mpr ⟨fit m (by simp), by simp⟩]
        refine plan_reply [] m
          (packets Linear.prover Linear.verifier id id ts ms ds) (fun a => k (some a)) _ ?_
        intro a
        dsimp only
        rw [bind_assoc]
        have go := ih ms ds (Nat.succ.inj hm) hd (fun y h => fit y (by simp [h]))
          (fun r => k (r.map (a ++ ·)))
        convert go using 1
        apply congrArg (fun g : Option (List Message) → Peer => requestBits ts (fixedFrames limit ms) ds >>= g)
        funext r
        cases r <;> rfl
        rfl

/-- The endpoint is determined by the projected plan alone, whenever the
checks only test widths and the public budget accommodates every frame. -/
theorem FieldTrace.endpoint {E R C : Type} (c : Codec E) (bits : Nat) (pos : 0 < bits)
    (width : ∀ x, (c.encode x).length = bits) (back : ∀ x, c.decode (c.encode x) = some x)
    {phase : Phase R C} {r : R} {ch : C} {sizes : List Nat} {log : List (Delivery Nat E)}
    (trace : FieldTrace c bits phase r ch sizes log)
    (checks : Phase.Checks phase)
    (fixed : checks.tests = sizes.map fun n => Frame.checkWidth (n * bits))
    (limit : Nat) (fit : ∀ n ∈ sizes, n * bits ≤ limit) (k : Option Message → Peer) :
    (checks.endpoint limit ch >>= fun a => k (a.map List.flatten)) =
      receivePlan (log.flatMap (Delivery.expand c.encode)) (fun ys => k (some ys)) := by
  obtain ⟨ms,ds,hm,hd,rfl,_,draws,rfl⟩ := trace
  rw [Checks.endpoint, ← draws, fieldLog_bits c bits pos width back _ _ _ hm hd]
  have h : checks.tests.map (receiveChecked limit) = fixedFrames limit (ms.map (pack c)) := by
    rw [fixed,fixedFrames]
    simp only [List.map_map,Function.comp_def,pack_length c bits width]
  rw [h]
  apply request_plan _ _ _ _ (by simpa using hm) (by simpa using hd)
  intro m mem
  obtain ⟨xs,hxs,rfl⟩ := List.mem_map.mp mem
  rw [pack_length c bits width]
  exact fit xs.length (List.mem_map_of_mem hxs)

end Constructions.FlockTyped.Network
