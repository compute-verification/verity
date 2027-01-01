module

public import Proofs.Constructions.FlockTyped.BitView
public import Proofs.Constructions.FlockTyped.BitCompleteness

@[expose] public section
set_option autoImplicit false
namespace Verity.Endpoint
theorem connect_return_log {L V A B C : Type} [DecidableEq L] (a b : L)
    (p : Endpoint L V A) (q : Endpoint L V B) (f : A → C) :
    (connect a b (p >>= fun x => .done (f x)) q).1 = (connect a b p q).1 := by
  rw [connect_bind_log]
  cases runAgainst a b p q with
  | none => exact List.append_nil _
  | some z => obtain ⟨x,r⟩ := z; cases r <;> exact List.append_nil _
end Verity.Endpoint

namespace Constructions.FlockTyped.Phase
open Verity Endpoint Rounds
variable {A : Type}

private theorem send_log (bs : Message) (p q : Endpoint Party Bool A)
    (ok : runAgainst verifier prover (sendAll prover bs) p = some ((),q)) :
    (connect verifier prover (sendAll prover bs) p).1 = bs.map (Prod.mk verifier) := by
  induction bs generalizing p with
  | nil => cases p <;> rfl
  | cons b bs ih =>
    cases p with
    | done | send => simp [sendAll,runAgainst] at ok
    | recv l k =>
      rw [sendAll,runAgainst] at ok
      split at ok
      · rename_i h
        rw [sendAll,connect,ite_eq_left ⟨h.1,h.2.1,h.2.2,rfl⟩]
        exact congrArg ((verifier,b) :: ·) (ih (k b) ok)
      · contradiction

private theorem receive_log (test : Message → Bool) (n : Nat) (xs m : Message)
    (p q : Endpoint Party Bool A)
    (ok : runAgainst verifier prover (receiveUntil test n xs) p = some (some m,q)) :
    xs.map (Prod.mk prover) ++ (connect verifier prover (receiveUntil test n xs) p).1 =
      m.map (Prod.mk prover) := by
  induction n generalizing p xs with
  | zero =>
    rw [receiveUntil,runAgainst] at ok
    split at ok
    · obtain ⟨hm,rfl⟩ := Prod.mk.inj (Option.some.inj ok)
      cases Option.some.inj hm
      cases p <;> simp [receiveUntil,connect]
    · simp at ok
  | succ n ih =>
    rw [receiveUntil] at ok ⊢
    split at ok
    · rename_i h
      rw [runAgainst] at ok
      obtain ⟨hm,rfl⟩ := Prod.mk.inj (Option.some.inj ok)
      cases Option.some.inj hm
      cases p <;> simp [h,connect]
    · rename_i h
      rw [ite_eq_right h]
      cases p with
      | done | recv => simp [runAgainst] at ok
      | send l b p =>
        rw [runAgainst] at ok
        split at ok
        · rename_i ready
          rw [connect,ite_eq_left ⟨ready.1,ready.2.1,ready.2.2,rfl⟩]
          simpa only [List.map_append,List.map_singleton,List.append_assoc,List.singleton_append]
            using ih (xs ++ [b]) p ok
        · contradiction

/-- The verifier's recorded messages recover the exact log of Core
transfers, even when the peer has more work after the last frame. -/
theorem bitReplies_log (ts : List Move) (fs : List (Message → Option Message))
    (limit : Nat) (ds ms : List Message) (p : Endpoint Party Bool A)
    (ok : bitReplies ts (fs.map fun f => receiveFrame f limit []) p ds = some ms) :
    (connect verifier prover (requestBits ts (fs.map fun f => receiveFrame f limit []) ds) p).1 =
      (Network.grouped ts ms ds).flatMap fun e => e.value.map (Prod.mk e.src) := by
  induction ts generalizing fs p ds ms with
  | nil => cases p <;> rfl
  | cons t ts ih =>
    cases t with
    | send =>
      cases fs with
      | nil => simp [bitReplies,requestBits,request,readFrames,runAgainst] at ok
      | cons f fs =>
        rw [List.map_cons,bitReplies_send] at ok
        split at ok
        · rename_i m q ran
          obtain ⟨rest,tail,rfl⟩ := Option.map_eq_some_iff.mp ok
          have got := receive_log _ limit [] m p q ran
          rw [List.map_cons,requestBits_send,connect_bind_log,ran]
          simp only [List.map_nil,List.nil_append] at got
          change (connect verifier prover (receiveFrame f limit []) p).1 = _ at got
          rw [got]
          simp only [connect_return_log,ih fs ds rest q tail]
          rfl
        · contradiction
    | draw n =>
      cases ds with
      | nil => simp [bitReplies,requestBits,request,readFrames,runAgainst] at ok
      | cons d ds =>
        rw [bitReplies_draw] at ok
        obtain ⟨⟨_,q⟩,ran,tail⟩ := Option.bind_eq_some_iff.mp ok
        rw [requestBits_draw,connect_bind_log,ran,send_log d p q ran]
        simp only [ih fs ds ms q tail]
        rfl


/-- One entry per transfer. A missing value denotes a prover bit. -/
def publicBit (e : Party × Bool) : Option Bool := if e.1 = prover then none else some e.2

theorem public_log_eq (ts : List Move) (ms ns ds : List Message)
    (same : ms.map List.length = ns.map List.length) :
    ((Network.grouped ts ms ds).flatMap fun e => e.value.map (Prod.mk e.src)).map publicBit =
      ((Network.grouped ts ns ds).flatMap fun e => e.value.map (Prod.mk e.src)).map publicBit := by
  induction ts generalizing ms ns ds with
  | nil => rfl
  | cons t ts ih =>
    cases t with
    | send =>
      cases ms with
      | nil => cases ns with
        | nil => rfl
        | cons => simp at same
      | cons m ms =>
        cases ns with
        | nil => simp at same
        | cons n ns =>
          obtain ⟨len,rest⟩ := List.cons.inj same
          have eq : (m.map (Prod.mk prover)).map publicBit = (n.map (Prod.mk prover)).map publicBit := by
            simp [Function.comp_def,publicBit,List.map_const',len]
          unfold Network.grouped
          simp only [weave,List.zipWith_cons_cons,List.flatMap_cons,List.map_append,eq]
          exact congrArg (_ ++ ·) (ih ms ns ds rest)
    | draw k =>
      cases ds with
      | nil => rfl
      | cons d ds =>
        unfold Network.grouped
        simp only [weave,List.zipWith_cons_cons,List.flatMap_cons,List.map_append]
        exact congrArg (_ ++ ·) (ih ms ns ds same)

end Constructions.FlockTyped.Phase
