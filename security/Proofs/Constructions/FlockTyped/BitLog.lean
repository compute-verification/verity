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

/-- A smaller budget stops exactly after its last permitted bit. This
also holds for a stalled peer or a reply that never parses. -/
theorem receiveUntil_take (test : Message → Bool) (n k : Nat) (le : k ≤ n)
    (xs : Message) (p : Endpoint Party Bool A) :
    (connect verifier prover (receiveUntil test k xs) p).1 =
      (connect verifier prover (receiveUntil test n xs) p).1.take k := by
  induction k generalizing n xs p with
  | zero => cases p <;> simp [receiveUntil,connect]
  | succ k ih =>
    cases n with
    | zero => omega
    | succ n =>
      rw [receiveUntil,receiveUntil]
      split
      · cases p <;> simp [connect]
      · cases p with
        | done | recv => rfl
        | send l b q =>
          rw [connect,connect]
          split
          · simp only [List.take_succ_cons,ih n (Nat.le_of_succ_le_succ le)]
          · rfl

/-- Emit complete transfers until the first oversized reply. Even that
reply exposes its first k bits. No later challenge can cross the cut. -/
def frameLog (k : Nat) : List (Delivery Party Message) → List (Party × Bool)
  | [] => []
  | e :: es =>
    if e.src = prover ∧ k < e.value.length then (e.value.take k).map (Prod.mk prover)
    else e.value.map (Prod.mk e.src) ++ frameLog k es

/-- The verifier's recorded messages recover the exact log of Core
transfers, even when the peer has more work after the last frame. -/
theorem bitReplies_log (ts : List Move) (fs : List (Message → Option Message))
    (limit k : Nat) (le : k ≤ limit) (ds ms : List Message) (p : Endpoint Party Bool A)
    (ok : bitReplies ts (fs.map fun f => receiveFrame f limit []) p ds = some ms) :
    (connect verifier prover (requestBits ts (fs.map fun f => receiveFrame f k []) ds) p).1 =
      frameLog k (Network.grouped ts ms ds) := by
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
          rw [List.map_cons,requestBits_send,connect_bind_log]
          simp only [List.map_nil,List.nil_append] at got
          have taken := receiveUntil_take (fun a => decide (f a = some [])) limit k le [] p
          rw [got,← List.map_take] at taken
          change (connect verifier prover (receiveFrame f k []) p).1 = _ at taken
          rw [taken]
          change _ = frameLog k (⟨prover,verifier,m⟩ :: Network.grouped ts rest ds)
          rw [frameLog]
          by_cases fit : m.length ≤ k
          · have small := (receiveUntil_budget _ limit k le [] m p q).mpr ⟨ran,by simpa⟩
            change runAgainst verifier prover (receiveFrame f k []) p = _ at small
            rw [small,List.take_of_length_le fit,ite_eq_right (by simp [fit])]
            simp only [connect_return_log,ih fs ds rest q tail]
          · rw [ite_eq_left ⟨rfl,Nat.lt_of_not_ge fit⟩]
            cases h : runAgainst verifier prover (receiveFrame f k []) p with
            | none => exact List.append_nil _
            | some z =>
              obtain ⟨x,r⟩ := z
              cases x with
              | none => cases r <;> exact List.append_nil _
              | some y =>
                obtain ⟨large,bound⟩ := (receiveUntil_budget _ limit k le [] y p r).mp h
                change runAgainst verifier prover (receiveFrame f limit []) p = _ at large
                rw [ran] at large
                cases large
                exact (fit (by simpa using bound)).elim
        · contradiction
    | draw n =>
      cases ds with
      | nil => simp [bitReplies,requestBits,request,readFrames,runAgainst] at ok
      | cons d ds =>
        rw [bitReplies_draw] at ok
        obtain ⟨⟨_,q⟩,ran,tail⟩ := Option.bind_eq_some_iff.mp ok
        rw [requestBits_draw,connect_bind_log,ran,send_log d p q ran]
        simp only [ih fs ds ms q tail]
        change _ = frameLog k (⟨verifier,prover,d⟩ :: Network.grouped ts ms ds)
        rw [frameLog,ite_eq_right (fun h => (by decide : verifier ≠ prover) h.1)]



/-- One entry per transfer. A missing value denotes a prover bit. -/
def publicBit (e : Party × Bool) : Option Bool := if e.1 = prover then none else some e.2

theorem public_log_eq (k : Nat) (ts : List Move) (ms ns ds : List Message)
    (same : ms.map List.length = ns.map List.length) :
    (frameLog k (Network.grouped ts ms ds)).map publicBit =
      (frameLog k (Network.grouped ts ns ds)).map publicBit := by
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
          unfold Network.grouped
          simp only [weave,List.zipWith_cons_cons,frameLog,len]
          split
          · simp [Function.comp_def,publicBit,List.map_const',len]
          · rw [List.map_append,List.map_append]
            exact congrArg₂ List.append
              (by simp [Function.comp_def,publicBit,List.map_const',len]) (ih ms ns ds rest)
    | draw w =>
      cases ds with
      | nil => rfl
      | cons d ds =>
        unfold Network.grouped
        simp only [weave,List.zipWith_cons_cons,frameLog,
          show verifier ≠ prover by decide,false_and,ite_false,List.map_append]
        exact congrArg (_ ++ ·) (ih ms ns ds same)

end Constructions.FlockTyped.Phase
