module

public import Proofs.Constructions.EndpointInput
public import Proofs.Constructions.FlockTyped.BitCompleteness

public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Phase
open Verity Endpoint Rounds

private theorem from_frame (f : Message → Option Message) (stable : ∀ m, f m = some [] → Closed f m)
    (limit : Nat) (xs bs m : Message) :
    fromInputs prover (receiveFrame f limit xs) bs = some (some m) ↔
      m = xs ++ bs ∧ bs.length ≤ limit ∧ f m = some [] := by
  induction limit generalizing xs bs with
  | zero =>
    cases bs with
    | nil => simp [receiveFrame,receiveUntil,fromInputs,ite_eq_iff]; grind
    | cons => simp [receiveFrame,receiveUntil,fromInputs]
  | succ n ih =>
    rw [receiveFrame,receiveUntil]
    split
    · rename_i e
      have ok := of_decide_eq_true e
      cases bs with
      | nil => simp [fromInputs,eq_comm]; grind
      | cons v vs =>
        simp only [fromInputs,reduceCtorEq,false_iff]
        rintro ⟨rfl,_,h⟩
        rw [stable xs ok _] at h
        cases h
    · rename_i e
      cases bs with
      | nil =>
        simp only [fromInputs,reduceCtorEq,false_iff,List.append_nil]
        rintro ⟨rfl,_,h⟩
        simp [h] at e
      | cons v vs =>
        rw [fromInputs,ite_eq_left rfl]
        simpa [receiveFrame,List.append_assoc] using ih (xs ++ [v]) vs

private theorem from_challenge {X : Type} (xs bs : Message) (p : Endpoint Party Bool X) :
    fromInputs prover (sendAll prover xs >>= fun _ => p) bs = fromInputs prover p bs := by
  induction xs with
  | nil => rfl
  | cons v vs ih =>
    change fromInputs prover (.send prover v (sendAll prover vs >>= fun _ => p)) bs = _
    rw [fromInputs,ite_eq_left rfl,ih]


private theorem input_cons (ts : List Move) (fs : List (Endpoint Party Bool (Option Message)))
    (ds : List Message) (f : Message → Option Message) (stable : ∀ m, f m = some [] → Closed f m)
    (limit : Nat) (bs : Message) (ms : List Message) :
    fromInputs prover (requestBits (.send :: ts) (receiveFrame f limit [] :: fs) ds) bs =
      some (some ms) ↔
    ∃ m ns rest, ms = m :: ns ∧ bs = m ++ rest ∧ m.length ≤ limit ∧ f m = some [] ∧
      fromInputs prover (requestBits ts fs ds) rest = some (some ns) := by
  rw [requestBits_send,fromInputs_bind]
  constructor
  · rintro ⟨_|m,u,v,h,read,more⟩
    · cases v <;> cases more
    · obtain ⟨rfl,fit,ok⟩ := (from_frame f stable limit [] u m).mp read
      obtain ⟨_|ns,w,z,e,run,done⟩ := (fromInputs_bind _ _ _ _ _).mp more
      · cases z <;> cases done
      · cases z
        · cases done
          rw [List.append_nil] at e
          subst v
          exact ⟨m,ns,w,rfl,h,fit,ok,run⟩
        · contradiction
  · rintro ⟨m,ns,rest,rfl,rfl,fit,ok,run⟩
    refine ⟨some m,m,rest,rfl,(from_frame f stable limit [] m m).mpr ⟨rfl,fit,ok⟩,?_⟩
    exact (fromInputs_bind _ _ _ _ _).mpr ⟨some ns,rest,[],(List.append_nil _).symm,run,rfl⟩

theorem input_frames (ts : List Move) (fs : List (Message → Option Message))
    (ds : List Message) (limit : Nat) (bs : Message) (ms : List Message)
    (stable : ∀ f ∈ fs, ∀ m, f m = some [] → Closed f m)
    (nf : fs.length = sendCount ts) (nd : ds.length = drawCount ts) :
    fromInputs prover (requestBits ts (fs.map fun f => receiveFrame f limit []) ds) bs =
      some (some ms) ↔
    bs = ms.flatten ∧ List.Forall₂ (fun f m => f m = some []) fs ms ∧
      ∀ m ∈ ms, m.length ≤ limit := by
  induction ts generalizing fs ds bs ms with
  | nil =>
    have empty : fs = [] := List.length_eq_zero_iff.mp nf
    subst fs
    change fromInputs prover (.done (some [])) bs = _ ↔ _
    cases bs <;> cases ms <;> simp [fromInputs]
  | cons t ts ih =>
    cases t with
    | draw n =>
      rw [drawCount_draw] at nd
      cases ds with
      | nil => simp at nd
      | cons d ds =>
        rw [requestBits_draw,from_challenge]
        exact ih fs ds _ _ stable nf (Nat.succ.inj nd)
    | send =>
      rw [sendCount_send] at nf
      cases fs with
      | nil => simp at nf
      | cons f fs =>
        simp only [List.forall_mem_cons] at stable
        rw [List.map_cons,input_cons _ _ _ f stable.1]
        simp only [ih fs ds _ _ stable.2 (Nat.succ.inj nf) nd]
        cases ms <;> simp; grind

end Constructions.FlockTyped.Phase
