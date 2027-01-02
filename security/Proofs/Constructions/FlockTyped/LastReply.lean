module

public import security.Proofs.Endpoint.Input
public import Proofs.Constructions.FlockTyped.SessionChecks
public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Endpoint Rounds
open _root_.Flock (F128)
private theorem field_empty {T : Type} (f : Format T) [h : Format.Framing f] (limit : Nat) :
    Frame.runCheck (h.test limit) (Frame.delivered limit []) = (f.codec.decode []).isSome := by
  rw [Frame.runCheck_eq,h.correct limit [] (by simp)]

private theorem vector_empty {T : Type} (f : Format T) (n : Nat) (h : f.read [] = none) :
    (f.vector (n+1)).read [] = none := by
  simp only [Format.vector,Format.readVector,h,Option.bind_none]

private theorem checks_nonempty (S : Constraints) (limit : Nat) :
    ∀ f ∈ (plainFraming S).tests ++ (maskedFraming S).tests,
      Frame.runCheck (f limit) (Frame.delivered limit []) = false := by
  dsimp +instances only [plainFraming,plainRepFrames,maskedFraming,maskedRepFrames,hiddenFrames,levelFrames,frontFrames,foldFrames,
    id,inferInstance,Format.Framed.map,Format.Framed.pair,Format.Framed.many,Format.Framed.one,Format.Framed.indexed]
  simp only [List.forall_mem_append,List.forall_mem_singleton,List.forall_mem_flatten,List.forall_mem_replicate,
    List.forall_mem_flatMap,field_empty]
  simp only [Format.fixedList,Format.fields_eq,Format.queries_eq,Format.maskedReply_eq]
  simp [Format.codec,Format.number,Format.fixed_read,Format.pair,Format.list,Frame.read_nil,
    Format.said,Format.wide,Format.map,Format.maskedOpenings,vector_empty]

/-- The two repetitions can be arbitrary. A successful exchange must
still deliver the last opening, even for ill-sized challenge lists. -/
private theorem twice_lastInput (S : Constraints) (limit : Nat) (points : LinkPoints F128 S)
    (first second : Endpoint Party Message Bool) (checks : List Frame.Check)
    (required : ∀ f ∈ checks, Frame.runCheck (f limit) (Frame.delivered limit []) = false) :
    let r := ((Network.twice numberCodec 128 S points first second).readFrames
      (fun _ reader => reader) (checks.map (Frame.receiveChecked prover limit)))
    LastInput prover r ∧ (fromInputs prover r []).join = none := by
  dsimp only
  let links := Format.vector (Format.vector (Format.number numberCodec 128) (24 + S.blocksLog)) 2
  let before : Endpoint Party Message Unit := .recv prover fun _ => .send prover (links.write points) <|
    first >>= fun _ => second >>= fun _ => .recv prover fun _ => .done ()
  let last : Unit → Endpoint Party Message Bool := fun _ => .recv prover fun _ => .done true
  have eq : Network.twice numberCodec 128 S points first second = (before >>= last) := by
    apply congrArg (Endpoint.recv prover)
    funext m
    apply congrArg (Endpoint.send prover (links.write points))
    change _ = ((first >>= fun _ => second >>= fun _ =>
      (.recv prover fun _ => .done () : Endpoint Party Message Unit)) >>= last)
    simp only [bind_assoc]
    rfl
  rw [eq]
  refine LastInput.readFrames_bind prover _ before last _ ?_
  intro _ gs sub
  cases gs with
  | nil => exact ⟨trivial,rfl⟩
  | cons r rs =>
    obtain ⟨f,mem,rfl⟩ := List.mem_map.mp (sub.subset (List.mem_cons_self ..))
    have empty := required f mem
    constructor
    · simp only [last,readFrames,Frame.receiveChecked]
      apply LastInput.after_input prover (sends_receiveUntil prover _ _ _)
      intro x
      cases x <;> exact trivial
    · cases limit <;> simp only [last,readFrames,Frame.receiveChecked,receiveUntil,empty,
        Bool.false_eq_true,↓reduceIte] <;> rfl

theorem session_lastInput (S : Constraints) (limit : Nat) (c : SessionCoins F128 S) :
    LastInput prover (projectedSession S limit c) := by
  unfold projectedSession sessionRequest Network.request
  refine (twice_lastInput S limit _ _ _ _ ?_).1
  exact fun f h => checks_nonempty S limit f (List.mem_append_left _ h)

theorem maskedSession_required (S : Constraints) (limit : Nat) (c : MaskedSessionCoins F128 S) :
    LastInput prover (projectedMaskedSession S limit c) ∧
      (fromInputs prover (projectedMaskedSession S limit c) []).join = none := by
  unfold projectedMaskedSession Network.maskedRequest
  apply twice_lastInput
  exact fun f h => checks_nonempty S limit f (List.mem_append_right _ h)

theorem maskedSession_lastInput (S : Constraints) (limit : Nat) (c : MaskedSessionCoins F128 S) :
    LastInput prover (projectedMaskedSession S limit c) :=
  (maskedSession_required S limit c).1

end Constructions.FlockTyped.Deployed
