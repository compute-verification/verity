module

public import Proofs.Constructions.EndpointInput
public import Proofs.Constructions.FlockTyped.ProjectedSession

public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Phase
open Verity Endpoint Rounds

/-- A nonempty final reply makes all preceding sends recoverable.
In particular refusing any challenge cannot look like a complete run. -/
theorem request_last (ts : List Move) (fs : List (Endpoint Party Bool (Option Message)))
    (ds : List Message) (nf : fs.length = sendCount ts) (nd : ds.length = drawCount ts)
    (f : Message → Option Message) (nonempty : f [] ≠ some []) (limit : Nat) :
    LastInput prover (requestBits (ts ++ [.send]) (fs ++ [receiveFrame f limit []]) ds) := by
  have split := requestBits_append ts [.send] fs [receiveFrame f limit []] ds [] nf nd
  rw [List.append_nil] at split
  rw [split,appendFrames]
  apply (LastInput.bind _ _ _ ?_).1
  intro x
  cases x with
  | none => exact ⟨trivial,rfl⟩
  | some ms =>
    simp only [requestBits_send,bind_assoc]
    constructor
    · apply LastInput.after_input prover (sends_receiveUntil prover _ _ _)
      intro x
      cases x <;> exact trivial
    · cases limit <;> simp only [receiveFrame,receiveUntil,decide_eq_true_eq,nonempty,↓reduceIte] <;> rfl

end Constructions.FlockTyped.Phase

namespace Constructions.FlockTyped.Deployed
open Verity Endpoint Rounds
open _root_.Flock (F128)

/-- Only the final frame must require input. Earlier frames and challenge
blocks may be empty. The result also covers a budget of zero. -/
private theorem final_frame {R C : Type} (p : Phase R C) (limit : Nat) (c : C) (fit : p.Fits c)
    (last : ∃ ts, p.turns = ts ++ [.send]) (f : Message → Option Message)
    (readers : ∃ fs, p.readers = fs ++ [f]) (nonempty : f [] ≠ some []) :
    LastInput prover (Phase.requestBits p.turns (p.frames limit) (p.draws c)) := by
  obtain ⟨ts,ht⟩ := last
  obtain ⟨fs,hf⟩ := readers
  have sizes := p.length_readers
  have counts := p.length_draws c fit
  rw [hf,ht] at sizes
  rw [ht] at counts
  rw [ht,Phase.frames,hf,List.map_append,List.map_cons,List.map_nil]
  apply Phase.request_last _ _ _ _ _ _ nonempty
  · simpa [sendCount_append,sendCount_send,show sendCount [] = 0 from rfl] using sizes
  · simpa [drawCount_append,drawCount_send,show drawCount [] = 0 from rfl] using counts

/-- Even an empty list of queries carries a length delimiter. -/
theorem session_lastInput (S : Constraints) (limit : Nat) (c : SessionCoins F128 S) (fit : c.Fit) :
    LastInput prover (projectedSession S limit c) := by
  rw [← session_endpoint S limit c fit,Phase.Checks.endpoint_eq]
  let f := fun xs => ((Format.queries digestCodec 512).read xs).map Prod.snd
  refine final_frame (sessionPhase numberCodec 128 digestCodec 512 S) limit c
    ((sessionPhase_fits ..).mpr fit) (twicePhase_last ..) f ?_ ?_
  · simp only [sessionPhase,twicePhase,Phase.readers,List.nil_append,← List.append_assoc]
    exact ⟨_,rfl⟩
  · simp [f,Format.queries_eq,Format.list,Frame.read_nil]

/-- The masked opening starts with the same length delimiter. -/
theorem maskedSession_lastInput (S : Constraints) (limit : Nat) (c : MaskedSessionCoins F128 S) (fit : c.Fit) :
    LastInput prover (projectedMaskedSession S limit c) := by
  rw [← masked_session_endpoint S limit c fit,Phase.Checks.endpoint_eq]
  let f := fun xs => ((Format.maskedReply numberCodec 128 digestCodec 512).read xs).map Prod.snd
  refine final_frame (maskedSessionPhase numberCodec 128 digestCodec 512 S) limit c
    ((maskedSessionPhase_fits ..).mpr fit) (twicePhase_last ..) f ?_ ?_
  · simp only [maskedSessionPhase,twicePhase,Phase.readers,List.nil_append,← List.append_assoc]
    exact ⟨_,rfl⟩
  · simp [f,Format.maskedReply_eq,Format.maskedOpenings,Format.map,Format.pair,
      Format.queries_eq,Format.list,Frame.read_nil]

end Constructions.FlockTyped.Deployed
