module
public import Proofs.Constructions.FlockTyped.InputFrames
public import Proofs.Constructions.FlockTyped.ReplySize

public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Phase
open Verity Endpoint Rounds

/-- The slices returned by the splitter account for the whole input
whenever each slice is a complete frame for its own reader. -/
private theorem flatten_split {fs : List (Message → Option Message)} {ms : List Message}
    (closed : List.Forall₂ Closed fs ms) {xs : Message} (ok : splitFrames fs xs = some ms) :
    xs = ms.flatten := by
  induction closed generalizing xs with
  | nil => cases xs <;> first | rfl | contradiction
  | @cons f m fs ms h _ ih =>
    rw [splitFrames] at ok
    obtain ⟨t,read,more⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨ns,split,eq⟩ := Option.bind_eq_some_iff.mp more
    have e : xs.take (xs.length - t.length) = m ∧ ns = ms := List.cons.inj (Option.some.inj eq)
    obtain ⟨rfl,rfl⟩ := e
    have r := h (xs.drop (xs.length - t.length))
    rw [List.take_append_drop,read,Option.some.injEq] at r
    rw [List.flatten_cons,← ih split]
    exact (List.take_append_drop _ xs).symm.trans (congrArg (_ ++ ·) r.symm)

theorem readStream_some {R C : Type} (p : Phase R C) (stable : p.Stable) (e : p.Exact)
    (xs : Message) (r : R) :
    p.readStream xs = some r ↔ ∃ ms, xs = ms.flatten ∧ p.reply.all ms = some r := by
  unfold readStream
  rw [Option.bind_eq_some_iff]
  apply exists_congr
  intro ms
  constructor
  · rintro ⟨split,read⟩
    have closed := stable.closed_prefix (List.append_nil _).symm (p.reply_frames e read).2
    exact ⟨flatten_split closed split,read⟩
  · rintro ⟨rfl,read⟩
    have closed := stable.closed_prefix (List.append_nil _).symm (p.reply_frames e read).2
    exact ⟨by simpa using splitFrames_eq closed [],read⟩

private theorem sizes_le {ms ns : List Message} (h : ms.map List.length = ns.map List.length)
    (k : Nat) : (∀ m ∈ ms, m.length ≤ k) ↔ ∀ n ∈ ns, n.length ≤ k := by
  simpa using congrArg (fun xs => ∀ x ∈ xs, x ≤ k) h

/-- Collecting a stream first and parsing once gives the very same
result as testing the current prefix after every bit. This includes
malformed input, partial frames, trailing bits and a public frame limit. -/
theorem input_reply {R C : Type} (p : Phase R C) (stable : p.Stable) (e : p.Exact)
    (limit : Nat) (c : C) (fit : p.Fits c) (xs : Message) (r : R) :
    ((fromInputs prover (requestBits p.turns (p.frames limit) (p.draws c)) xs).join.bind
      p.reply.all = some r) ↔ p.readStream xs = some r ∧ ∀ m ∈ p.messages r, m.length ≤ limit := by
  have eq (ms) := input_frames p.turns p.readers (p.draws c) limit xs ms stable.closed
    p.length_readers (p.length_draws c fit)
  rw [readStream_some p stable e]
  constructor
  · intro h
    obtain ⟨ms,run,read⟩ := Option.bind_eq_some_iff.mp h
    have hit : fromInputs prover (requestBits p.turns (p.frames limit) (p.draws c)) xs =
        some (some ms) := by
      cases z : fromInputs prover (requestBits p.turns (p.frames limit) (p.draws c)) xs <;>
        rw [z] at run
      · contradiction
      · exact congrArg some run
    obtain ⟨flat,_,within⟩ := (eq ms).mp hit
    exact ⟨⟨ms,flat,read⟩,(sizes_le (p.reply_sizes e read) limit).mp within⟩
  · rintro ⟨⟨ms,flat,read⟩,within⟩
    obtain ⟨sizes,all⟩ := p.reply_frames e read
    have run := (eq ms).mpr ⟨flat,all,(sizes_le sizes limit).mpr within⟩
    unfold frames
    rw [run]
    exact read

end Constructions.FlockTyped.Phase
