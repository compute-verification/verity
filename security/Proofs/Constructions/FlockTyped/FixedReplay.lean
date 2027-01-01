module

public import Proofs.Constructions.SplitLengths
public import Proofs.Constructions.FlockTyped.StreamInput

public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Phase
open Verity Endpoint Rounds

/-- If **passing** responses have public lengths, replay may cut the
prover stream at those offsets. It still checks all internal delimiters.
Rejected responses need no shape hypothesis. -/
theorem fixed_replay {R C : Type} (p : Phase R C) (stable : p.Stable) (e : p.Exact)
    (limit : Nat) (c : C) (fit : p.Fits c) (xs : Message)
    (check : R → Bool) (sizes : List Nat)
    (widths : ∀ r, check r = true → (p.messages r).map List.length = sizes) :
    ((fromInputs prover (requestBits p.turns (p.frames limit) (p.draws c)) xs).join.bind
      p.reply.all).any check = true ↔
    ((sizes.splitExact xs).bind p.reply.all).any check = true ∧
      ∀ n ∈ sizes, n ≤ limit := by
  rw [Option.any_eq_true,Option.any_eq_true]
  constructor
  · rintro ⟨r,hit,ok⟩
    obtain ⟨stream,bound⟩ := (input_reply p stable e limit c fit xs r).mp hit
    obtain ⟨ms,flat,read⟩ := (readStream_some p stable e xs r).mp stream
    have lens := (p.reply_sizes e read).trans (widths r ok)
    refine ⟨⟨r,Option.bind_eq_some_iff.mpr ⟨ms,(List.splitExact_eq_some ..).mpr ⟨flat,lens⟩,read⟩,ok⟩,?_⟩
    simpa [← widths r ok] using bound
  · rintro ⟨⟨r,hit,ok⟩,bound⟩
    obtain ⟨ms,split,read⟩ := Option.bind_eq_some_iff.mp hit
    have flat := ((List.splitExact_eq_some ..).mp split).1
    refine ⟨r,(input_reply p stable e limit c fit xs r).mpr ⟨?_,?_⟩,ok⟩
    · exact (readStream_some p stable e xs r).mpr ⟨ms,flat,read⟩
    · simpa [← widths r ok] using bound

end Constructions.FlockTyped.Phase
