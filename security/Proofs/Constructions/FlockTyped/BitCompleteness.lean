module
public import Proofs.Constructions.FlockTyped.BitChannel
public import Proofs.Constructions.FlockTyped.PhaseDelivery
public import Proofs.Constructions.FlockTyped.FixedPlan

public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Phase
open Verity Endpoint Rounds

private theorem answerTo_widths (ts : List Move) (ds es : List Message)
    (same : ds.map List.length = es.map List.length)
    (reply : Nat → Message → Option Message) (i : Nat) (bs : Message) :
    answerTo verifier reply (request ts ds) i bs =
      answerTo verifier reply (request ts es) i bs := by
  induction ts generalizing ds es i bs with
  | nil => rfl
  | cons t ts ih =>
    cases t with
    | send =>
      rw [request,request,answerTo,answerTo]
      cases reply i bs <;> simp only [ih ds es same]
    | draw =>
      cases ds <;> cases es <;> simp at same
      · rfl
      · rename_i d ds e es
        simp only [request,answerTo,same.1,ih ds es same.2]

/-- Live delivery and replay use the same first complete prefix. -/
private theorem frame_complete {R C : Type} {phase : Phase R C} {ms : List Message}
    (stable : phase.Stable) (ok : List.Forall₂ (fun f m => f m = some []) phase.readers ms)
    {limit : Nat} {reader : Endpoint Party Bool (Option Message)} {m : Message}
    (mem : (reader,m) ∈ (phase.frames limit).zip ms) :
    ∃ test, reader = receiveUntil prover test limit [] ∧
      ∀ i, i ≤ m.length → (test (m.take i) = true ↔ i = m.length) := by
  rw [frames,List.zip_map_left] at mem
  obtain ⟨⟨f,msg⟩,pair,eq⟩ := List.mem_map.mp mem
  obtain ⟨rfl,rfl⟩ := Prod.mk.inj eq
  refine ⟨fun m => decide (f m = some []),rfl,?_⟩
  simp only [decide_eq_true_eq]
  exact first_complete (stable.closed _ (List.of_mem_zip pair).1) ((List.forall₂_iff_zip.mp ok).2 pair)

/-- Once the frames are known, replay only needs the bits and the budget. -/
theorem fromInputs_frames {R C : Type} {phase : Phase R C} {c : C} {ms : List Message}
    (stable : phase.Stable) (fit : phase.Fits c)
    (ok : List.Forall₂ (fun f m => f m = some []) phase.readers ms) (limit : Nat) (xs : Message) :
    fromInputs prover (requestBits phase.turns (phase.frames limit) (phase.draws c)) xs =
      some (some ms) ↔ xs = ms.flatten ∧ ∀ m ∈ ms, m.length ≤ limit := by
  refine fromInputs_readFrames prover (phase.template c) (fun _ r => r) (fun m => m.length ≤ limit)
    (phase.frames limit) xs ms (request_total _ _ ms (phase.length_draws c fit)
      (ok.length_eq.symm.trans phase.length_readers)) (by rw [frames,List.length_map,ok.length_eq]) ?_
  intro reader m mem u
  obtain ⟨test,rfl,first⟩ := frame_complete stable ok mem
  rw [fromInputs_receiveUntil verifier_ne_prover,and_iff_left first]

/-- The public template fixes widths. The live reply is tested only
on prefixes of the verifier's actual request. -/
theorem bitReplies_honest {R C : Type} (phase : Phase R C) (limit : Nat)
    (p q : Endpoint Party Message Bool) (c z : C)
    (reply : Nat → Message → Option Message) (ms : List Message)
    (actual : p.fragment = (phase.template c).fragment)
    (publicReq : q.fragment = (phase.template z).fragment)
    (stable : phase.Stable) (back : phase.Backs False) (fit : phase.Fits c) (zero : phase.Fits z)
    (ok : List.Forall₂ (fun f m => f m = some []) phase.readers ms)
    (fits : ∀ m ∈ ms, m.length ≤ limit)
    (answers : ∀ rs : List Message, rs.length < ms.length →
      reply rs.length ((p.repliesTo rs).flatMap Prod.snd) = ms[rs.length]?) :
    (runAgainst verifier prover (requestBits phase.turns (phase.frames limit) (phase.draws c))
      (answerTo verifier reply q 0 [])).bind Prod.fst = some ms := by
  rw [← answerTo_fragment,publicReq,answerTo_fragment,template,
    answerTo_widths _ _ _ ((phase.widths back z zero).trans (phase.widths back c fit).symm)]
  have count := ok.length_eq.symm.trans phase.length_readers
  refine readFrames_answerTo verifier prover (fun _ r => r) verifier_ne_prover
    (phase.template c) (phase.frames limit) ms reply
    (request_total _ _ ms (phase.length_draws c fit) count)
    (by rw [frames,List.length_map,ok.length_eq]) ?_ ?_
  · intro reader m mem r
    obtain ⟨test,rfl,first⟩ := frame_complete stable ok mem
    exact (receiveUntil_iff verifier_ne_prover _ _ _ _ _).mpr ⟨rfl,fits _ (List.of_mem_zip mem).2,first⟩
  · intro rs _ lt
    rw [← repliesTo_fragment,← actual,repliesTo_fragment]
    exact answers rs lt

end Constructions.FlockTyped.Phase
