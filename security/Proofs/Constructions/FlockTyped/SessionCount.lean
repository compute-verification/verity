module
public import Proofs.Constructions.FlockTyped.OpeningCount
public import Proofs.Constructions.FlockTyped.RepetitionDistribution

public section
set_option autoImplicit false
namespace Constructions.FlockTyped.FullSize
open Verity Common Rounds

variable {F : Type} {xs : List F} {bits : Nat} (h : FullSize xs bits)

theorem perm {ys : List F} (p : xs.Perm ys) (full : FullSize xs bits) : FullSize ys bits :=
  ⟨p.nodup_iff.mp full.1,p.length_eq.symm.trans full.2⟩

include h

theorem front_count (S : Constraints) :
    FullSize (frontCoinDraws xs S) (drawWidths (frontTurns S bits)).sum := by
  have count := (h.draws_count (S.m-13)).product (h.product ((h.draws_count (S.m-6)).product
    ((h.product h).product ((h.draws_count (S.kLog-6)).product
      (h.product (((h.draws_count 7).draws_count S.claims).product (h.draws_count S.claims)))))))
  simp only [frontTurns,phase,drawWidths_append,List.sum_append,width_rounds,drawWidths,
    List.sum_cons,List.sum_nil,Nat.add_zero]
  unfold frontCoinDraws
  convert count using 1
  all_goals try omega

theorem repetition_of_opening (S : Constraints) (sch : List Level) {n : Nat}
    (o : FullSize (everyOpening xs sch S) n) :
    FullSize (everyRepetition xs sch S) ((drawWidths (frontTurns S bits)).sum + n) := by
  refine perm (repetition_front_perm xs S _).symm ?_
  refine (h.front_count S).pair o (fun t r => frontCoins r t) ?_
  rintro ⟨a,b,c,⟨d,e⟩,f,g,h,i⟩ o ⟨a',b',c',⟨d',e'⟩,f',g',h',i'⟩ o' eq
  cases eq
  exact ⟨rfl,rfl⟩

theorem repetition_count (S : Constraints) :
    FullSize (everyRepetition xs (schedule S.m) S) (drawWidths (repetitionTurns S bits)).sum := by
  rw [repetitionTurns_eq,drawWidths_append,List.sum_append]
  exact h.repetition_of_opening S _ (h.opening_count S)

/-- Exactly one verifier challenge tuple per challenge tape. -/
theorem session_count (S : Constraints) :
    FullSize (everySession xs S) (drawWidths (sessionTurns S bits)).sum := by
  have one := h.repetition_count S
  have both := ((h.draws_count (24+S.blocksLog)).draws_count 2).product (one.product one)
  have total := both.map (fun p => (⟨p.1,p.2.1,p.2.2⟩ : SessionCoins F S))
    (by rintro ⟨a,b,c⟩ ⟨d,e,f⟩ eq;cases eq;rfl)
  rw [sessionTurns_eq]
  simpa only [everySession,Transfer.pairs,List.map_flatMap,List.map_map,Function.comp_def,
    drawWidths_append,List.sum_append,drawWidths,List.sum_nil,List.sum_cons,Nat.add_zero,
    Nat.mul_assoc,Nat.add_assoc] using total

end Constructions.FlockTyped.FullSize
