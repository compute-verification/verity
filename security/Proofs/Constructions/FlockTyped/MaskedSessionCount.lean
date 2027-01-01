module
public import Proofs.Constructions.FlockTyped.SessionCount
public import Proofs.Constructions.FlockTyped.MaskedCompleteness
public import Proofs.Constructions.FlockTyped.MaskedDrawsBack

public section
set_option autoImplicit false
namespace Constructions.FlockTyped.FullSize
open Verity Common Rounds

variable {F : Type} {xs : List F} {bits : Nat} (h : FullSize xs bits)
include h

theorem inner_count : FullSize (everyInner xs)
    (bits + (10*bits + (bits + innerQueries*bits))) := by
  have all := h.product ((h.sequences 10).product (h.product (h.sequences innerQueries)))
  simpa only [everyInner,Transfer.pairs,List.map_flatMap,List.map_map,Function.comp_def] using
    all.map (fun t => (⟨t.1,t.2.1,t.2.2.1,t.2.2.2⟩ : InnerCoins F))
      (by rintro ⟨a,b,c,d⟩ ⟨e,f,g,k⟩ eq; cases eq; rfl)

/-- After accounting for the first query count, masking adds just two
wide challenges and the inner argument to each repetition. -/
theorem masked_repetition_count (S : Constraints) :
    FullSize (maskedDraws xs S) (drawWidths (maskedRepetitionTurns S bits)).sum := by
  let m := S.m
  let l := levelsAt m - 1
  let rest := (List.range' 1 (levelsAt m - 2)).flatMap fun i => laneTurns m i bits ++ foldTurns m i bits
  have o := h.opening_count_at S (hiddenSchedule m) (hiddenQueries m)
    (length_hiddenSchedule m) (hiddenSchedule_zero m) (hiddenSchedule_succ m)
  have all := (h.repetition_of_opening S _ o).product ((h.wides_count.product h.wides_count).product h.inner_count)
  have count := all.map (fun p => (⟨p.1,p.2.1,p.2.2⟩ : MaskedCoins F S))
    (by rintro ⟨a,b,c⟩ ⟨d,e,f⟩ eq; cases eq; rfl)
  have turns : maskedRepetitionTurns S bits = .send :: (frontTurns S bits ++
      ((.draw ((m-7)*bits) :: .send :: .draw bits :: .send :: (laneTurns m 0 bits ++
        (.send :: .draw (2*bits) :: .draw (2*bits) ::
        (closeTurns (hiddenQueries m) (levelAt m 1).cols bits ++
          (rest ++ (laneTurns m l bits ++ lastTurns m bits)))))) ++
      [.send,.draw bits,.send,.draw (10*bits),.send,.draw bits,.send,.draw (innerQueries*bits)])) := by
    rw [maskedRepetitionTurns_eq]
    rfl
  rw [turns]
  convert count using 1
  · simp only [maskedDraws,Transfer.pairs,List.map_flatMap,List.map_map,Function.comp_def,m]
  · simp only [m,l,rest,drawWidths_append,List.sum_append,drawWidths,List.sum_cons,List.sum_nil]
    omega

theorem masked_session_count (S : Constraints) :
    FullSize (everyMaskedSession xs S) (drawWidths (maskedSessionTurns S bits)).sum := by
  have one := h.masked_repetition_count S
  have both := ((h.draws_count (24+S.blocksLog)).draws_count 2).product (one.product one)
  have total := both.map (fun p => (⟨p.1,p.2.1,p.2.2⟩ : MaskedSessionCoins F S))
    (by rintro ⟨a,b,c⟩ ⟨d,e,f⟩ eq; cases eq; rfl)
  rw [maskedSessionTurns_eq]
  simpa only [everyMaskedSession,Transfer.pairs,List.map_flatMap,List.map_map,Function.comp_def,
    drawWidths_append,List.sum_append,drawWidths,List.sum_nil,List.sum_cons,Nat.add_zero,
    Nat.mul_assoc,Nat.add_assoc] using total

end Constructions.FlockTyped.FullSize
