import Proofs.Constructions.FlockTyped.MaskedCausal
import Proofs.Constructions.FlockTyped.StopRun

/-! Where the masked prover stops (`MaskedSessionCoins.stopsAt`): at each move the stop reads only the coins drawn by
then (`stopsAt_fixed`), it stops at some move exactly where the coins stop it (`stopsAt_iff`), and that move is one of
the session's. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

theorem drawsIn_append (a b : List Move) (j : Nat) : drawsIn (a ++ b) (a.length + j) = drawCount a + drawsIn b j := by
  rw [drawsIn, List.take_append, List.take_of_length_le (Nat.le_add_right a.length j), List.countP_append,
    Nat.add_sub_cancel_left]
  rfl

theorem drawsIn_le_drawCount (ts : List Move) (j : Nat) : drawsIn ts j ≤ drawCount ts :=
  (List.take_sublist _ _).countP_le

/-- Two lists that agree on a prefix past the first piece of the same length: the first pieces are the same, and the
second pieces agree on the rest of the prefix. -/
theorem take_append_inj {X : Type} {a a' b b' : List X} {j : Nat} (len : a.length = a'.length)
    (h : (a ++ b).take (a.length + j) = (a' ++ b').take (a'.length + j)) : a = a' ∧ b.take j = b'.take j := by
  rw [List.take_append, List.take_append, List.take_of_length_le (Nat.le_add_right a.length j),
    List.take_of_length_le (Nat.le_add_right a'.length j), Nat.add_sub_cancel_left, Nat.add_sub_cancel_left] at h
  exact List.append_inj h len

section stops
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [DecidableEq E] (coin : Codec E) (numberBits : Nat)
  (long : ∀ e, (coin.encode e).length = numberBits) (back : ∀ e, coin.decode (coin.encode e) = some e)
  (pinned : Fin 7 → E) (packing : Packing E) (sl : MaskSlot)

local notation "num" => Format.number coin numberBits

theorem drawsIn_split (P Q : List Move) (n : Nat) (h : n = P.length) : drawsIn (P ++ Q) n = drawCount P := by
  subst h
  simpa [drawsIn] using drawsIn_append P Q 0

theorem length_laneTurns (m l bits : Nat) : (laneTurns m l bits).length = 2 * lanesAt m l - 1 := by
  have := lanesAt_pos m l
  simp only [laneTurns, List.length_cons, rounds, List.length_flatten, List.map_replicate, List.sum_replicate,
    List.length_cons, List.length_nil, smul_eq_mul]
  omega

theorem drawsIn_outer (S : Constraints) (bits : Nat) : drawsIn (maskedRepetitionTurns S bits) 2 = 1 := by
  simp [drawsIn, maskedRepetitionTurns, frontTurns, Move.isDraw]

theorem drawsIn_rank (S : Constraints) (bits : Nat) :
    drawsIn (maskedRepetitionTurns S bits) (rankMove S + 1) = 2 + (S.m - 6) + 2 + (S.kLog - 6) + 1 := by
  have e : maskedRepetitionTurns S bits =
      ([.send, .draw ((S.m - 13) * bits), .send, .draw bits] ++ rounds (S.m - 6) bits ++
        [.send, .draw bits, .draw bits] ++ rounds (S.kLog - 6) bits ++ [.send, .draw bits]) ++
      ((rounds S.claims (7 * bits) ++ [.draw (S.claims * bits)]) ++ hiddenOpeningTurns S.m bits ++ innerTurns bits) := by
    simp [maskedRepetitionTurns, frontTurns]
  rw [e, drawsIn_split _ _ _ (by simp [rankMove, rounds]; omega)]
  simp only [drawCount_append, drawCount_rounds]
  simp [drawCount, Move.isDraw, List.countP_cons, List.countP_nil] <;> omega

theorem drawsIn_pair (S : Constraints) (bits : Nat) :
    drawsIn (maskedRepetitionTurns S bits) (pairMove S bits + 1) = drawCount (frontTurns S bits) + (lanesAt S.m 0 + 4) := by
  have e : maskedRepetitionTurns S bits =
      ([.send] ++ frontTurns S bits ++ ([.draw ((S.m - 7) * bits), .send, .draw bits, .send] ++ laneTurns S.m 0 bits ++
        [.send, .draw (2 * bits), .draw (2 * bits)])) ++
      ((closeTurns (hiddenQueries S.m) (levelAt S.m 1).cols bits ++
        ((List.range' 1 (levelsAt S.m - 2)).flatMap fun l => laneTurns S.m l bits ++ foldTurns S.m l bits) ++
        laneTurns S.m (levelsAt S.m - 1) bits ++ lastTurns S.m bits) ++ innerTurns bits) := by
    simp [maskedRepetitionTurns, hiddenOpeningTurns]
  have := lanesAt_pos S.m 0
  rw [e, drawsIn_split _ _ _ (by simp [pairMove, length_laneTurns]; omega)]
  simp only [drawCount_append, drawCount_laneTurns]
  simp [drawCount, Move.isDraw, List.countP_cons, List.countP_nil] <;> omega

theorem drawsIn_beta (S : Constraints) (bits : Nat) :
    drawsIn (maskedRepetitionTurns S bits) (betaMove S bits + 1) =
      drawCount (frontTurns S bits) + drawCount (hiddenOpeningTurns S.m bits) + 3 := by
  have e : maskedRepetitionTurns S bits =
      ([.send] ++ frontTurns S bits ++ hiddenOpeningTurns S.m bits ++
        [.send, .draw bits, .send, .draw (10 * bits), .send, .draw bits]) ++ [.send, .draw (innerQueries * bits)] := by
    simp [maskedRepetitionTurns, innerTurns]
  rw [e, drawsIn_split _ _ _ (by simp [betaMove]; omega)]
  simp only [drawCount_append]
  simp [drawCount, Move.isDraw, List.countP_cons, List.countP_nil] <;> omega

include long back

omit [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [DecidableEq E] in
/-- **What the draws up to the lincheck's last coin fix**: the outer coins, the zerocheck's round coins and the
lincheck's. -/
theorem rank_coins_fixed {S : Constraints} (c c' : RepetitionCoins E S)
    (h : (frontDraws coin numberBits c).take (2 + (S.m - 6) + 2 + (S.kLog - 6) + 1) =
      (frontDraws coin numberBits c').take (2 + (S.m - 6) + 2 + (S.kLog - 6) + 1)) :
    c.zerocheck.outer = c'.zerocheck.outer ∧ c.zerocheck.ρ = c'.zerocheck.ρ ∧ c.lincheck.rounds = c'.lincheck.rounds := by
  have pieces : ∀ c : RepetitionCoins E S, frontDraws coin numberBits c =
      ([(Format.vector num (S.m - 13)).write c.zerocheck.outer, (num).write c.zerocheck.z] ++
        List.ofFn (fun i => (num).write (c.zerocheck.ρ i)) ++ [(num).write c.lincheck.α, (num).write c.lincheck.β] ++
        List.ofFn (fun i => (num).write (c.lincheck.rounds i)) ++ [(num).write c.lincheck.last]) ++
      (List.ofFn (fun i => (Format.vector num 7).write (c.ringSwitch.points i)) ++
        [(Format.vector num S.claims).write c.ringSwitch.batch]) := fun c => by simp [frontDraws]
  rw [pieces, pieces, List.take_left' (by simp; omega), List.take_left' (by simp; omega)] at h
  obtain ⟨h, -⟩ := List.append_inj h (by simp)
  obtain ⟨h, e₃⟩ := List.append_inj h (by simp)
  obtain ⟨h, -⟩ := List.append_inj h (by simp)
  obtain ⟨h, e₂⟩ := List.append_inj h (by simp)
  simp only [List.cons.injEq] at h
  obtain ⟨e₁, -⟩ := h
  exact ⟨vector_inj coin numberBits long back e₁, numbers_inj coin numberBits long back e₂,
    numbers_inj coin numberBits long back e₃⟩

end stops

end Constructions.FlockTyped
