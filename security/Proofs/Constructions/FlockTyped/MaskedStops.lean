import Proofs.Constructions.FlockTyped.MaskedCausal
import Proofs.Constructions.FlockTyped.StopRun
import Proofs.Constructions.FlockTyped.MaskedSessionLaw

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

theorem take_split {X : Type} {a a' b b' : List X} {n j : Nat} (ha : a.length = n) (ha' : a'.length = n)
    (h : (a ++ b).take (n + j) = (a' ++ b').take (n + j)) : a = a' ∧ b.take j = b'.take j := by
  rw [List.take_append, List.take_append, List.take_of_length_le (show a.length ≤ n + j by omega),
    List.take_of_length_le (show a'.length ≤ n + j by omega), ha, ha', Nat.add_sub_cancel_left] at h
  exact List.append_inj h (by omega)


theorem drawsIn_append_le (a b : List Move) {n : Nat} (le : n ≤ a.length) : drawsIn (a ++ b) n = drawsIn a n := by
  simp only [drawsIn, List.take_append_of_le_length le]

theorem drawsIn_ge (a b : List Move) {n : Nat} (le : a.length ≤ n) : drawCount a ≤ drawsIn (a ++ b) n := by
  obtain ⟨j, rfl⟩ : ∃ j, n = a.length + j := ⟨n - a.length, by omega⟩
  rw [drawsIn_append]; omega

theorem take_left_of_take {X : Type} {a a' b b' : List X} {K : Nat} (len : a.length = a'.length)
    (h : (a ++ b).take K = (a' ++ b').take K) : a.take K = a'.take K := by
  by_cases le : K ≤ a.length
  · rwa [List.take_append_of_le_length le, List.take_append_of_le_length (by omega)] at h
  · rw [List.take_append, List.take_append, List.take_of_length_le (l := a) (by omega),
      List.take_of_length_le (l := a') (by omega)] at h
    rw [(List.append_inj h len).1]

section stops
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] (coin : Codec E)
  (numberBits : Nat)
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
  simp [drawsIn, maskedRepetitionTurns, frontTurns, frontPhase, phase, Move.isDraw]

theorem drawsIn_rank (S : Constraints) (bits : Nat) :
    drawsIn (maskedRepetitionTurns S bits) (rankMove S + 1) = 2 + (S.m - 6) + 2 + (S.kLog - 6) + 1 := by
  have e : maskedRepetitionTurns S bits =
      ([.send, .draw ((S.m - 13) * bits), .send, .draw bits] ++ rounds (S.m - 6) bits ++
        [.send, .draw bits, .draw bits] ++ rounds (S.kLog - 6) bits ++ [.send, .draw bits]) ++
      ((rounds S.claims (7 * bits) ++ [.draw (S.claims * bits)]) ++ hiddenOpeningTurns S.m bits ++ innerTurns bits) := by
    simp [maskedRepetitionTurns, frontTurns, frontPhase, phase]
  rw [e, drawsIn_split _ _ _ (by simp [rankMove, rounds]; omega)]
  simp only [drawCount_append, drawCount_rounds]
  simp [drawCount, Move.isDraw, List.countP_cons, List.countP_nil]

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
  simp [drawCount, Move.isDraw, List.countP_cons, List.countP_nil]
  omega

theorem drawsIn_beta (S : Constraints) (bits : Nat) :
    drawsIn (maskedRepetitionTurns S bits) (betaMove S bits + 1) =
      drawCount (frontTurns S bits) + drawCount (hiddenOpeningTurns S.m bits) + 3 := by
  have e : maskedRepetitionTurns S bits =
      ([.send] ++ frontTurns S bits ++ hiddenOpeningTurns S.m bits ++
        [.send, .draw bits, .send, .draw (10 * bits), .send, .draw bits]) ++ [.send, .draw (innerQueries * bits)] := by
    simp [maskedRepetitionTurns, innerTurns]
  rw [e, drawsIn_split _ _ _ (by simp [betaMove]; omega)]
  simp only [drawCount_append]
  simp [drawCount, Move.isDraw, List.countP_cons, List.countP_nil]

include long back

omit [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] in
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
        [(Format.vector num S.claims).write c.ringSwitch.batch]) := fun c => by
        dsimp only [frontDraws, frontPhase, phase]
        simp only [Phase.flatten_ofFn_single, List.append_assoc, List.cons_append, List.nil_append]
  rw [pieces, pieces, List.take_left' (by simp; omega), List.take_left' (by simp; omega)] at h
  obtain ⟨h, -⟩ := List.append_inj h (by simp)
  obtain ⟨h, e₃⟩ := List.append_inj h (by simp)
  obtain ⟨h, -⟩ := List.append_inj h (by simp)
  obtain ⟨h, e₂⟩ := List.append_inj h (by simp)
  simp only [List.cons.injEq] at h
  obtain ⟨e₁, -⟩ := h
  exact ⟨vector_inj coin numberBits long back e₁, numbers_inj coin numberBits long back e₂,
    numbers_inj coin numberBits long back e₃⟩


omit [Inv E] [Extension E] in
/-- **A masked repetition's stop at move u is fixed by the draws by it.** -/
theorem MaskedCoins.stopsAt_fixed {S : Constraints} (earlier : List (MaskedCoins E S)) (c c' : MaskedCoins E S)
    (fit : c.Fit) (fit' : c'.Fit) (u : Nat)
    (h : (maskedRepetitionDraws coin numberBits c).take (drawsIn (maskedRepetitionTurns S numberBits) (u + 1)) =
      (maskedRepetitionDraws coin numberBits c').take (drawsIn (maskedRepetitionTurns S numberBits) (u + 1))) :
    c.stopsAt pinned packing sl numberBits earlier u = c'.stopsAt pinned packing sl numberBits earlier u := by
  have dr : ∀ c : MaskedCoins E S, maskedRepetitionDraws coin numberBits c =
      frontDraws coin numberBits c.plain ++ (hiddenOpeningDraws coin numberBits c.opening ++ innerDraws coin numberBits c.inner) :=
    fun c => by simp [maskedRepetitionDraws]
  have lf : ∀ c : MaskedCoins E S, (frontDraws coin numberBits c.plain).length = drawCount (frontTurns S numberBits) :=
    fun c => length_frontDraws coin numberBits S c.plain numberBits
  have cf : drawCount (frontTurns S numberBits) = 2 + (S.m - 6) + 2 + (S.kLog - 6) + 1 + (S.claims + 1) := by
    dsimp only [frontTurns, frontPhase, phase]
    simp only [drawCount_append, drawCount_rounds, drawCount_draw, drawCount_send, show drawCount [] = 0 from rfl]
    omega
  have A : (u == 1 && (List.finRange (S.m - 13)).any fun i => decide (c.plain.zerocheck.outer i = 1)) =
      (u == 1 && (List.finRange (S.m - 13)).any fun i => decide (c'.plain.zerocheck.outer i = 1)) := by
    by_cases hu : u = 1
    · subst hu
      rw [drawsIn_outer, dr, dr] at h
      dsimp only [frontDraws, frontPhase, phase] at h
      simp only [List.take_succ_cons, List.take_zero, List.cons.injEq, and_true] at h
      rw [vector_inj coin numberBits long back h]
    · simp only [beq_false_of_ne hu, Bool.false_and]
  have B : (u == rankMove S && !maskRanked packing pinned S sl (earlier ++ [c])) =
      (u == rankMove S && !maskRanked packing pinned S sl (earlier ++ [c'])) := by
    by_cases hu : u = rankMove S
    · subst hu
      rw [drawsIn_rank, dr, dr, List.take_append_of_le_length (by rw [lf, cf]; omega),
        List.take_append_of_le_length (by rw [lf, cf]; omega)] at h
      obtain ⟨e₁, e₂, e₃⟩ := rank_coins_fixed coin numberBits long back c.plain c'.plain h
      have mp : c.maskPoints pinned = c'.maskPoints pinned := by simp only [MaskedCoins.maskPoints, e₁, e₂, e₃]
      simp only [maskRanked, List.flatMap_append, List.flatMap_cons, List.flatMap_nil, mp]
    · simp only [beq_false_of_ne hu, Bool.false_and]
  have C : (u == pairMove S numberBits && !independent c.pair) = (u == pairMove S numberBits && !independent c'.pair) := by
    by_cases hu : u = pairMove S numberBits
    · subst hu
      rw [drawsIn_pair, dr, dr] at h
      obtain ⟨-, h⟩ := take_split (lf c) (lf c') h
      obtain ⟨f₀, fs, e, -, g₁, -⟩ := hiddenFit_levels (k := c.opening) fit.1
      obtain ⟨f₀', fs', e', -, g₁', -⟩ := hiddenFit_levels (k := c'.opening) fit'.1
      have hd : ∀ (k : HiddenCoins E) (f : FoldCoins E) (fs : List (FoldCoins E)) (rest : List Message),
          k.opening.folds = f :: fs → hiddenOpeningDraws coin numberBits k ++ rest =
            ([(Format.count num k.opening.point.length).write k.opening.point, (num).write k.opening.batch] ++
              f.rounds.map (num).wide.write ++ [(num).wide.write k.pair.1, (num).wide.write k.pair.2]) ++
            ((tailDraws coin numberBits f.samples f.query ++ fs.flatMap (foldDraws coin numberBits) ++
              k.opening.rounds.map (num).wide.write ++ queryDraws coin numberBits k.opening.query) ++
              rest) := fun k f fs rest e => by
        simp [hiddenOpeningDraws, e]
      rw [hd _ _ _ _ e, hd _ _ _ _ e', List.take_left' (by simp [g₁]), List.take_left' (by simp [g₁'])] at h
      obtain ⟨-, h⟩ := List.append_inj h (by simp [g₁, g₁'])
      simp only [List.cons.injEq, and_true] at h
      obtain ⟨p₁, p₂⟩ := h
      have pr : c.pair = c'.pair :=
        Prod.ext (wide_inj coin numberBits long back p₁) (wide_inj coin numberBits long back p₂)
      rw [pr]
    · simp only [beq_false_of_ne hu, Bool.false_and]
  have D : (u == betaMove S numberBits && decide (c.inner.β = 0)) =
      (u == betaMove S numberBits && decide (c'.inner.β = 0)) := by
    by_cases hu : u = betaMove S numberBits
    · subst hu
      have lh : ∀ c : MaskedCoins E S, c.Fit → (frontDraws coin numberBits c.plain ++
          hiddenOpeningDraws coin numberBits c.opening).length =
            drawCount (frontTurns S numberBits) + drawCount (hiddenOpeningTurns S.m numberBits) := fun c f => by
        rw [List.length_append, lf, length_hiddenOpeningDraws coin numberBits S _ f.1, drawCount_hiddenOpening]
      rw [drawsIn_beta, dr, dr, ← List.append_assoc, ← List.append_assoc] at h
      obtain ⟨-, h⟩ := take_split (lh c fit) (lh c' fit') h
      simp only [innerDraws, List.take_succ_cons, List.take_zero, List.cons.injEq] at h
      rw [number_inj coin numberBits long back h.2.2.1]
    · simp only [beq_false_of_ne hu, Bool.false_and]
  simp only [MaskedCoins.stopsAt]
  rw [A, B, C, D]


omit [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] in
/-- A repetition's draws taken past their end fix its coins. -/
theorem maskedRepetition_of_take {S : Constraints} (c c' : MaskedCoins E S) (fit : c.Fit) (fit' : c'.Fit) {j : Nat}
    (le : drawCount (maskedRepetitionTurns S numberBits) ≤ j)
    (h : (maskedRepetitionDraws coin numberBits c).take j = (maskedRepetitionDraws coin numberBits c').take j) : c = c' := by
  have l := (drawCount_maskedRepetition coin numberBits S numberBits c fit.1).symm
  have l' := (drawCount_maskedRepetition coin numberBits S numberBits c' fit'.1).symm
  rw [List.take_of_length_le (by omega), List.take_of_length_le (by omega)] at h
  exact Reads.inj (reads_maskedRepetition coin numberBits long back S c fit)
    (reads_maskedRepetition coin numberBits long back S c' fit') (congrArg List.flatten h)



omit [Inv E] [Extension E] in
/-- **A repetition's stop, from the draws by it at any later point of its draws.** -/
theorem stopsAt_of_take {S : Constraints} (earlier : List (MaskedCoins E S)) (c c' : MaskedCoins E S) (fit : c.Fit)
    (fit' : c'.Fit) (u : Nat) (rest : List Move)
    (h : (maskedRepetitionDraws coin numberBits c).take (drawsIn (maskedRepetitionTurns S numberBits ++ rest) (u + 1)) =
      (maskedRepetitionDraws coin numberBits c').take (drawsIn (maskedRepetitionTurns S numberBits ++ rest) (u + 1))) :
    c.stopsAt pinned packing sl numberBits earlier u = c'.stopsAt pinned packing sl numberBits earlier u := by
  by_cases le : u + 1 ≤ (maskedRepetitionTurns S numberBits).length
  · rw [drawsIn_append_le _ _ le] at h
    exact MaskedCoins.stopsAt_fixed coin numberBits long back pinned packing sl earlier c c' fit fit' u h
  · rw [maskedRepetition_of_take coin numberBits long back c c' fit fit' (drawsIn_ge _ _ (by omega)) h]

omit [Inv E] [Extension E] in
/-- **The masked prover's stop at move t is fixed by the draws by it.** -/
theorem MaskedSessionCoins.stopsAt_fixed {S : Constraints} (c c' : MaskedSessionCoins E S) (fit : c.Fit) (fit' : c'.Fit)
    (t : Nat) (h : (maskedSessionDraws coin numberBits c).take (drawsIn (maskedSessionTurns S numberBits) (t + 1)) =
      (maskedSessionDraws coin numberBits c').take (drawsIn (maskedSessionTurns S numberBits) (t + 1))) :
    c.stopsAt pinned packing sl numberBits t = c'.stopsAt pinned packing sl numberBits t := by
  set R := (maskedRepetitionTurns S numberBits).length
  have turns : maskedSessionTurns S numberBits = [.send, .draw (2 * (24 + S.blocksLog) * numberBits)] ++
      (maskedRepetitionTurns S numberBits ++ (maskedRepetitionTurns S numberBits ++ [.send, .send])) := by
    simp [maskedSessionTurns]
  have draws : ∀ c : MaskedSessionCoins E S, maskedSessionDraws coin numberBits c =
      [(Format.vector (Format.vector num (24 + S.blocksLog)) 2).write c.points] ++
        (maskedRepetitionDraws coin numberBits c.first ++ maskedRepetitionDraws coin numberBits c.second) :=
    fun c => by simp [maskedSessionDraws]
  have lr := fun (r : MaskedCoins E S) (f : r.Fit) => (drawCount_maskedRepetition coin numberBits S numberBits r f.1).symm
  have first : 2 ≤ t → (maskedRepetitionDraws coin numberBits c.first ++ maskedRepetitionDraws coin numberBits c.second).take
      (drawsIn (maskedRepetitionTurns S numberBits ++ (maskedRepetitionTurns S numberBits ++ [.send, .send])) (t - 2 + 1)) =
      (maskedRepetitionDraws coin numberBits c'.first ++ maskedRepetitionDraws coin numberBits c'.second).take
      (drawsIn (maskedRepetitionTurns S numberBits ++ (maskedRepetitionTurns S numberBits ++ [.send, .send])) (t - 2 + 1)) := by
    intro two
    rw [turns, show t + 1 = [Move.send, .draw (2 * (24 + S.blocksLog) * numberBits)].length + (t - 2 + 1) by simp; omega,
      drawsIn_append, draws, draws] at h
    exact (take_split (by simp [drawCount, Move.isDraw]) (by simp [drawCount, Move.isDraw]) h).2
  have P1 : (decide (2 ≤ t) && c.first.stopsAt pinned packing sl numberBits [] (t - 2)) =
      (decide (2 ≤ t) && c'.first.stopsAt pinned packing sl numberBits [] (t - 2)) := by
    by_cases two : 2 ≤ t
    · rw [stopsAt_of_take coin numberBits long back pinned packing sl [] c.first c'.first fit.1 fit'.1 (t - 2) _
        (take_left_of_take (by rw [lr _ fit.1, lr _ fit'.1]) (first two))]
    · simp only [decide_eq_false two, Bool.false_and]
  have P2 : (decide (2 + R ≤ t) && c.second.stopsAt pinned packing sl numberBits [c.first] (t - (2 + R))) =
      (decide (2 + R ≤ t) && c'.second.stopsAt pinned packing sl numberBits [c'.first] (t - (2 + R))) := by
    by_cases far : 2 + R ≤ t
    · have turns' : maskedSessionTurns S numberBits = ([.send, .draw (2 * (24 + S.blocksLog) * numberBits)] ++
          maskedRepetitionTurns S numberBits) ++ (maskedRepetitionTurns S numberBits ++ [.send, .send]) := by
        simp [maskedSessionTurns]
      have draws' : ∀ c : MaskedSessionCoins E S, maskedSessionDraws coin numberBits c =
          ([(Format.vector (Format.vector num (24 + S.blocksLog)) 2).write c.points] ++
            maskedRepetitionDraws coin numberBits c.first) ++ maskedRepetitionDraws coin numberBits c.second :=
        fun c => by simp [maskedSessionDraws]
      have ln : ∀ c : MaskedSessionCoins E S, c.Fit →
          ([(Format.vector (Format.vector num (24 + S.blocksLog)) 2).write c.points] ++
            maskedRepetitionDraws coin numberBits c.first).length =
          drawCount ([Move.send, .draw (2 * (24 + S.blocksLog) * numberBits)] ++ maskedRepetitionTurns S numberBits) :=
        fun c f => by
          rw [List.length_append, lr _ f.1, drawCount_append]
          simp [drawCount, Move.isDraw]
      rw [turns', show t + 1 = ([Move.send, .draw (2 * (24 + S.blocksLog) * numberBits)] ++
          maskedRepetitionTurns S numberBits).length + (t - (2 + R) + 1) by simp [R]; omega, drawsIn_append, draws',
        draws'] at h
      obtain ⟨e, h⟩ := take_split (ln c fit) (ln c' fit') h
      obtain ⟨-, e⟩ := List.append_inj e rfl
      have : c.first = c'.first := Reads.inj (reads_maskedRepetition coin numberBits long back S _ fit.1)
        (reads_maskedRepetition coin numberBits long back S _ fit'.1) (congrArg List.flatten e)
      rw [this, stopsAt_of_take coin numberBits long back pinned packing sl [c'.first] c.second c'.second fit.2 fit'.2
        (t - (2 + R)) _ h]
    · simp only [decide_eq_false far, Bool.false_and]
  simp only [MaskedSessionCoins.stopsAt]
  rw [P1, P2]


end stops

theorem stopMoves_lt (S : Constraints) (bits : Nat) :
    1 < (maskedRepetitionTurns S bits).length ∧ rankMove S < (maskedRepetitionTurns S bits).length ∧
      pairMove S bits < (maskedRepetitionTurns S bits).length ∧ betaMove S bits < (maskedRepetitionTurns S bits).length := by
  have h : 4 + (2 * lanesAt S.m 0 - 1) + 3 + 11 ≤ (hiddenOpeningTurns S.m bits).length := by
    simp [hiddenOpeningTurns, length_laneTurns, closeTurns]; omega
  have f : 2 * (S.m - 6) + 2 * (S.kLog - 6) + 9 ≤ (frontTurns S bits).length := by
    simp [frontTurns, frontPhase, phase, length_rounds]; omega
  have := lanesAt_pos S.m 0
  simp only [maskedRepetitionTurns, List.length_append, innerTurns, List.length_cons, List.length_nil,
    rankMove, pairMove, betaMove]
  omega

section moves
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [DecidableEq E] (pinned : Fin 7 → E) (packing : Packing E)
  (sl : MaskSlot) (numberBits : Nat)

theorem MaskedCoins.stopsAfter_of_stopsAt {S : Constraints} (earlier : List (MaskedCoins E S)) (c : MaskedCoins E S)
    (u : Nat) (h : c.stopsAt pinned packing sl numberBits earlier u = true) :
    c.stopsAfter packing pinned sl earlier = true := by
  simp only [MaskedCoins.stopsAt, Bool.or_eq_true, Bool.and_eq_true] at h
  simp only [MaskedCoins.stopsAfter, MaskedCoins.stops, MaskedCoins.degenerate, Bool.or_eq_true]
  rcases h with ((⟨-, h⟩ | ⟨-, h⟩) | ⟨-, h⟩) | ⟨-, h⟩
  · exact Or.inr (Or.inl (Or.inl h))
  · exact Or.inl h
  · exact Or.inr (Or.inl (Or.inr h))
  · exact Or.inr (Or.inr h)

theorem MaskedCoins.stopsAt_of_stopsAfter {S : Constraints} (earlier : List (MaskedCoins E S)) (c : MaskedCoins E S)
    (h : c.stopsAfter packing pinned sl earlier = true) :
    ∃ u < (maskedRepetitionTurns S numberBits).length, c.stopsAt pinned packing sl numberBits earlier u = true := by
  obtain ⟨l₁, l₂, l₃, l₄⟩ := stopMoves_lt S numberBits
  simp only [MaskedCoins.stopsAfter, MaskedCoins.stops, MaskedCoins.degenerate, Bool.or_eq_true] at h
  rcases h with h | (h | h) | h
  · exact ⟨rankMove S, l₂, by simp [MaskedCoins.stopsAt, h]⟩
  · exact ⟨1, l₁, by simp [MaskedCoins.stopsAt, h]⟩
  · exact ⟨pairMove S numberBits, l₃, by simp [MaskedCoins.stopsAt, h]⟩
  · exact ⟨betaMove S numberBits, l₄, by simp [MaskedCoins.stopsAt, h]⟩

/-- **The masked prover stops at some move exactly where the coins stop it.** -/
theorem stopsAt_iff {S : Constraints} (c : MaskedSessionCoins E S) :
    (∃ t < (maskedSessionTurns S numberBits).length, c.stopsAt pinned packing sl numberBits t = true) ↔
      c.stops packing pinned sl = true := by
  have len : (maskedSessionTurns S numberBits).length = 2 + (maskedRepetitionTurns S numberBits).length +
      (maskedRepetitionTurns S numberBits).length + 2 := by simp [maskedSessionTurns]; omega
  rw [stops_staged, Bool.or_eq_true]
  constructor
  · rintro ⟨t, -, h⟩
    simp only [MaskedSessionCoins.stopsAt, Bool.or_eq_true, Bool.and_eq_true] at h
    rcases h with ⟨-, h⟩ | ⟨-, h⟩
    · exact Or.inl (MaskedCoins.stopsAfter_of_stopsAt pinned packing sl numberBits _ _ _ h)
    · exact Or.inr (MaskedCoins.stopsAfter_of_stopsAt pinned packing sl numberBits _ _ _ h)
  · rintro (h | h)
    · obtain ⟨u, lt, hu⟩ := MaskedCoins.stopsAt_of_stopsAfter pinned packing sl numberBits _ _ h
      exact ⟨2 + u, by omega, by simp [MaskedSessionCoins.stopsAt, hu]⟩
    · obtain ⟨u, lt, hu⟩ := MaskedCoins.stopsAt_of_stopsAfter pinned packing sl numberBits _ _ h
      refine ⟨2 + (maskedRepetitionTurns S numberBits).length + u, by omega, ?_⟩
      simp [MaskedSessionCoins.stopsAt, hu]


end moves

end Constructions.FlockTyped
