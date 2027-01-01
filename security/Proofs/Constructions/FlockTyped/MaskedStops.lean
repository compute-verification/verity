module

public import Proofs.Constructions.FlockTyped.MaskedCausal
public import Proofs.Constructions.FlockTyped.StopRun
public import Proofs.Constructions.FlockTyped.MaskedSessionLaw

/-! Where the masked prover stops (`MaskedSessionCoins.stopsAt`): at each move the stop reads only the coins drawn by
then (`stopsAt_fixed`), as a phase's draws by a move fix the coins drawn by it (`Phase.sameBy`); it stops at some move
exactly where the coins stop it (`stopsAt_iff`), and that move is one of the session's. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

theorem drawsIn_append (a b : List Move) (j : Nat) : drawsIn (a ++ b) (a.length + j) = drawCount a + drawsIn b j := by
  rw [drawsIn, List.take_append, List.take_of_length_le (Nat.le_add_right a.length j), List.countP_append,
    Nat.add_sub_cancel_left]
  rfl

theorem take_split {X : Type} {a a' b b' : List X} {n j : Nat} (ha : a.length = n) (ha' : a'.length = n)
    (h : (a ++ b).take (n + j) = (a' ++ b').take (n + j)) : a = a' ∧ b.take j = b'.take j := by
  rw [List.take_append, List.take_append, List.take_of_length_le (show a.length ≤ n + j by omega),
    List.take_of_length_le (show a'.length ≤ n + j by omega), ha, ha', Nat.add_sub_cancel_left] at h
  exact List.append_inj h (by omega)

namespace Phase
variable {R C : Type}

/-- Two coins are the same in what the phase draws in its first n moves; a repeated phase's, once it has ended. -/
def SameBy {R C : Type} : Phase R C → Nat → C → C → Prop
  | .send _, _, _, _ => True
  | .draw .., n, c, c' => 1 ≤ n → c = c'
  | .append p q, n, c, c' =>
    p.SameBy n c.1 c'.1 ∧ (p.turns.length ≤ n → c.1 = c'.1 ∧ q.SameBy (n - p.turns.length) c.2 c'.2)
  | .each k p, n, c, c' => (each k p).turns.length ≤ n → c = c'
  | .list xs p, n, c, c' => (list xs p).turns.length ≤ n → c = c'
  | .via p _ _ _ c₀ .., n, c, c' => p.SameBy n (c₀ c) (c₀ c')

theorem same_of_draws {sends : Prop} (p : Phase R C) (b : p.Backs sends) {c c' : C} (f : p.Fits c) (f' : p.Fits c')
    (h : p.draws c = p.draws c') : c = c' :=
  Reads.inj (p.drawn b _ f) (p.drawn b _ f') (congrArg _ h)

theorem same_of_ended {sends : Prop} (p : Phase R C) (b : p.Backs sends) {c c' : C} (f : p.Fits c) (f' : p.Fits c') (n
    : Nat)
    (h : (p.draws c).take (drawsIn p.turns n) = (p.draws c').take (drawsIn p.turns n)) (le : p.turns.length ≤ n) : c =
    c' :=
  p.same_of_draws b f f' (by
    have e : drawsIn p.turns n = drawCount p.turns := by rw [drawsIn, List.take_of_length_le le]; rfl
    rwa [e, List.take_of_length_le (length_draws p _ f).le, List.take_of_length_le (length_draws p _ f').le] at h)

/-- **The draws of a phase's first n moves fix the coins drawn in them.** -/
theorem sameBy {sends : Prop} (p : Phase R C) (b : p.Backs sends) {c c' : C} (f : p.Fits c) (f' : p.Fits c') (n : Nat)
    (h : (p.draws c).take (drawsIn p.turns n) = (p.draws c').take (drawsIn p.turns n)) : p.SameBy n c c' := by
  induction p generalizing n with
  | send => trivial
  | draw => exact same_of_ended _ b f f' n h
  | each => exact same_of_ended _ b f f' n h
  | list => exact same_of_ended _ b f f' n h
  | via _ _ _ _ _ _ _ hp => exact hp b f.1 f'.1 n h
  | append p q hp hq =>
    simp only [turns_append, draws] at h
    by_cases le : p.turns.length ≤ n
    · obtain ⟨j, rfl⟩ := Nat.exists_eq_add_of_le le
      rw [drawsIn_append] at h
      obtain ⟨e, h⟩ := take_split (length_draws p _ f.1) (length_draws p _ f'.1) h
      refine ⟨hp b.1 f.1 f'.1 _ (by rw [e]), fun _ => ⟨p.same_of_draws b.1 f.1 f'.1 e, ?_⟩⟩
      rw [Nat.add_sub_cancel_left]
      exact hq b.2 f.2 f'.2 j h
    · have few : drawsIn p.turns n ≤ drawCount p.turns := List.Sublist.countP_le (List.take_sublist _ _)
      have e : drawsIn (p.turns ++ q.turns) n = drawsIn p.turns n := by
        simp only [drawsIn, List.take_append_of_le_length (show n ≤ p.turns.length by omega)]
      rw [e, List.take_append_of_le_length (by rwa [length_draws p _ f.1]),
        List.take_append_of_le_length (by rwa [length_draws p _ f'.1])] at h
      exact ⟨hp b.1 f.1 f'.1 n h, fun le' => absurd le' le⟩

variable {R' C' : Type} {q : Phase R' C'} {n : Nat}

theorem SameBy.next {p : Phase R C} {c c' : C × C'} (h : (append p q).SameBy (p.turns.length + n) c c') :
    c.1 = c'.1 ∧ q.SameBy n c.2 c'.2 := by
  have := h.2 (Nat.le_add_right _ _)
  rwa [Nat.add_sub_cancel_left] at this

theorem SameBy.send {f : Format R} {c c' : Unit × C'} (h : (append (.send f) q).SameBy (n + 1) c c') :
    q.SameBy n c.2 c'.2 := (h.2 (Nat.le_add_left 1 n)).2

theorem SameBy.draw {bits : Nat} {f : Format C} {c c' : C × C'} (h : (append (.draw bits f) q).SameBy (n + 1) c c') :
    c.1 = c'.1 ∧ q.SameBy n c.2 c'.2 := h.2 (Nat.le_add_left 1 n)

end Phase

section stops
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [DecidableEq E] (coin : Codec E) (numberBits : Nat)
  (pinned : Fin 7 → E) (packing : Packing E) (sl : MaskSlot)

/-- **A masked repetition's stop at move u reads only the coins drawn by it.** -/
theorem MaskedCoins.stopsAt_fixed {S : Constraints} (earlier : List (MaskedCoins E S)) (c c' : MaskedCoins E S) (u :
    Nat)
    (h : (maskedRepetitionPhase coin numberBits .nothing 0 S).SameBy (u + 1) c c') :
    c.stopsAt pinned packing sl numberBits earlier u = c'.stopsAt pinned packing sl numberBits earlier u := by
  have h := Phase.SameBy.send h
  have A : (u == 1 && (List.finRange (S.m - 13)).any fun i => decide (c.plain.zerocheck.outer i = 1)) =
      (u == 1 && (List.finRange (S.m - 13)).any fun i => decide (c'.plain.zerocheck.outer i = 1)) := by
    by_cases hu : u = 1
    · subst hu
      rw [show c.plain.zerocheck.outer = c'.plain.zerocheck.outer from h.1.1.1 (Nat.le_refl 1)]
    · simp only [beq_false_of_ne hu, Bool.false_and]
  have B : (u == rankMove S numberBits && !maskRanked packing pinned S sl (earlier ++ [c])) =
      (u == rankMove S numberBits && !maskRanked packing pinned S sl (earlier ++ [c'])) := by
    by_cases hu : u = rankMove S numberBits
    · subst hu
      obtain ⟨e₁, h⟩ := Phase.SameBy.next (p := zerocheckPhase coin numberBits S) h.1
      have e₂ := (h.2 (Nat.le_refl _)).1
      have mp : c.maskPoints pinned = c'.maskPoints pinned := by
        simp only [MaskedCoins.maskPoints, show c.plain.zerocheck = c'.plain.zerocheck from e₁,
          show c.plain.lincheck = c'.plain.lincheck from e₂]
      simp only [maskRanked, List.flatMap_append, List.flatMap_cons, List.flatMap_nil, mp]
    · simp only [beq_false_of_ne hu, Bool.false_and]
  have C : (u == pairMove S numberBits && !independent c.pair) = (u == pairMove S numberBits && !independent c'.pair) := by
    by_cases hu : u = pairMove S numberBits
    · subst hu
      rw [pairMove, Nat.add_assoc, show ∀ k, k + 7 = k + 3 + 4 from fun _ => rfl] at h
      have h := (Phase.SameBy.next (p := frontPhase coin numberBits S) h).2.1
      have h := (Phase.SameBy.send (Phase.SameBy.draw (Phase.SameBy.send (Phase.SameBy.draw h).2)).2)
      obtain ⟨e₀, h⟩ := Phase.SameBy.draw (Phase.SameBy.send (Phase.SameBy.next (p := lanesPhase coin numberBits _)
      h).2)
      rw [show c.pair = c'.pair from Prod.ext e₀ (h.1 (Nat.le_refl 1))]
    · simp only [beq_false_of_ne hu, Bool.false_and]
  have D : (u == betaMove S numberBits && decide (c.inner.β = 0)) =
      (u == betaMove S numberBits && decide (c'.inner.β = 0)) := by
    by_cases hu : u = betaMove S numberBits
    · subst hu
      rw [betaMove, Nat.add_assoc] at h
      have h := (Phase.SameBy.next (p := hiddenOpeningPhase coin numberBits .nothing 0 S.m)
        (Phase.SameBy.next (p := frontPhase coin numberBits S) h).2).2
      have h := Phase.SameBy.send (Phase.SameBy.draw (Phase.SameBy.send (Phase.SameBy.draw (Phase.SameBy.send h)).2)).2
      rw [show c.inner.β = c'.inner.β from h.1 (Nat.le_refl 1)]
    · simp only [beq_false_of_ne hu, Bool.false_and]
  simp only [MaskedCoins.stopsAt]
  rw [A, B, C, D]

/-- **The masked prover's stop at move t is fixed by the draws by it.** -/
theorem MaskedSessionCoins.stopsAt_fixed (long : ∀ e, (coin.encode e).length = numberBits)
    (back : ∀ e, coin.decode (coin.encode e) = some e) {S : Constraints} (c c' : MaskedSessionCoins E S) (fit : c.Fit)
    (fit' : c'.Fit) (t : Nat)
    (h : (maskedSessionDraws coin numberBits c).take (drawsIn (maskedSessionTurns S numberBits) (t + 1)) =
      (maskedSessionDraws coin numberBits c').take (drawsIn (maskedSessionTurns S numberBits) (t + 1))) :
    c.stopsAt pinned packing sl numberBits t = c'.stopsAt pinned packing sl numberBits t := by
  have h := Phase.sameBy (maskedSessionPhase coin numberBits .nothing 0 S)
    (maskedSessionPhase_backs coin numberBits .nothing 0 long back False nofun S) ((maskedSessionPhase_fits ..).mpr fit)
    ((maskedSessionPhase_fits ..).mpr fit') (t + 1) h
  match t, h with
  | 0, _ | 1, _ => simp [MaskedSessionCoins.stopsAt, show ∀ n, ¬ 2 + n ≤ 1 by omega]
  | t + 2, h =>
    obtain ⟨one, two⟩ := (Phase.SameBy.draw (Phase.SameBy.send h)).2
    simp only [MaskedSessionCoins.stopsAt, Nat.add_sub_cancel]
    refine congrArg₂ or (congrArg _ (MaskedCoins.stopsAt_fixed coin numberBits pinned packing sl [] _ _ t one)) ?_
    by_cases far : 2 + (maskedRepetitionTurns S numberBits).length ≤ t + 2
    · obtain ⟨e, h, -⟩ := two (show (maskedRepetitionTurns S numberBits).length ≤ t + 1 by omega)
      rw [show c.first = c'.first from e]
      refine congrArg _ (MaskedCoins.stopsAt_fixed coin numberBits pinned packing sl [c'.first] _ _ _ ?_)
      rw [show t + 2 - (2 + (maskedRepetitionTurns S numberBits).length) + 1 =
        t + 1 - (maskedRepetitionTurns S numberBits).length by omega]
      exact h
    · simp only [decide_eq_false far, Bool.false_and]

end stops

theorem stopMoves_lt (S : Constraints) (bits : Nat) :
    1 < (maskedRepetitionTurns S bits).length ∧ rankMove S bits < (maskedRepetitionTurns S bits).length ∧
      pairMove S bits < (maskedRepetitionTurns S bits).length ∧ betaMove S bits < (maskedRepetitionTurns S bits).length := by
  have h : (lanesPhase Codec.nothing bits (lanesAt S.m 0)).turns.length + 8 ≤
      (hiddenOpeningPhase Codec.nothing bits Codec.nothing 0 S.m).turns.length := by
    simp only [hiddenOpeningPhase, closePhase, Phase.turns_via, Phase.turns_append, Phase.turns_send, Phase.turns_draw,
      List.length_append, List.length_singleton]
    omega
  have f : (zerocheckPhase Codec.nothing bits S).turns.length + (lincheckPhase Codec.nothing bits S).turns.length ≤
      (frontTurns S bits).length := by
    simp only [frontTurns, frontPhase, Phase.turns_append, List.length_append]; omega
  have r : (maskedRepetitionTurns S bits).length = 1 + (frontTurns S bits).length +
      (hiddenOpeningPhase Codec.nothing bits Codec.nothing 0 S.m).turns.length + 8 := by
    rw [show maskedRepetitionTurns S bits = (Phase.append (.send (Format.fixed Codec.nothing 0)) (.append
      (frontPhase .nothing bits S) (.append (hiddenOpeningPhase .nothing bits .nothing 0 S.m)
        (innerPhase .nothing bits .nothing 0)))).turns from rfl]
    simp only [Phase.turns_append, Phase.turns_send, List.length_append, List.length_singleton, frontTurns,
      show (innerPhase Codec.nothing bits Codec.nothing 0).turns.length = 8 from rfl, Nat.add_assoc]
  simp only [r, rankMove, pairMove, betaMove]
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
  · exact ⟨rankMove S numberBits, l₂, by simp [MaskedCoins.stopsAt, h]⟩
  · exact ⟨1, l₁, by simp [MaskedCoins.stopsAt, h]⟩
  · exact ⟨pairMove S numberBits, l₃, by simp [MaskedCoins.stopsAt, h]⟩
  · exact ⟨betaMove S numberBits, l₄, by simp [MaskedCoins.stopsAt, h]⟩

/-- **The masked prover stops at some move exactly where the coins stop it.** -/
theorem stopsAt_iff {S : Constraints} (c : MaskedSessionCoins E S) :
    (∃ t < (maskedSessionTurns S numberBits).length, c.stopsAt pinned packing sl numberBits t = true) ↔
      c.stops packing pinned sl = true := by
  have len : (maskedSessionTurns S numberBits).length = 2 + (maskedRepetitionTurns S numberBits).length +
      (maskedRepetitionTurns S numberBits).length + 2 := by
    simp [maskedSessionTurns_eq]; omega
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

/-- When no challenge triggers a stop, all the replies are due. -/
theorem sentBefore_full {S : Constraints} (c : MaskedSessionCoins E S)
    (go : ¬c.stops packing pinned sl = true) :
    let ts := maskedSessionTurns S numberBits
    sentBefore ts (c.stopsAt pinned packing sl numberBits) = sendCount ts := by
  apply sentBefore_none
  intro t ht
  by_contra ne
  exact go ((stopsAt_iff pinned packing sl numberBits c).mp ⟨t,ht,by simpa using ne⟩)

end moves

end Constructions.FlockTyped
