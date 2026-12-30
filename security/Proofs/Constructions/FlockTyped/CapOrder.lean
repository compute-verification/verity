import Proofs.Constructions.FlockTyped.OpeningSamplesRun

/-! The caps above level 0 at any prover's run of the conversation: level j + 1's cap is read from level j's close
(`cap_read`), so two coins that agree before that move give it one cap (`cap_fixed`), by the order law
(`part_of_coinsBefore`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

section turns
variable (numberBits : Nat)

theorem closeMove_eq (S : Constraints) (w : Fin 2) (j : Nat) :
    closeMove S numberBits w j =
      repetitionMove S numberBits w + (frontTurns S numberBits).length + (closeBefore numberBits S.m j).length := by
  simp [closeMove, closeInOpening, closeBefore, lanesBefore, List.length_flatMap, Nat.add_assoc]
  omega

theorem shape_closeSend (m j : Nat) (hj : j < levelsAt m - 1) :
    ∃ Ys, openingTurns m numberBits = closeBefore numberBits m j ++ .send :: Ys := by
  obtain ⟨rest, shape⟩ := shape_close numberBits m j hj
  exact ⟨(foldTurns m j numberBits).tail ++ rest, by rw [shape]; simp [foldTurns, closeTurns]⟩

theorem sends_closeBefore (m j : Nat) :
    sendsIn (closeBefore numberBits m j) (closeBefore numberBits m j).length = foldAt m j + (lanesAt m j - 1) := by
  have sl := sends_lanesBefore numberBits m j
  have st := sends_laneTurns numberBits m j
  simp only [sendsIn, List.take_length, sendCount] at sl st ⊢
  rw [closeBefore, List.countP_append, sl, st]

end turns

section cap
variable {E Digest : Type} [OfNat E 0] (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
local notation "num" => Format.number coin numberBits
local notation "closeFormat" => Format.pair (Format.list (Format.said (Format.number coin numberBits)))
  (Format.list (Format.fixed digest digestBits))

omit [OfNat E 0] in
/-- **A level's cap is read from its close**, the message after its first `lanesAt − 1`. -/
theorem readFold_cap (m l : Nat) (ms rest : List Message) (f : Fold Digest E)
    (h : readFold coin numberBits digest digestBits m l ms = some (f, rest)) :
    ∃ tail, (ms[lanesAt m l - 1]?).bind (closeFormat).codec.decode = some (tail, f.cap) := by
  unfold readFold at h
  obtain ⟨head, ms₁, e₁, h₁⟩ := bind_reads h
  obtain ⟨tc, ms₂, e₂, h₂⟩ := bind_reads h₁
  obtain ⟨_, ms₃, -, h₃⟩ := bind_reads h₂
  obtain ⟨_, ms₄, -, h₄⟩ := bind_reads h₃
  obtain ⟨_, ms₅, -, h₅⟩ := bind_reads h₄
  obtain ⟨rfl, -⟩ := pure_reads h₅
  obtain ⟨rfl, -⟩ := listM_drop (num).said ms _ 0 head ms₁ (by simpa using e₁)
  obtain ⟨-, d⟩ := next_drop (p := 0 + (lanesAt m l - 1)) e₂
  exact ⟨tc.1, by simpa using d⟩

end cap

section capRun
variable {E Digest : Type} [OfNat E 0] (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints) (s : DecidedStatement D commit) (σ : Strategy)
local notation "num" => Format.number coin numberBits
local notation "closeFormat" => Format.pair (Format.list (Format.said (Format.number coin numberBits)))
  (Format.list (Format.fixed digest digestBits))
local notation "run" c => chainMessages (sessionTurns (constraints s) numberBits) σ (sessionDraws coin numberBits c)

/-- **Level j + 1's cap is the message at level j's close**: where the run reads, the close read at its move carries
    repetition w's fold j's cap. -/
theorem cap_read (w : Fin 2) (j : Nat) (hj : j < levelsAt (constraints s).m - 1) (c : SessionCoins E (constraints s))
    (m : SessionResponse Digest E E (constraints s))
    (hm : response coin numberBits digest digestBits D commit constraints s σ c = some m) :
    (readAt (closeFormat) ([], []) (closeMove (constraints s) numberBits w j) (run c)).2 =
      ((m.rep w).opening.folds.getD j ⟨[], [], [], (0, 0)⟩).cap := by
  obtain ⟨sends, hall, len, hs⟩ := response_reads coin numberBits digest digestBits D commit constraints s σ c m hm
  obtain ⟨Ys, shape⟩ := shape_closeSend numberBits _ j hj
  obtain ⟨slot, hj'⟩ := opening_move numberBits (constraints s) w _ Ys shape
  obtain ⟨rest, ho⟩ := readSession_opening coin numberBits digest digestBits _ sends m hall len w
  obtain ⟨folds, -⟩ := readOpening_lanes coin numberBits digest digestBits _ _ _ _ ho
  obtain ⟨rest', ef⟩ := folds j hj
  obtain ⟨tail, hc⟩ := readFold_cap coin numberBits digest digestBits _ j _ _ _ ef
  rw [closeMove_eq]
  unfold readAt
  rw [hs _ slot, hj', sends_closeBefore]
  simp only [List.drop_drop, List.getElem?_drop, Nat.add_assoc] at hc ⊢
  rw [hc]
  rfl

/-- **Level j + 1's cap is fixed by the coins before level j's close**, for any prover: at two coins that agree
    there, the responses, where they read, have repetition w's fold j with one cap. -/
theorem cap_fixed (w : Fin 2) (j : Nat) (hj : j < levelsAt (constraints s).m - 1) (c c' : SessionCoins E (constraints s))
    (same : coinsBefore coin numberBits c (closeMove (constraints s) numberBits w j) =
      coinsBefore coin numberBits c' (closeMove (constraints s) numberBits w j))
    (m m' : SessionResponse Digest E E (constraints s))
    (hm : response coin numberBits digest digestBits D commit constraints s σ c = some m)
    (hm' : response coin numberBits digest digestBits D commit constraints s σ c' = some m') :
    ((m.rep w).opening.folds.getD j ⟨[], [], [], (0, 0)⟩).cap = ((m'.rep w).opening.folds.getD j ⟨[], [], [], (0, 0)⟩).cap := by
  obtain ⟨Ys, shape⟩ := shape_closeSend numberBits _ j hj
  obtain ⟨slot, -⟩ := opening_move numberBits (constraints s) w _ Ys shape
  rw [← closeMove_eq] at slot
  set T := closeMove (constraints s) numberBits w j
  have send : drawsIn (sessionTurns (constraints s) numberBits) (T + 1) = drawsIn (sessionTurns (constraints s) numberBits) T := by
    unfold drawsIn
    rw [List.take_add_one, slot]
    simp [Move.isDraw]
  have same' : coinsBefore coin numberBits c (T + 1) = coinsBefore coin numberBits c' (T + 1) := by
    unfold coinsBefore at same ⊢
    rw [send]; exact same
  have := part_of_coinsBefore coin numberBits _ σ (fun l => some (readAt (closeFormat) ([], []) T l)) c c' (T + 1) same'
  simp only [readAt_take, Option.some.injEq] at this
  rw [← cap_read coin numberBits digest digestBits D commit constraints s σ w j hj c m hm,
    ← cap_read coin numberBits digest digestBits D commit constraints s σ w j hj c' m' hm', this]

end capRun

end Constructions.FlockTyped
