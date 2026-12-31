module

public import Proofs.Constructions.FlockTyped.OpeningSamplesRun

/-! The caps above level 0 at any prover's run of the conversation: level j + 1's cap is read from level j's close
(`cap_read`), so two coins that agree before that move give it one cap (`cap_fixed`), by the order law
(`part_of_coinsBefore`). -/

@[expose] public section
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

end turns

section cap
variable {E Digest : Type} [OfNat E 0] (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
local notation "num" => Format.number coin numberBits
local notation "closeFormat" => Format.pair (Format.list (Format.said (Format.number coin numberBits)))
  (Format.list (Format.fixed digest digestBits))

/-- A level's cap, filled: from its close, the message after its first `lanesAt − 1`. -/
theorem fill_cap (m l : Nat) (hl : l < levelsAt m - 1) (get : Nat → Option Message) :
    (((openingPhase coin numberBits digest digestBits m).fill (zeroOpening m) get : OpeningResponse Digest E).folds.getD l
      ⟨[], [], [], (0, 0)⟩).cap =
      (((get (sendCount (closeBefore numberBits m l))).bind (closeFormat).codec.decode).getD ([], [])).2 := by
  have before : sendCount (closeBefore numberBits m l) = 2 + (((List.range (levelsAt m - 1)).take l).map fun l =>
      sendCount (foldPhase coin numberBits digest digestBits m l).turns).sum + (lanesAt m l - 1) := by
    rw [closeBefore, sendCount_append, sendCount_laneTurns, lanesBefore, sendCount_append, sendCount_flatMap,
      List.take_range, Nat.min_eq_left hl.le]
    rfl
  have lanes : sendCount (lanesPhase coin numberBits (lanesAt m l)).turns = lanesAt m l - 1 := by
    simp [phase, sendCount_draw, sendCount_rounds]
  have hx : (List.range (levelsAt m - 1))[l]? = some l := by simp [hl]
  have hz : (zeroOpening m : OpeningResponse Digest E).folds[l]? = some ⟨List.replicate (lanesAt m l - 1) (⟨0, 0⟩, ⟨0, 0⟩),
      [], List.replicate 2 (0, (⟨0, 0⟩, ⟨0, 0⟩)), (⟨0, 0⟩, ⟨0, 0⟩)⟩ := by simp [zeroOpening, hl]
  simp only [openingPhase, lastPhase, Phase.fill]
  rw [List.getD_eq_getElem?_getD, Phase.fillList_get _ _ _ _ _ l hx hz, Option.getD_some, before]
  generalize (List.map (fun l => sendCount (foldPhase coin numberBits digest digestBits m l).turns) _).sum = N
  simp only [foldPhase, closePhase, Phase.fill, lanes]
  simp [Phase.turns, Phase.onto, sendCount, Move.isDraw]
  congr 4; omega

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
  obtain ⟨Ys, shape⟩ := shape_closeSend numberBits _ j hj
  obtain ⟨get, e, at_⟩ := openingAt_fill coin numberBits digest digestBits D commit constraints s σ w c
  rw [← openingAt_reads coin numberBits digest digestBits D commit constraints s σ w c m hm, e,
    fill_cap coin numberBits digest digestBits _ j hj, at_ _ _ shape, closeMove_eq]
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
  obtain ⟨P, Q, eq, len, -⟩ := session_rep numberBits (constraints s) w
  have slot : (sessionTurns (constraints s) numberBits)[closeMove (constraints s) numberBits w j]? = some .send := by
    rw [closeMove_eq, ← len, eq, repetitionTurns_eq, shape]; simp [Nat.add_assoc]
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
