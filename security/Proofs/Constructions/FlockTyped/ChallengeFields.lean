module

public import Proofs.Constructions.FlockTyped.PhaseChallenges
public import Proofs.Constructions.FlockTyped.ChallengeBlocks

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Rounds
open _root_.Flock (F128)

local notation "num" => Format.number numberCodec 128

/-- Read the fields in one verified challenge block in order, using
the deployed lookup (zero beyond the block's capacity). -/
def challengeFields (b : FlockDeploy.Coin) (bits : ℕ) : Message :=
  (Format.vector num (bits / 128)).write (fun i => b.at i.val)

private theorem fields_vector (b : FlockDeploy.Coin) (n : ℕ) :
    ∃ v, (Format.vector num n).write v = challengeFields b (n * 128) := by
  unfold challengeFields
  rw [Nat.mul_div_cancel _ (by decide : 0 < 128)]
  exact ⟨_, rfl⟩

private theorem fields_single (b : FlockDeploy.Coin) :
    ∃ v, (num).write v = challengeFields b 128 := by
  refine ⟨b.at 0, ?_⟩
  change _ = (num).write (b.at 0) ++ []
  rw [List.append_nil]

private theorem fields_wide (b : FlockDeploy.Coin) :
    ∃ v, (num).wide.write v = challengeFields b (2 * 128) := by
  refine ⟨⟨b.at 0, b.at 1⟩, ?_⟩
  change _ = (num).write (b.at 0) ++ ((num).write (b.at 1) ++ [])
  rw [List.append_nil]
  rfl

private theorem fields_points (b : FlockDeploy.Coin) (n : ℕ) :
    ∃ v, (Format.vector (Format.vector num n) 2).write v = challengeFields b (2 * n * 128) := by
  refine ⟨fun i j => b.at (i.val * n + j.val), ?_⟩
  unfold challengeFields
  rw [Nat.mul_div_cancel _ (by decide : 0 < 128), two_mul, writeVector_eq, writeVector_eq]
  simp only [List.ofFn_add, Format.count, List.map_append, List.flatten_append,
    List.ofFn_succ, List.ofFn_zero, List.map_cons, List.map_nil, List.flatten_cons,
    List.flatten_nil, List.append_nil, writeVector_eq, Fin.val_zero, Fin.val_succ,
    Nat.zero_mul, Nat.zero_add, Nat.one_mul]
  rfl

theorem masked_canDraw (S : Constraints) (b : FlockDeploy.Coin) :
    (maskedSessionPhase numberCodec 128 .nothing 0 S).CanDraw (challengeFields b) := by
  simp only [phase, twicePhase, Phase.CanDraw, fields_single, fields_wide, fields_vector,
    fields_points, and_self, implies_true]

def blockMessage (S : Constraints) (i : ℕ) (b : FlockDeploy.Coin) : Message :=
  challengeFields b ((drawWidths (maskedSessionTurns S 128)).getD i 0)

/-- Every retained block supplies a legal typed draw at its position. -/
theorem blockMessage_valid (S : Constraints) (i : ℕ)
    (hi : i < drawCount (maskedSessionTurns S 128)) (b : FlockDeploy.Coin) :
    ∃ c : FitCoins (E := F128) S, (maskedSessionDraws numberCodec 128 c.1)[i]? = some (blockMessage S i b) := by
  obtain ⟨c, fit, eq⟩ := Phase.canDraw_exists _ _ (masked_canDraw S b)
  refine ⟨⟨c, (maskedSessionPhase_fits numberCodec 128 .nothing 0 S c).mp fit⟩, ?_⟩
  have h : maskedSessionDraws numberCodec 128 c =
      (drawWidths (maskedSessionTurns S 128)).map (challengeFields b) := eq
  change (maskedSessionDraws numberCodec 128 c)[i]? = _
  rw [← length_drawWidths] at hi
  rw [h, List.getElem?_map, List.getElem?_eq_getElem hi, blockMessage, List.getD_eq_getElem?_getD,
    List.getElem?_eq_getElem hi]
  rfl

/-- Request six words in each discarded zerocheck block. The typed
session determines every other width, including both link points. -/
def blockFields (S : Constraints) (j : ℕ) : ℕ :=
  let r := drawCount (maskedRepetitionTurns S 128)
  if j = 1 ∨ j = r + 2 then 6
  else (drawWidths (maskedSessionTurns S 128)).getD (usedCount r j) 0 / 128

theorem blockFields_link (S : Constraints) : blockFields S 0 = 2 * (24 + S.blocksLog) := by
  unfold blockFields
  dsimp only
  rw [ite_eq_right (by omega), maskedSessionTurns_eq]
  change 2 * (24 + S.blocksLog) * 128 / 128 = _
  exact Nat.mul_div_cancel _ (by decide)

def unpackBlocks (S : Constraints) (cs : List FlockDeploy.Coin) : List Message :=
  (usedBlocks (drawCount (maskedRepetitionTurns S 128)) cs).mapIdx (blockMessage S)

def blockCut (S : Constraints) (j : ℕ) : ℕ :=
  throughDraws (maskedSessionTurns S 128) (usedCount (drawCount (maskedRepetitionTurns S 128)) j)

open Verity.Security
open Claims (Msg)
open Claims.ZKMal (refK)

variable {D : CircuitDescription RowOp} {blindBits width : ℕ}
  {commit : Commitment (Bits blindBits) width} (C : CommitmentCircuit commit)
  (s : DecidedStatement D commit) (least : Nat)

local notation "shape" => Constructions.FlockTyped.constraints C s least
local notation "turns" => maskedSessionTurns (shape) 128
local notation "Draw" => FitCoins (E := F128) (shape)

theorem read_blocks (x : Msg) (count : refK x = drawCount turns + 2) :
    ∃ read : List FlockDeploy.Coin → Draw,
      ReadsThrough C s least read (unpackBlocks shape) (blockCut shape) x ∧
      BeforeFinal C s least (blockCut shape) (refK x) ∧
      blockCut shape (refK x) = (turns).length ∧
      ∀ cs : List FlockDeploy.Coin, cs.length ≤ refK x →
        (read cs).1 = completeMaskedCoins numberCodec 128 shape (unpackBlocks shape cs).flatten :=
  block_reader C s least x count (blockMessage shape) (blockMessage_valid shape)

/-- The simulator uses the honest reader. A complete challenge vector
requires no padding. The tree checks each block before the prover uses it. -/
def readBlocks (x : Msg) (count : refK x = drawCount turns + 2) (cs : List FlockDeploy.Coin) : Draw :=
  ⟨completeMaskedCoins numberCodec 128 shape (unpackBlocks shape (cs.take (refK x))).flatten, by
    obtain ⟨read, _, _, _, eq⟩ := read_blocks C s least x count
    rw [← eq _ (List.length_take_le _ _)]
    exact (read _).2⟩

theorem readBlocks_through (x : Msg) (count : refK x = drawCount turns + 2) :
    ReadsThrough C s least (readBlocks C s least x count) (unpackBlocks shape) (blockCut shape) x ∧
      BeforeFinal C s least (blockCut shape) (refK x) := by
  obtain ⟨read, reads, early, _, eq⟩ := read_blocks C s least x count
  refine ⟨?_, early⟩
  intro cs len j hj
  have same : readBlocks C s least x count cs = read cs := by
    apply Subtype.ext
    change completeMaskedCoins numberCodec 128 shape (unpackBlocks shape (cs.take (refK x))).flatten = _
    rw [List.take_of_length_le len.le]
    exact (eq cs len.le).symm
  rw [same]
  exact reads cs len j hj

open scoped ENNReal

/-- Single-table committed challenges, with the typed prover, actual
field reader and an all-zero dummy opening. The public frame can be
any function of the delivered prefix and round. -/
noncomputable def blockSession (frame : List (Party × Message) → ℕ → Msg)
    (x : Msg) (count : refK x = drawCount turns + 2) :=
  treeSession C s least (fun _ => blockFields shape) (readBlocks C s least x count)
    (unpackBlocks shape) (blockCut shape) frame (fun _ => false, fun _ _ => false)

theorem private_blocks (frame : List (Party × Message) → ℕ → Msg)
    (H : Msg → Msg) (x : Msg) (count : refK x = drawCount turns + 2)
    {δ : ℝ≥0∞} (hide : Claims.Hm96Hiding deployedLeaf.My deployedLeaf.cs δ) (finite : δ ≠ ⊤)
    (large : 25 ≤ least) (small : least ≤ 35) (room : blockLog C s + 3 ≤ least)
    (t : ℕ) (ht : 0 < t) :
    let G := blockSession C s least frame x count
    let ε := prefixError C s least δ
    Claims.ZKmalR H G.k G.prover (atStatement s x) (G.simulatorE t (t * 3 ^ t))
      (fun _ => 4 * ε.toReal + 4 * t * (max ε (logError δ)).toReal + 2 * (1 / 3) ^ t)
      (fun _ => 4 * t * 3 ^ t) := by
  obtain ⟨reads, early⟩ := readBlocks_through C s least x count
  exact private_session C s least (fun _ => blockFields shape) (readBlocks C s least x count) (unpackBlocks shape)
    (blockCut shape) frame (fun _ => false, fun _ _ => false) H x hide finite large small room reads early t ht

end Constructions.FlockTyped.Deployed
