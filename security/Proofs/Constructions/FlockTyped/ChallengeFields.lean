module

public import Proofs.Constructions.FlockTyped.PhaseChallenges
public import Proofs.Constructions.FlockTyped.ChallengeTape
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

theorem plain_canDraw (S : Constraints) (b : FlockDeploy.Coin) :
    (sessionPhase numberCodec 128 .nothing 0 S).CanDraw (challengeFields b) := by
  simp only [phase, sessionPhase, repetitionPhase, twicePhase, Phase.CanDraw, fields_single, fields_wide, fields_vector,
    fields_points, and_self, implies_true]

def blockMessage (ts : List Move) (i : ℕ) (b : FlockDeploy.Coin) : Message :=
  challengeFields b ((drawWidths ts).getD i 0)

/-- Every retained block supplies a legal typed draw at its position. -/
theorem blockMessage_valid (S : Constraints) (i : ℕ)
    (hi : i < drawCount (maskedSessionTurns S 128)) (b : FlockDeploy.Coin) :
    ∃ c : FitCoins (E := F128) S, (maskedSessionDraws numberCodec 128 c.1)[i]? = some (blockMessage (maskedSessionTurns S 128) i b) := by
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

/-- Read the two repetitions in order. Both record formats include
one extra challenge at the start of each zerocheck. -/
def unpackBlocks (zk : Bool) (S : Constraints) (cs : List FlockDeploy.Coin) : List Message :=
  let rep := if zk then maskedRepetitionTurns S 128 else repetitionTurns S 128
  let turns := if zk then maskedSessionTurns S 128 else sessionTurns S 128
  (usedBlocks (drawCount rep) cs).mapIdx (blockMessage turns)

theorem unpackBlocks_prefix (zk : Bool) (S : Constraints) {a b : List FlockDeploy.Coin} (h : a <+: b) :
    (unpackBlocks zk S a).flatten <+: (unpackBlocks zk S b).flatten := by
  have mono : unpackBlocks zk S a <+: unpackBlocks zk S b := usedBlocks_mapIdx_prefix _ _ h
  obtain ⟨tail, eq⟩ := mono
  rw [← eq, List.flatten_append]
  exact List.prefix_append _ _

/-- Each block may differ. The format of the draw at that position
determines exactly how many bits enter the live tape. -/
private theorem block_lengths {R C : Type} (p : Phase R C) (back : p.Backs False)
    (valid : ∀ b, p.CanDraw (challengeFields b)) (cs : List FlockDeploy.Coin)
    (count : cs.length = drawCount p.turns) :
    (cs.mapIdx (blockMessage p.turns)).map List.length = drawWidths p.turns := by
  rw [← length_drawWidths] at count
  apply List.ext_getElem
  · simpa only [List.length_map, List.length_mapIdx] using count
  intro i _ hi
  rw [List.getElem_map, List.getElem_mapIdx, blockMessage,
    List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi, Option.getD_some]
  obtain ⟨c, fit, emits⟩ := Phase.canDraw_exists p _ (valid cs[i])
  have widths := Phase.widths p back c fit
  rw [emits] at widths
  have eq := congrArg (fun ws : List ℕ => ws[i]?) widths
  simpa only [List.getElem?_map, List.getElem?_eq_getElem hi, Option.map_some, Option.some.injEq] using eq

theorem unpackBlocks_length (zk : Bool) (S : Constraints) (cs : List FlockDeploy.Coin)
    (count : cs.length = 1 + 2 * (drawCount
      (if zk then maskedRepetitionTurns S 128 else repetitionTurns S 128) + 1)) :
    (unpackBlocks zk S cs).flatten.length =
      if zk then maskedChallengeBits S else challengeBits S := by
  let r := drawCount (if zk then maskedRepetitionTurns S 128 else repetitionTurns S 128)
  have size : (usedBlocks r cs).length = 1 + 2 * r := by
    change cs.length = 1 + 2 * (r + 1) at count
    rw [usedBlocks_length, count]
    simp only [usedCount]
    split_ifs <;> omega
  cases zk
  · have h := block_lengths _ (sessionPhase_backs numberCodec 128 .nothing 0 number_length number_back S)
      (plain_canDraw S) _ (size.trans (drawCount_session S 128).symm)
    have zero := challengeTape_length S _ (zeroCoins_fit S)
    rw [challengeTape_eq S _ (zeroCoins_fit S), List.length_flatten,
      sessionDraws_widths numberCodec 128 number_length number_back S _ (zeroCoins_fit S)] at zero
    rw [List.length_flatten]
    exact (congrArg List.sum h).trans zero
  · have h := block_lengths _ (maskedSessionPhase_backs numberCodec 128 .nothing 0 number_length number_back S)
      (masked_canDraw S) _ (size.trans (drawCount_maskedSession S 128).symm)
    have zero := maskedChallengeTape_length S _ (zeroMaskedCoins_fit S)
    rw [maskedChallengeTape_eq S _ (zeroMaskedCoins_fit S), List.length_flatten,
      maskedSessionDraws_widths numberCodec 128 number_length number_back S _ (zeroMaskedCoins_fit S)] at zero
    rw [List.length_flatten]
    exact (congrArg List.sum h).trans zero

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
      ReadsThrough C s least read (unpackBlocks true shape) (blockCut shape) x ∧
      BeforeFinal C s least (blockCut shape) (refK x) ∧
      blockCut shape (refK x) = (turns).length ∧
      ∀ cs : List FlockDeploy.Coin, cs.length ≤ refK x →
        (read cs).1 = completeMaskedCoins numberCodec 128 shape (unpackBlocks true shape cs).flatten :=
  block_reader C s least x count (blockMessage turns) (blockMessage_valid shape)

/-- The simulator uses the honest reader. A complete challenge vector
requires no padding. The tree checks each block before the prover uses it. -/
def readBlocks (x : Msg) (count : refK x = drawCount turns + 2) (cs : List FlockDeploy.Coin) : Draw :=
  ⟨completeMaskedCoins numberCodec 128 shape (unpackBlocks true shape (cs.take (refK x))).flatten, by
    obtain ⟨read, _, _, _, eq⟩ := read_blocks C s least x count
    rw [← eq _ (List.length_take_le _ _)]
    exact (read _).2⟩

theorem readBlocks_through (x : Msg) (count : refK x = drawCount turns + 2) :
    ReadsThrough C s least (readBlocks C s least x count) (unpackBlocks true shape) (blockCut shape) x ∧
      BeforeFinal C s least (blockCut shape) (refK x) := by
  obtain ⟨read, reads, early, _, eq⟩ := read_blocks C s least x count
  refine ⟨?_, early⟩
  intro cs len j hj
  have same : readBlocks C s least x count cs = read cs := by
    apply Subtype.ext
    change completeMaskedCoins numberCodec 128 shape (unpackBlocks true shape (cs.take (refK x))).flatten = _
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
    (unpackBlocks true shape) (blockCut shape) frame (fun _ => false, fun _ _ => false)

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
  exact private_session C s least (fun _ => blockFields shape) (readBlocks C s least x count) (unpackBlocks true shape)
    (blockCut shape) frame (fun _ => false, fun _ _ => false) H x hide finite large small room reads early t ht

end Constructions.FlockTyped.Deployed
