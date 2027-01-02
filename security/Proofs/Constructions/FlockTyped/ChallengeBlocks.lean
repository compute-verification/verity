module

public import Proofs.Constructions.FlockTyped.ChallengeCount

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds
open _root_.Flock (F128)
open Claims (Msg)
open Claims.ZKMal (refK)

private theorem erase_prefix {α : Type} {a b : List α} (h : List.IsPrefix a b) (i : ℕ) :
    List.IsPrefix (a.eraseIdx i) (b.eraseIdx i) := by
  obtain ⟨tail, rfl⟩ := h
  induction a generalizing i with
  | nil => simp
  | cons x xs ih =>
    cases i with
    | zero => exact List.prefix_append xs tail
    | succ i => exact List.cons_prefix_cons.mpr ⟨rfl, ih i⟩

/-- Challenge zero supplies the two link points. Each repetition begins
with one unused block. Erasing the first shifts the second back one place.
The challenge tree still checks both openings. -/
def usedBlocks {α : Type} (r : ℕ) (cs : List α) : List α :=
  (cs.eraseIdx 1).eraseIdx (1 + r)

def usedCount (r j : ℕ) : ℕ :=
  let k := if 1 < j then j - 1 else j
  if 1 + r < k then k - 1 else k

theorem usedBlocks_length {α : Type} (r : ℕ) (cs : List α) :
    (usedBlocks r cs).length = usedCount r cs.length := by
  simp only [usedBlocks, usedCount, List.length_eraseIdx]

theorem usedBlocks_prefix {α : Type} (r : ℕ) {a b : List α} (h : List.IsPrefix a b) :
    List.IsPrefix (usedBlocks r a) (usedBlocks r b) :=
  erase_prefix (erase_prefix h _) _

theorem usedBlocks_mapIdx_prefix {α β : Type} (r : ℕ) (emit : ℕ → α → β)
    {a b : List α} (h : a <+: b) :
    (usedBlocks r a).mapIdx emit <+: (usedBlocks r b).mapIdx emit := by
  obtain ⟨tail, eq⟩ := usedBlocks_prefix r h
  rw [← eq, List.mapIdx_append]
  exact List.prefix_append _ _

/-- Exactly the two intervening blocks are omitted. -/
theorem usedBlocks_eq {α : Type} (link first second : α) (xs ys : List α) :
    usedBlocks xs.length (link :: first :: (xs ++ second :: ys)) = link :: (xs ++ ys) := by
  simp only [usedBlocks, List.eraseIdx_cons_succ, List.eraseIdx_zero, List.tail_cons,
    Nat.add_comm 1 xs.length]
  rw [List.eraseIdx_append_of_length_le (le_refl _), Nat.sub_self]
  rfl

theorem usedCount_schedule {r k draws : ℕ} (pos : 0 < r) (twice : draws = 1 + 2 * r)
    (count : k = draws + 2) :
    usedCount r k = draws ∧ ∀ j < k, usedCount r j < draws := by
  simp only [usedCount]
  constructor
  · split_ifs <;> omega
  · intro j hj
    split_ifs <;> omega

variable {D : CircuitDescription RowOp} {blindBits width : ℕ}
  {commit : Commitment (Bits blindBits) width} (C : CommitmentCircuit commit)
  (s : DecidedStatement D commit) (least : Nat)

local notation "shape" => Constructions.FlockTyped.constraints C s least
local notation "turns" => maskedSessionTurns (shape) 128
local notation "rep" => drawCount (maskedRepetitionTurns (shape) 128)
local notation "Draw" => FitCoins (E := F128) (shape)

/-- A local check on each retained block suffices. The prover and
simulator can use the same reader after every verified block. -/
theorem block_reader (x : Msg) (count : refK x = drawCount turns + 2)
    (emit : ℕ → FlockDeploy.Coin → Message)
    (valid : ∀ i < drawCount turns, ∀ b, ∃ c : Draw,
      (maskedSessionDraws numberCodec 128 c.1)[i]? = some (emit i b)) :
    let unpack := fun cs => (usedBlocks rep cs).mapIdx emit
    let cut := fun j => throughDraws turns (usedCount rep j)
    ∃ read : List FlockDeploy.Coin → Draw,
      ReadsThrough C s least read unpack cut x ∧ BeforeFinal C s least cut (refK x) ∧
      cut (refK x) = (turns).length ∧
      ∀ cs : List FlockDeploy.Coin, cs.length ≤ refK x →
        (read cs).1 = completeMaskedCoins numberCodec 128 shape (unpack cs).flatten := by
  intro unpack cut
  have pos : 0 < rep := by rw [drawCount_maskedRepetition]; omega
  obtain ⟨last, early⟩ := usedCount_schedule pos (drawCount_maskedSession shape 128) count
  have size (cs : List FlockDeploy.Coin) (_ : cs.length ≤ refK x) :
      (unpack cs).length = usedCount rep cs.length := by
    simp only [unpack, List.length_mapIdx, usedBlocks_length]
  have stable (a b : List FlockDeploy.Coin) (_ : b.length = refK x) (h : List.IsPrefix a b) :
      List.IsPrefix (unpack a) (unpack b) := usedBlocks_mapIdx_prefix rep emit h
  apply (challenge_reader_iff C s least unpack x (usedCount rep) last early size stable).mpr
  intro cs len i hi
  have lt := hi
  rw [size cs len.le, len, last] at lt
  rw [List.getElem?_eq_getElem hi]
  unfold unpack
  rw [List.getElem_mapIdx]
  exact valid i lt _

end Constructions.FlockTyped.Deployed
