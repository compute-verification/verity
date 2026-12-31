module

public import Proofs.Constructions.FlockTyped.MaskedTerminalLaw
public import Proofs.Constructions.FlockTyped.OpeningSuffixState

/-! Locate a lost opening invariant on any passing masked session. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security

variable {F Digest : Type} [Field F] [Extension F] [DecidableEq F] [Inhabited Digest] [DecidableEq Digest]
  {Op : Nat → Type} {Blind : Type} {w : Nat}
  (D : CircuitDescription Op) (commit : Commitment Blind w)
  (constraints : DecidedStatement D commit → Constraints)
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F)
  (packing : Packing F) (ω : ℕ → F) (padding : F)
  (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
  (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (point : ℕ → F) (low : F → ℕ)
  (s : DecidedStatement D commit) (m : MaskedSessionResponse Digest F (constraints s))
  (c : MaskedSessionCoins F (constraints s)) (second : Bool)
  (ok : maskedFlock D commit constraints lagrange skip pinned packing ω padding node leaf tauLeaf
    saltBits point low s m c = true)

include ok in
/-- In either repetition, after the first fold, only a lane challenge,
a sample and query block, or the final query can explain recovery. -/
theorem maskedFlock_suffix (rad : ℕ → ℕ) (pool : ℕ → List (Entry Digest)) :
    let S := constraints s
    let k := if second then c.second else c.first
    let u := if second then m.second else m.first
    let o := if second then m.openings.2 else m.openings.1
    let r := u.covered.opening
    let b := openingBasis lagrange skip pinned packing (link S c.points) u.covered k.plain
    let sch := hiddenSchedule S.m
    let R := lastIndex S.m
    let lv := fun j => sch.getD j noLevel
    let size := fun j => 2 ^ (lv j).lanes + if j = 0 then extraLanes else 0
    let word := fun j => recoveredWord node leaf saltBits ((m.root :: r.folds.map (·.cap)).getD j [])
      (lv j) (size j) (pool j)
    let P := HiddenDoomed packing ω low padding S (if second then 1 else 0) rad word b r k.opening o.table
    let A := HiddenLanesDoomed packing ω low padding S (if second then 1 else 0) rad word b r k.opening o.table
    (∀ j < sch.length, ¬ rowDisagrees node leaf saltBits (lv j) (size j) j (pool j)
      (laterEntries low second c (some m))) →
    P 1 → (∃ l, 0 < l ∧ l ≤ R ∧ P l ∧ ¬ A l) ∨
      (∃ l, 0 < l ∧ l < R ∧ A l ∧ ¬ P (l + 1)) ∨
      SessionTerminalError lagrange skip pinned packing ω padding node leaf saltBits low rad second c m pool := by
  intro S k u o r b sch R lv size word P A rows start
  rcases hidden_suffix_chain packing ω low padding S (if second then 1 else 0) rad word b r
      k.opening o.table start with lanes | step | last
  · exact .inl lanes
  · exact .inr (.inl step)
  right
  right
  by_contra good
  have terminal := maskedFlock_terminal D commit constraints lagrange skip pinned packing ω padding node leaf
    tauLeaf saltBits point low s m c second ok rad pool rows good
  have len : sch.length - 1 = R := by simp [sch, R, lastIndex, hiddenSchedule_length, length_schedule]
  have nonzero : lastIndex S.m ≠ 0 := by
    have := levelsAt_ge S.m
    simp only [lastIndex, length_schedule]
    omega
  simp only [HiddenLanesDoomed, nonzero, laneCoins, laneMessages, lt_self_iff_false, ↓reduceIte] at last
  rw [len] at terminal
  obtain ⟨g, near, eq⟩ := terminal last.1
  exact last.2 g near eq

end Constructions.FlockTyped
