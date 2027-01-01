module

public import Proofs.Constructions.FlockTyped.MaskedTerminalBound

/-! Reading the final query guarantee backwards from the verifier. -/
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
/-- Both repetitions pass their checks on the same link points and root. -/
theorem maskedFlock_repetition :
    let S := constraints s
    let k := if second then c.second else c.first
    let u := if second then m.second else m.first
    let o := if second then m.openings.2 else m.openings.1
    let test := checkMaskedRepetition lagrange skip pinned packing ω padding node leaf tauLeaf
      saltBits point low S (if second then 1 else 0) m.root (link S c.points) u k o
    Hold test.1 ∧ test.2 = true := by
  simp only [maskedFlock, maskedChecks, sessionDecision, Wide.tabulate_id, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq,
    List.mem_append] at ok
  cases second
  · exact ⟨fun e he => ok.2 e (.inl he), ok.1.1⟩
  · exact ⟨fun e he => ok.2 e (.inr he), ok.1.2⟩

include ok in
/-- Outside row recovery and final query errors, a passing session
with a good fold has a nearby table explaining the last lane claim. -/
theorem maskedFlock_terminal (rad : ℕ → ℕ) (pool : ℕ → List (Entry Digest)) :
    let S := constraints s
    let k := if second then c.second else c.first
    let u := if second then m.second else m.first
    let o := if second then m.openings.2 else m.openings.1
    let r := u.covered.opening
    let b := openingBasis lagrange skip pinned packing (link S c.points) u.covered k.plain
    let sch := hiddenSchedule S.m
    let R := sch.length - 1
    let lv := fun j => sch.getD j noLevel
    let size := fun j => 2 ^ (lv j).lanes + if j = 0 then extraLanes else 0
    let word := recoveredWord node leaf saltBits ((m.root :: r.folds.map (·.cap)).getD R [])
      (lv R) (size R) (pool R)
    let W := weightAt ω low S b k.plain.opening R lv
    let A := (lanes (hiddenBefore packing ω low padding S (if second then 1 else 0)
      r k.opening o.table R).claim r.last k.plain.opening.rounds).1
    (∀ j < sch.length, ¬ rowDisagrees node leaf saltBits (lv j) (size j) j (pool j)
      (laterEntries low second c (some m))) →
    ¬ SessionTerminalError lagrange skip pinned packing ω padding node leaf saltBits low rad second c m pool →
    Folds packing ω S rad word (lastIndex S.m) W k.plain.opening.rounds →
    ∃ g, Near packing ω (levelOf S.m (lastIndex S.m)) (rad (lastIndex S.m)) word g ∧
      A = (foldedAt W k.plain.opening.rounds g).inner := by
  intro S k u o r b sch R lv size word W A rows good fold
  obtain ⟨eqs, bit⟩ := maskedFlock_repetition D commit constraints lagrange skip pinned packing ω padding
    node leaf tauLeaf saltBits point low s m c second ok
  obtain ⟨eq, passed⟩ := masked_terminal_check lagrange skip pinned packing ω padding node leaf tauLeaf
    saltBits point low (if second then 1 else 0) m.root (link S c.points) u k o eqs bit
  by_contra missing
  exact good ⟨passed, eq, rows, fold, fun g near h => missing ⟨g, near, h⟩⟩

end Constructions.FlockTyped
