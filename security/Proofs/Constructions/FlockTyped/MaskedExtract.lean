module

public import Proofs.Constructions.FlockTyped.MaskedRecovery
public import Proofs.Constructions.FlockTyped.MaskedLinkCount

/-! Which errors can explain a passing session with failed extraction? -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Rounds.Execution
open _root_.Flock (F128)

/-- Fix either repetition. The extractor uses only its seed. The pads and
later row pools are analysis parameters and need not be computable by it. -/
theorem masked_extract {Digest : Type} [Inhabited Digest] [DecidableEq Digest]
    {Op : Nat → Type} {Blind : Type} {w : Nat}
    (D : CircuitDescription Op) (eval : ∀ {n}, Op n → Bits n → Bool) (commit : Commitment Blind w)
    (constraints : DecidedStatement D commit → Constraints)
    (decode : (s : DecidedStatement D commit) → Table (constraints s) → Opening D (Blind := Blind))
    (decodes : DecodeCorrect D eval commit constraints decode)
    (s : DecidedStatement D commit) (padding : F128) (second : Bool)
    (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
    (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (point : ℕ → F128)
    (coin : Codec F128) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
    (σ : Strategy) (d : MaskedSessionResponse Digest F128 (constraints s))
    (shape : (maskedSessionPhase coin bits digest width (constraints s)).Shaped d)
    (seed : List (MaskedSessionCoins F128 (constraints s))) (fits : ∀ c ∈ seed, c.Fit)
    (c : MaskedSessionCoins F128 (constraints s)) (fit : c.Fit)
    (m : MaskedSessionResponse Digest F128 (constraints s))
    (large : 25 ≤ (constraints s).m) (small : (constraints s).m ≤ 35)
    (rad : ℕ → ℕ) (later : Bool × Fin (levelsAt (constraints s).m - 1) →
      MaskedSessionCoins F128 (constraints s) → List (Entry Digest))
    (pads : LinkPoints F128 (constraints s) → MaskedCoins F128 (constraints s) →
      Fin (padCount (constraints s)) → F128) :
    let S := constraints s
    let run := maskedRunResponse coin bits digest width D commit constraints s σ
    let k := if second then c.second else c.first
    let u := if second then m.second else m.first
    let rep := if second then 1 else 0
    let h := pads c.points (if second then c.first else c.second)
    let links := link S c.points
    let lv := fun j => (hiddenSchedule S.m).getD j noLevel
    let size := fun j => 2 ^ (lv j).lanes + if j = 0 then extraLanes else 0
    let root := seed.flatMap fun t => maskedEntries low t (run t)
    let pool := maskedPools root later c second
    let word := fun cap => recoveredWord node leaf saltBits cap (lv 0) (size 0) root
    let tables := fun cap => maskedTables S padding rep (word cap)
    run c = some m →
    maskedFlock D commit constraints lagrange skip pinned packing omega padding node leaf tauLeaf
      saltBits point low s m c = true →
    ¬ (∃ a, (maskedExtractor node leaf saltBits padding rep (decode s) seed).extract
      (fun t => (t, run t)) = some a ∧ Relation D eval commit s.toCircuitStatement a) →
    ¬ (h (Slot.product : Slot S).index = h (Slot.a : Slot S).index * h (Slot.b : Slot S).index ∧
       ∀ e ∈ maskedRows lagrange skip pinned packing links u.covered u.inner.c k.plain k.pair,
         e.1.eval h = e.2.eval h) ∨
    (∃ j < (hiddenSchedule S.m).length, rowDisagrees node leaf saltBits (lv j) (size j) j
      (pool j) (laterEntries low second c (run c))) ∨
    SessionLevelError lagrange skip pinned packing omega padding node leaf saltBits low rad
      (fun _ A => A 0) second c m pool ∨
    SessionStartError padding rad second pads word c m ∨
    SessionFrontError lagrange skip pinned packing second pads tables c m ∨
    LinkAny S (tables m.root) links := by
  intro S run k u rep h links lv size root pool word tables parsed ok failed
  by_contra no
  simp only [not_or, not_not] at no
  obtain ⟨valid, rows, explained, good, front, linked⟩ := no
  simp only [parsed, not_exists, not_and] at rows
  apply failed
  apply masked_recovery node leaf saltBits D eval commit constraints decode decodes s padding rep
    coin bits digest width σ d shape seed fits c fit m parsed
  exact maskedFlock_table D commit constraints padding node leaf tauLeaf saltBits point s m c second
    large small rad pool pads ok valid.1 valid.2 rows explained good front linked

end Constructions.FlockTyped.Deployed
