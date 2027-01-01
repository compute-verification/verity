module

public import Proofs.Constructions.FlockTyped.MaskedTerminalLaw
public import Proofs.Constructions.FlockTyped.MaskedLevelCount

/-! Recovering the front and the first blinded fold from the same transcript. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security

variable {F Digest : Type} [Field F] [CharP F 2] [Extension F] [DecidableEq F] [Inhabited Digest] [DecidableEq Digest]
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
/-- Every solution of the pad equations explains the same blinded fold.
Only the initial total and the hand-over equations require the solution. -/
theorem maskedFlock_start (rad : ℕ → ℕ) (pool : ℕ → List (Entry Digest))
    (h : Fin (padCount (constraints s)) → F) :
    let S := constraints s
    let k := if second then c.second else c.first
    let u := if second then m.second else m.first
    let links := link S c.points
    let a := cover h u.covered
    let f := checkFront lagrange skip pinned packing S (fun i => (links i).lift)
      a.zerocheck a.lincheck a.ringSwitch k.plain
    let r := a.opening
    let lv := fun j => (hiddenSchedule S.m).getD j noLevel
    let size := fun j => 2 ^ (lv j).lanes + if j = 0 then extraLanes else 0
    let word := recoveredWord node leaf saltBits m.root (lv 0) (size 0) (pool 0)
    h (Slot.product : Slot S).index = h (Slot.a : Slot S).index * h (Slot.b : Slot S).index →
    (∀ e ∈ maskedRows lagrange skip pinned packing links u.covered u.inner.c k.plain k.pair,
      e.1.eval h = e.2.eval h) →
    (∀ j < (hiddenSchedule S.m).length, ¬ rowDisagrees node leaf saltBits (lv j) (size j) j
      (pool j) (laterEntries low second c (some m))) →
    ¬ SessionLevelError lagrange skip pinned packing ω padding node leaf saltBits low rad
      (fun _ A => A 0) second c m pool →
    f.2.2.Holds ∧ Hold f.2.1 ∧
      Hold (handOver (laneClaim f.1.total r k.plain.opening) r.handOver k.pair) ∧
      r.handOver.padding.length = (hiddenLevel0 S.m).tPad ∧
      HandoverMatches packing ω low padding S (if second then 1 else 0) rad
        (fun _ => word) f.1 r k.opening := by
  intro S k u links a f r lv size word closed fixed rows good
  let o := if second then m.openings.2 else m.openings.1
  obtain ⟨eqs, bit⟩ := maskedFlock_repetition D commit constraints lagrange skip pinned packing ω padding
    node leaf tauLeaf saltBits point low s m c second ok
  obtain ⟨product, front, hand, _, shape⟩ := maskedRepetition_sound_of_rows lagrange skip pinned
    packing ω padding node leaf tauLeaf saltBits point low (if second then 1 else 0)
    m.root links u k o h closed eqs bit fixed
  refine ⟨product, front, hand, ?_, ?_⟩
  · simp only [checkHidden, checkHiddenOn, checkHiddenWith, Bool.and_eq_true, beq_iff_eq] at shape
    exact shape.1.1.2
  · obtain ⟨_, passed⟩ := masked_terminal_check lagrange skip pinned packing ω padding node leaf tauLeaf
      saltBits point low (if second then 1 else 0) m.root links u k o eqs bit
    by_contra missing
    refine good ⟨passed, rows, ?_⟩
    let b := openingBasis lagrange skip pinned packing links u.covered k.plain
    have same : b.basis = f.1.basis := by
      have read_eq := read_checkFront lagrange skip pinned packing links h a k.plain
      rw [show cover h a = u.covered from cover_cover h u.covered] at read_eq
      exact read_eq.2.1
    change ¬ HandoverMatches packing ω low padding S (if second then 1 else 0) rad
      (fun _ => word) b r k.opening
    simp only [HandoverMatches, weightAt, firstFront, initialFront, same] at missing ⊢
    exact missing

end Constructions.FlockTyped
