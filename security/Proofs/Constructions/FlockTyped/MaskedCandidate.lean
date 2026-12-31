module

public import Proofs.Constructions.FlockTyped.MaskedStartCount

/-! Return from the blinded fold to the original batched claim. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security FlockSoundness FlockSoundness.Model
open _root_.Flock (F128)
open FlockSoundness.Refine (fOf)

/-- Outside the row and opening errors, a consistent assignment of pads
gives both the unmasked front checks and a candidate for their batch. -/
theorem maskedFlock_candidate {Digest : Type} [Inhabited Digest] [DecidableEq Digest]
    {Op : Nat → Type} {Blind : Type} {w : Nat}
    (D : CircuitDescription Op) (commit : Commitment Blind w)
    (constraints : DecidedStatement D commit → Constraints)
    (padding : F128) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
    (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (point : ℕ → F128)
    (s : DecidedStatement D commit) (m : MaskedSessionResponse Digest F128 (constraints s))
    (c : MaskedSessionCoins F128 (constraints s)) (second : Bool)
    (rad : ℕ → ℕ) (pool : ℕ → List (Entry Digest))
    (pads : LinkPoints F128 (constraints s) → MaskedCoins F128 (constraints s) →
      Fin (padCount (constraints s)) → F128)
    (ok : maskedFlock D commit constraints lagrange skip pinned packing omega padding node leaf tauLeaf
      saltBits point low s m c = true) :
    let S := constraints s
    let k := if second then c.second else c.first
    let u := if second then m.second else m.first
    let rep := if second then 1 else 0
    let h := pads c.points (if second then c.first else c.second)
    let links := link S c.points
    let a := cover h u.covered
    let f := checkFront lagrange skip pinned packing S (fun i => (links i).lift)
      a.zerocheck a.lincheck a.ringSwitch k.plain
    let lv := fun j => (hiddenSchedule S.m).getD j noLevel
    let size := fun j => 2 ^ (lv j).lanes + if j = 0 then extraLanes else 0
    let word := fun cap => recoveredWord node leaf saltBits cap (lv 0) (size 0) (pool 0)
    let candidates := padList execArith (modelLevel (lv 0)) (lv 0).tPad (lv 0).lanes 2 rep
      (laneTable (word m.root))
    h (Slot.product : Slot S).index = h (Slot.a : Slot S).index * h (Slot.b : Slot S).index →
    (∀ e ∈ maskedRows lagrange skip pinned packing links u.covered u.inner.c k.plain k.pair,
      e.1.eval h = e.2.eval h) →
    (∀ j < (hiddenSchedule S.m).length, ¬ rowDisagrees node leaf saltBits (lv j) (size j) j
      (pool j) (laterEntries low second c (some m))) →
    ¬ SessionLevelError lagrange skip pinned packing omega padding node leaf saltBits low rad
      (fun _ A => A 0) second c m pool →
    ¬ SessionStartError padding rad second pads word c m →
    f.2.2.Holds ∧ Hold f.2.1 ∧ ∃ M ∈ candidates, f.1.Holds packing.pack
      (unpackTable packing S (tableOf (padWit (fOf padding) M))) := by
  intro S k u rep h links a f lv size word candidates closed fixed rows explained good
  obtain ⟨product, front, hand, len, near⟩ := maskedFlock_start D commit constraints lagrange skip pinned
    packing omega padding node leaf tauLeaf saltBits point low s m c second ok rad pool h closed fixed
    rows explained
  refine ⟨product, front, ?_⟩
  by_contra missing
  exact good ⟨fun M mem holds => missing ⟨M, mem, holds⟩, hand, len, near⟩

end Constructions.FlockTyped.Deployed
