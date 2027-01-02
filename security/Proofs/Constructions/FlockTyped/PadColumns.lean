module

public import Proofs.Constructions.FlockTyped.PadDraws
public import Proofs.Constructions.FlockTyped.MaskedPads
public import Proofs.Constructions.FlockTyped.Counts.Comparison

/-! Recover pad columns using independent continuations from their root. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Common
open _root_.Flock (F128)

variable {Digest : Type} [DecidableEq Digest] {S : Constraints}
  (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
  (saltBits : ℕ) (second : Bool)
  (sent : MaskedSessionCoins F128 S → MaskedSessionResponse Digest F128 S)
  (read : MaskedSessionCoins F128 S → Option (MaskedSessionResponse Digest F128 S))

def columnRoot (p : ColumnPrefix F128 S) :=
  let m := sent ⟨p.1, p.2, p.2⟩
  (if second then m.second else m.first).pads

def columnMissing (p : ColumnPrefix F128 S) (c : MaskedSessionCoins F128 S)
    (runs : List (MaskedSessionCoins F128 S)) : Prop :=
  let depth := innerDepth (padCount S)
  let saved := savedColumn node leaf saltBits packing.bit (columnRoot second sent p)
    depth (padEntries second read)
  ∃ j < 2 ^ depth, (saved [c] j).isSome = true ∧ saved runs j = none

def columnClash (c : MaskedSessionCoins F128 S)
    (runs : List (MaskedSessionCoins F128 S)) : Prop :=
  let depth := innerDepth (padCount S)
  ∃ m, read c = some m ∧
  let root := (if second then m.second else m.first).pads
  let saved := columnTable node leaf saltBits packing.bit root depth (padEntries second read) runs
  let k := if second then c.second else c.first
  let o := if second then m.openings.2 else m.openings.1
  columnCollision node leaf saltBits packing.bit root depth saved
    (columnsAt (k := padCount S) low k.inner.columns) o.inner ≠ none

noncomputable def columnCollisionRate (elements : List F128) (n : ℕ) :=
  let cs := everyMaskedSession elements S
  let trials := Transfer.pairs cs (seqs (maskedDraws elements S) n)
  let clash := fun t : MaskedSessionCoins F128 S × List (MaskedCoins F128 S) =>
    let p := columnPrefix second t.1
    columnClash node leaf saltBits second read t.1 (t.2.map (columnJoin second p))
  (hits trials clash : ℝ) / trials.length

noncomputable def columnRate (elements : List F128) (n : ℕ) :=
  ((2 ^ innerDepth (padCount S) : ℕ) : ℝ) / (Real.exp 1 * n) +
    columnCollisionRate node leaf saltBits second read elements n

theorem column_rate (elements : List F128) (many : everyMaskedSession elements S ≠ [])
    (n : ℕ) (pos : 0 < n) :
    let cs := everyMaskedSession elements S
    ∃ pool : ColumnPrefix F128 S → List (MaskedSessionCoins F128 S),
      (hits cs (fun c => let p := columnPrefix second c
        columnMissing node leaf saltBits second sent read p c (pool p) ∨
        columnClash node leaf saltBits second read c (pool p)) : ℝ) ≤
        columnRate node leaf saltBits second read elements n * cs.length := by
  intro cs
  let N := 2 ^ innerDepth (padCount S)
  let runs := fun p (ys : List (MaskedCoins F128 S)) => ys.map (columnJoin second p)
  obtain ⟨pick, _, bound⟩ := missing_or_collision cs many _ _ _ (columnPrefix second)
    (column_split elements S second) (fun p _ => column_back second p) n ((N : ℝ) / (Real.exp 1 * n))
    (fun p c ys => columnMissing node leaf saltBits second sent read p c (runs p ys))
    (fun p c ys => columnClash node leaf saltBits second read c (runs p ys)) (by
      intro p _
      have lost := hits_unsaved node leaf saltBits packing.bit (columnRoot second sent p)
        (innerDepth (padCount S)) (fun y => padEntries second read (columnJoin second p y))
        (maskedDraws elements S) n pos
      simpa only [columnMissing, savedColumn, runs, List.flatMap_map, List.flatMap_cons,
        List.flatMap_nil, List.append_nil, Function.comp_def] using lost)
  exact ⟨fun p => runs p (pick p), bound⟩

end Constructions.FlockTyped.Deployed
