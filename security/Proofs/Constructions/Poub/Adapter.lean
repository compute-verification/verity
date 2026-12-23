import Proofs.Constructions.Core
import Proofs.Constructions.Poub.Verifier
import security.Proofs.Accounting.Memory

/-!
# PoUB and Core: the gap to `Verity.PoUB.Requires`

The only file that reads Core. Core credits `b` bits of incoming traffic to a block when a target `z` its values
determine cannot be had from its memory and local inputs with fewer than `b` more bits (`PoUB.Requires`,
`Accounting.required_incoming`). `requires` states it with each hypothesis named; none is a theorem about the deployed
run.

* `Fresh`: the block's local inputs are a function of `c` declared bits. The rounds would give it; no Lean relates the
  served session to a `Pebbling`.
* `Many`: the target takes at least `2^m` values over the runs. Toward it the deployed tree has the sketch's fiber bound
  at one unit (`ResourceAccounting.Guarantees.SketchRankFiber`), not a count over a store's.
* `Produced`: the block's values determine the target. An accept gives the receipts' SHA-512 values on the logged roots
  (`Audited`); that the device computed the sketches they hash is the random-oracle step (`Receipted`).
* `Located`, `Hard`: for `Accounting.resources_of_materialization` and `PoUB.traffic`, the target's bits at gates of the
  block, and that no circuit of `c` gates and `k` bits gives them. The deployed counterpart of `Hard` is the P2 codec's
  work hardness, an assumption about another model.

**The target decides the credit.** With P2's answers, the units' 64-byte sketches, as the target, `Requires` gives at
most 512 bits a unit (`sketch_width`, `answers_cap`), under 1/128 of the 8,224 bytes a unit that `certify` credits (`credit_gap`). Full
credit needs the units' own bytes as the target, so it needs `Located` for them, not a longer receipt count.
-/

set_option autoImplicit false

namespace Verity.Constructions.Poub.Core

open Verity.Security Verity.Accounting

/-- P2's sketch at 16 rows is 64 bytes, whatever the unit. -/
theorem sketch_size (signs : Array ByteArray) (unit : ByteArray) :
    (_root_.Poub.P2.int32s (_root_.Poub.P2.unitSketch signs unit)).size = 4 * signs.size := by
  unfold _root_.Poub.P2.int32s _root_.Poub.P2.unitSketch
  rw [← Array.foldl_toList, Array.toList_map, ← Array.length_toList]
  have key : ∀ (l : List ByteArray) (acc : ByteArray),
      ((l.map fun row => _root_.Poub.P2.dot row 0 unit).foldl
        (fun acc s => acc ++ _root_.Poub.le 4 (s % 2 ^ 32).toNat) acc).size = acc.size + 4 * l.length := by
    intro l
    induction l with
    | nil => intro acc; rfl
    | cons a l ih =>
      intro acc
      have h4 : ∀ x, (_root_.Poub.le 4 x).size = 4 := fun x => by unfold _root_.Poub.le; simp [← ByteArray.size_data]
      rw [List.map_cons, List.foldl_cons, ih, ByteArray.size_append, h4, List.length_cons]
      omega
  simpa using key signs.toList ByteArray.empty

/-- Checked of the code's constants: at 16 rows a unit's sketch is 512 bits, under 1/128 of the unit's 8,224 bytes. -/
theorem sketch_width {signs : Array ByteArray} (h : signs.size = 16) (unit : ByteArray) :
    8 * (_root_.Poub.P2.int32s (_root_.Poub.P2.unitSketch signs unit)).size = 512 ∧
      128 * 512 < 8 * _root_.Poub.P2.UNIT_BYTES := by
  rw [sketch_size, h]
  exact ⟨rfl, by decide⟩

/-- **The width cap.** With the 64-byte sketches of `L` units as its target, Core's requirement is at most 512 bits a
unit, whatever the runs, the memory and the traffic. -/
theorem answers_cap {W Side : Type} {n L b : Nat} {A : W → Side} {R : W → Bits n} {z : W → Bits (512 * L)}
    (h : PoUB.Requires A R z b) : b ≤ 512 * L :=
  h.width

/-- Under 1/128 of the bits `certify` credits for them. -/
theorem credit_gap {W Side : Type} {n L b : Nat} {A : W → Side} {R : W → Bits n} {z : W → Bits (512 * L)}
    (hL : 0 < L) (h : PoUB.Requires A R z b) : 128 * b < 8 * (_root_.Poub.P2.UNIT_BYTES * L) := by
  have := answers_cap h
  simp only [_root_.Poub.P2.UNIT_BYTES, _root_.Poub.P2.UNIT_BLOCKS, _root_.Poub.P2.BLOCK_BYTES]
  omega

section
variable {W Z L : Type} {Op : Nat → Type} {C : CircuitDescription Op} {p : Placement C L} {c m : Nat}

/-- The block's local inputs are a function of the `c` declared bits. -/
def Fresh (p : Placement C L) (devices : L → Prop) (ticks : Std.Rco Nat) (x : W → C.Trace) (side : W → Bits c) : Prop :=
  ∀ u v, side u = side v → ∀ g, p.supplied devices ticks g → x u g = x v g

/-- The target takes at least `2^m` values over the runs. -/
def Many (z : W → Z) (m : Nat) : Prop := ∀ {N}, possibilities (fun _ => True) z N → 2 ^ m ≤ N

/-- The block's values determine the target. -/
def Produced (p : Placement C L) (devices : L → Prop) (ticks : Std.Rco Nat)
    (eval : ∀ {k}, Op k → Bits k → Bool) (x : W → C.Trace) (z : W → Z) : Prop :=
  (fun w => C.values (p.block devices ticks) (C.evaluate eval (x w))) ⟶[∞,0] z

/-- Each of the target's bits is the value of a gate of the block, or of one that enters it. -/
def Located {I : Type} (p : Placement C L) (devices : L → Prop) (ticks : Std.Rco Nat)
    (eval : ∀ {k}, Op k → Bits k → Bool) (x : W → C.Trace) (z : W → I → Bool) : Prop :=
  Matches (fun _ => True) (fun w => C.evaluate eval (x w)) z
    (fun g => p.block devices ticks g ∨ C.enters (p.block devices ticks) g) (fun _ => True)

/-- No circuit of `c` gates gives the target from the local inputs and `k` more bits. -/
def Hard {I J : Type} (eval : ∀ {k}, Op k → Bits k → Bool) (A : W → I → Bool) (z : W → J → Bool) (c k : Nat) : Prop :=
  A ↛[eval, (fun _ => True), c, k] z

/-- **Core's requirement, its three hypotheses named**: `m` bits less the block's memory and the declared bits. -/
theorem requires [Nonempty Z] (q : Pebbling p) (devices : L → Prop) (ticks : Std.Rco Nat) (legal : q.Legal)
    (eval : ∀ {k}, Op k → Bits k → Bool) {x : W → C.Trace} {side : W → Bits c} {z : W → Z}
    (fresh : Fresh p devices ticks x side) (many : Many z m) (produced : Produced p devices ticks eval x z) :
    PoUB.Requires (fun w => (Pebbling.contents (q.resident devices ticks.lower).length (q.resident devices ticks.lower)
        (C.evaluate eval (x w)), side w))
      (fun w => Pebbling.contents (q.delivered devices ticks) (q.received devices ticks) (C.evaluate eval (x w)))
      z (m - ((q.resident devices ticks.lower).length + c)) :=
  required_incoming q devices ticks legal eval x side fresh z many produced

end

/-! ## The check in Core's period -/

open Verity.Constructions.Core

/-- **An accepted run of Core's period holds a log the deployed check accepts** (`Core.AcceptedRun.report`): the declaration
states the auditor's parameters, the challenger's report is the case, its commitment and signed log, and the relation holds of
it. The session's own rounds came before the report. -/
theorem sound_of_run {I : Rounds.Inputs} {X : Type} {p v challenger : Rounds.Party} {policy : Rounds.Message → Bool}
    {accounting : List (Rounds.Graph I 1)} {input : I challenger X} {observe : X → Rounds.Message}
    {select : Rounds.Message → Option _root_.Poub.P2Protocol.Params}
    {read : Rounds.Message → Option (_root_.Poub.P2Protocol.Commitment × _root_.Poub.P2Protocol.Evidence)}
    (run : AcceptedRun I p v policy accounting)
    (mem : Rounds.network challenger v input observe select
      (fun s r => (read r).any fun x => accepted (verify s x.1 x.2)) ∈ accounting) :
    ∃ m d q i r c e, run.Declared m d ∧ select d = some q ∧ run.SentBy challenger m i r ∧ read r = some (c, e) ∧
      ∃ out s, Relation q c e out s := by
  obtain ⟨m, d, q, i, r, ⟨c, e⟩, hd, hq, hr, he, ok⟩ := run.report mem
  obtain ⟨out, _, ok⟩ := accepted_iff.1 ok
  exact ⟨m, d, q, i, r, c, e, hd, hq, hr, he, out, relation_of_accept ok⟩

end Verity.Constructions.Poub.Core
