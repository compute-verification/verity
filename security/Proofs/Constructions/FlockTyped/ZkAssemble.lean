import Proofs.Constructions.FlockTyped.ZkTableAt

/-! Masked Flock's session rebuilt from the zero-knowledge core's view of its table (`assemble`): the trees from their
leaves in position order, level 0's openings from the opened rows, and each repetition's messages from the covered
numbers, the slices and the levels above level 0. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Common

section assemble
variable {F : Type} [Field F] [CharP F 2] [Extension F] [DecidableEq F]
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F) (packing : Packing F) (ω : ℕ → F)
  (padding : F) {Digest : Type} [Inhabited Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (point : ℕ → F)
  (low : F → ℕ) (S : Constraints) (sl : MaskSlot) (c : MaskedSessionCoins F S) (M : Hm96Leaf leaf saltBits)

/-- **The masked session from the core's view**: level 0's cap from its leaves in position order; each repetition's
    pads' root from its tree's leaves, its covered messages (`messagesAt`), its inner argument's messages and openings,
    and its table's openings, level 0's from the opened rows, their salts and the tree, the others the levels'. -/
def assemble (v : (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).View) :
    MaskedSessionResponse Digest F S :=
  let lv := hiddenLevel S.m
  let layers0 := layersUp node (lv.d - lv.cap)
    ((List.range (2 ^ lv.d)).map (byPosition (c.opened0 low) (c.hidden0 low) v.leaves0.1 v.leaves0.2))
  let depth := innerDepth (padCount S)
  let rep := fun r : Fin 2 =>
    let k := c.rep r
    let at0 := fun p => (c.opened0 low).idxOf p
    let rows0 := k.rows0 low
    let q0 : Queried Digest :=
      ⟨rows0.map fun p => column0 packing (atD (fun _ => 0) v.rows (at0 p), atD (fun _ _ => 0) v.xrows (at0 p)),
        rows0.map fun p => (atD 0 v.salts0 (at0 p)).bits, rows0.map (siblings layers0 (lv.d - lv.cap))⟩
    let layersP := layersUp node depth
      ((List.range (2 ^ depth)).map (byPosition (c.shown low r) (c.unshown low r) (v.leavesP r).1 (v.leavesP r).2))
    let atP := fun j => (c.shown low r).idxOf j
    let js := columnsAt (k := padCount S) low k.inner.columns
    let opens : MaskedOpenings Digest F :=
      ⟨q0 :: (v.lig r).openings,
        ⟨v.tau r, (v.ytau r).bits, js.map fun j => (atD 0 (v.ch r) (atP j), atD 0 (v.cm r) (atP j)),
          js.map (fun j => (atD 0 (v.saltsP r) (atP j)).bits), js.map (siblings layersP depth)⟩⟩
    let sent : MaskedResponse Digest F S :=
      ⟨(layersP.getLastD []).getD 0 default, messagesAt lagrange skip pinned packing S sl c r v.pre,
        ⟨repeatedAt S r v.pre, (v.inner r).1, (v.inner r).2, v.tauCom r,
          List.ofFn (fun i => v.Y1 r (toPadIdx S i)) ++ List.ofFn (v.Y2 r)⟩⟩
    (opens, sent)
  ⟨layers0.getLastD [], (rep 0).2, (rep 1).2, ((rep 0).1, (rep 1).1)⟩

end assemble

end Constructions.FlockTyped
