import Proofs.Flock.Soundness.ExecPlacement
import Proofs.Flock.VBridge.Unit

/-!
# A unit copy's rows in an accepted statement

The first step from an accepted `Flock.Stmt` to `Placed` (`Executable.lean`). The deployed placement
(`Layout.placement`) holds for every layout of an accepted statement, whichever setup accepted it
(`Stmt.setupH`, `Stmt.setupHidden`): template instance `g`'s unit copies, stacked, are rows of the statement's
level-0 matrices at `Layout.col`. `unit_rows` reads one copy out of the stack: in every block of a satisfying
witness, copy `u`'s columns satisfy the unit's rows and its constant holds one.

What `Placed` needs beyond this: the unit's input columns carry their sources (the copies Δ makes, the
deployed `copyAt_block` and its hidden-output form), and the executable's `table` reads the same rows and
leaves as the layout.
-/

set_option autoImplicit false

namespace FlockChain

open FlockSoundness FlockSoundness.Model FlockVBridge Flock

variable {st : Stmt} (L : Layout st) (regs : List (Model.Region st.c.kLog (st.m - st.c.kLog)))

/-- **Copy `u` of template instance `g` satisfies the unit's rows**, with its constant at one, at the copy's
columns in any block of a witness satisfying the accepted statement. -/
theorem unit_rows {g : ℕ} (hg : g < st.c.g) {u : ℕ} (hu : u < st.c.upv) {z : Witness (L.model regs).m}
    (hz : (L.model regs).Satisfies z) (o : Fin (2 ^ (L.model regs).nbl)) :
    (unitRows st L.unit_built).Sat (fun c => bit ((L.model regs).block z o
        (L.col regs hg ((unitRows st L.unit_built).stackCol st.c.upv hu c)))) ∧
      bit ((L.model regs).block z o
        (L.col regs hg ((unitRows st L.unit_built).stackCol st.c.upv hu (unitRows st L.unit_built).one))) = true := by
  have hsat := rowsSat_of_satisfies (L.placement regs hg) hz o
  refine ⟨sat_stack _ _ hu hsat, ?_⟩
  rw [stack_one _ _ hu hsat, (L.placement regs hg).one_eq hz o]
  rfl

/-- A block's bit at a position, `false` outside the block. -/
noncomputable def blockBit {S : Statement} (z : Witness S.m) (o : Fin (2 ^ S.nbl)) (x : ℕ) : Bool :=
  if h : x < 2 ^ S.kLog then bit (S.block z o ⟨x, h⟩) else false

/-- **Copy `u` of template instance `g` satisfies the unit net's rows at its slot**: with `v j` the block's
bit at the slot's position of logical column `j`, each computed row's column is the product of the parities
of the net's `A` and `B` rows there, and the constant's column holds one. -/
theorem unit_netSat {g : ℕ} (hg : g < st.c.g) {u : ℕ} (hu : u < st.c.upv) {z : Witness (L.model regs).m}
    (hz : (L.model regs).Satisfies z) (o : Fin (2 ^ (L.model regs).nbl)) :
    (∀ i : Fin (unitRows st L.unit_built).nComp,
      blockBit z o (st.c.unitRange.slot (g * st.c.upv + u) + upos st.c ((unitRows st L.unit_built).nIn + i.val)) =
        (Verity.Boolean.xorSum ((lunit st.c).a.row ((unitRows st L.unit_built).nIn + i.val)).toList
            (fun j => blockBit z o (st.c.unitRange.slot (g * st.c.upv + u) + upos st.c j)) &&
          Verity.Boolean.xorSum ((lunit st.c).b.row ((unitRows st L.unit_built).nIn + i.val)).toList
            (fun j => blockBit z o (st.c.unitRange.slot (g * st.c.upv + u) + upos st.c j)))) ∧
      blockBit z o (st.c.unitRange.slot (g * st.c.upv + u) + upos st.c (lunit st.c).constPos) = true := by
  obtain ⟨hs, h1⟩ := unit_rows L regs hg hu hz o
  have key : ∀ c : Fin (unitRows st L.unit_built).w,
      blockBit z o (st.c.unitRange.slot (g * st.c.upv + u) + upos st.c c.val) =
        bit ((L.model regs).block z o (L.col regs hg ((unitRows st L.unit_built).stackCol st.c.upv hu c))) := by
    intro c
    have hv := L.col_stackCol regs hg hu c
    unfold blockBit
    rw [dite_eq_left (by rw [← hv]; exact (L.col regs hg _).isLt)]
    exact congrArg (fun x => bit ((L.model regs).block z o x)) (Fin.ext hv.symm)
  have hlog : (lunit st.c).unitLog ≤ 32 := L.lunitLog_le (L.slot_lt hg hu)
  have hs' : (unitRows st L.unit_built).Sat fun c =>
      blockBit z o (st.c.unitRange.slot (g * st.c.upv + u) + upos st.c c.val) := by
    rw [funext key]
    exact hs
  refine ⟨fun i => ?_, ?_⟩
  · have ha := Rows.ofNet_a L.unit_built hlog i
    have hb := Rows.ofNet_b L.unit_built hlog i
    have e := hs' i
    rw [show (fun c : Fin (unitRows st L.unit_built).w =>
        blockBit z o (st.c.unitRange.slot (g * st.c.upv + u) + upos st.c c.val)) =
      (fun j => blockBit z o (st.c.unitRange.slot (g * st.c.upv + u) + upos st.c j)) ∘ Fin.val from rfl,
      ← Spot.Sampling.xorSum_map, ← Spot.Sampling.xorSum_map] at e
    exact e.trans (congrArg₂ (fun x y => Verity.Boolean.xorSum x _ && Verity.Boolean.xorSum y _) ha hb)
  · rw [← L.unitRows_one, key]
    exact h1

end FlockChain
