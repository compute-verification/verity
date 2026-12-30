import Proofs.Constructions.FlockTyped.DeployedLink
import Proofs.Constructions.FlockTyped.DeployedRows

/-! **The constraints a deployed statement stands for** (`constraintsOf`), read off its layout: the rows of the
matrices `matA` and `matB`, its pin, and its public regions. The deployed circuit fold realizes them (`constraints_fold`) and their regions
are the deployed ones (`constraintsOf_regions`), for every statement whose layout and regions are well formed, which
the deployed setup establishes (`setupH_wf`, `setupHidden_wf`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine
open _root_.Flock (Stmt Setup PT_LOCAL)

/-- The constraints of a deployed statement, with the given regions: its block and block count, its pin, and the rows
    of the two matrices its layout makes (`constraints_A`, `constraints_B`). -/
def constraints (st : Stmt) (h : StmtWF st) (regions : List (Region st.c.kLog (st.m - st.c.kLog))) : Constraints where
  kLog := st.c.kLog
  blocksLog := st.m - st.c.kLog
  six := h.hk6
  rowsA := statementRow st (slotRowA st) (deltaRows (2 ^ st.c.kLog) st.da)
  rowsB := statementRow st (slotRowB st) (deltaRows (2 ^ st.c.kLog) st.db)
  pin := ⟨st.pin, h.pin⟩
  regions := regions

theorem constraints_m (st : Stmt) (h : StmtWF st) (regions : List (Region st.c.kLog (st.m - st.c.kLog))) :
    (constraints st h regions).m = st.m := Nat.sub_add_cancel h.hk

theorem odd_one (n : ℕ) : (n % 2 == 1) = decide ((n : ZMod 2) = 1) := by
  rw [Bool.eq_iff_iff, beq_iff_eq, decide_eq_true_eq, ZMod.natCast_eq_one_iff_odd, Nat.odd_iff]

theorem constraints_A (st : Stmt) (h : StmtWF st) (regions : List (Region st.c.kLog (st.m - st.c.kLog)))
    (i j : Fin (2 ^ st.c.kLog)) : (constraints st h regions).A i j = decide (matA st i.val j.val = 1) :=
  (odd_one _).trans (by rw [matA, ← statementRow_count st _ _ (slotRowA_count st)]; rfl)

theorem constraints_B (st : Stmt) (h : StmtWF st) (regions : List (Region st.c.kLog (st.m - st.c.kLog)))
    (i j : Fin (2 ^ st.c.kLog)) : (constraints st h regions).B i j = decide (matB st i.val j.val = 1) :=
  (odd_one _).trans (by rw [matB, ← statementRow_count st _ _ (slotRowB_count st)]; rfl)

theorem bit_one (x : ZMod 2) : (if decide (x = 1) then 1 else 0 : ZMod 2) = x := by
  revert x; decide

/-- **The deployed circuit fold realizes the constraints**: the model statement of each has the same block, pin and
    matrices, all that `FoldRealizes` reads. -/
theorem constraints_fold (st : Stmt) (h : StmtWF st) (regions : List (Region st.c.kLog (st.m - st.c.kLog))) :
    FoldRealizes st.circuitFold (constraints st h regions).model where
  kLog := rfl
  pin := rfl
  fold α lw ρ v hlw hρ hv col := by
    refine ((stmtOf_fold st h []).fold α lw ρ v hlw hρ hv col).trans (Finset.sum_congr rfl fun i _ => ?_)
    have a : (constraints st h regions).model.A₀ i col = matA st i.val col.val :=
      (congrArg (fun b : Bool => if b then (1 : ZMod 2) else 0) (constraints_A st h regions i col)).trans (bit_one _)
    have b : (constraints st h regions).model.B₀ i col = matB st i.val col.val :=
      (congrArg (fun b : Bool => if b then (1 : ZMod 2) else 0) (constraints_B st h regions i col)).trans (bit_one _)
    rw [a, b]
    rfl
  folded := (stmtOf_fold st h []).folded

/-- The fold `Setup.ofCircuit` hands the verifier realizes the constraints. -/
theorem constraints_ofCircuit_fold (st : Stmt) (h : StmtWF st)
    (regions : List (Region st.c.kLog (st.m - st.c.kLog))) :
    FoldRealizes (Setup.ofCircuit st).fold (constraints st h regions).model := constraints_fold st h regions

/-! ## The regions -/

theorem free_map {kl : ℕ} (l : List ℕ) (h : ∀ b ∈ l, b < kl) :
    (l.pmap (fun b hb => (⟨b, hb⟩ : Fin kl)) h).map Fin.val = l := by
  rw [List.map_pmap]; exact (List.pmap_eq_map ..).trans (List.map_id _)

/-- A deployed region as a typed one: its free bits in order, the bits its mask fixes, and its bytes' bits. -/
def region (kLog blocksLog : ℕ) (reg : _root_.Flock.Region) (h : RegionWF kLog reg) : Region kLog blocksLog where
  free := reg.free.toList.pmap (fun b hb => ⟨b, hb⟩) h.free_lt
  fixed := reg.mask &&& reg.fixed
  bits o i := ((reg.bytes o.val).get! (i.val / 8) >>> (i.val % 8).toUInt8) % 2 == 1
  distinct := List.Nodup.of_map Fin.val (by rw [free_map]; exact h.nodup)
  few := by rw [List.length_pmap, Array.length_toList]; exact h.free_size

theorem region_is (S : Constraints) (reg : _root_.Flock.Region) (h : RegionWF S.kLog reg) :
    RegionIs S (region S.kLog S.blocksLog reg h) reg where
  free := free_map _ h.free_lt
  fixed j _ := by
    have read (x : ℕ) : x.testBit j.val = ((x >>> j.val) % 2 == 1) := by
      rw [Nat.testBit_eq_decide_div_mod_eq, Nat.shiftRight_eq_div_pow]; rfl
    rw [← read, ← read]
    exact Nat.testBit_and ..
  bits _ _ := rfl

theorem regions_are (S : Constraints) : ∀ (l : List _root_.Flock.Region) (h : ∀ reg ∈ l, RegionWF S.kLog reg),
    List.Forall₂ (RegionIs S) (l.pmap (region S.kLog S.blocksLog) h) l
  | [], _ => .nil
  | reg :: l, h => .cons (region_is S reg (h reg List.mem_cons_self))
      (regions_are S l fun x hx => h x (List.mem_cons_of_mem _ hx))

/-- **The constraints a deployed statement stands for**, with its own regions. -/
def constraintsOf (st : Stmt) (h : StmtWF st) (wf : RegionsWF st) : Constraints :=
  constraints st h (st.regions.toList.pmap (region st.c.kLog (st.m - st.c.kLog)) wf.regions)

theorem constraintsOf_blocksLog (st : Stmt) (h : StmtWF st) (wf : RegionsWF st) :
    st.nbl = (constraintsOf st h wf).blocksLog := by
  have := wf.hm
  change st.nbl = st.m - st.c.kLog
  omega

/-- **The typed regions are the deployed ones**, in order. -/
theorem constraintsOf_regions (st : Stmt) (h : StmtWF st) (wf : RegionsWF st) :
    List.Forall₂ (RegionIs (constraintsOf st h wf)) (constraintsOf st h wf).regions st.regions.toList :=
  regions_are (constraintsOf st h wf) st.regions.toList wf.regions

theorem constraintsOf_claims (st : Stmt) (h : StmtWF st) (wf : RegionsWF st) :
    (constraintsOf st h wf).claims = 2 + 2 * st.regions.size := by
  simp [Constraints.claims, constraintsOf, constraints]

end Constructions.FlockTyped.Deployed
