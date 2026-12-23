import Proofs.Flock.Argument.Masked.Sources.Model
import Proofs.Flock.Claims.ZK.FinExe

/-!
# The final return's level 0 at our table

`q0Zk_opened`: the level-0 positions Core's coins query are among the model's opened positions (the deployed
`q0At_opened`).
-/

set_option autoImplicit false

namespace FlockArgument.Masked

open Verity Verity.Flock Verity.Flock.Argument FlockArgument FlockDeploy
open FlockSoundness FlockSoundness.Discharge FlockSoundness.Discharge.Composed FlockSoundness.Discharge.ZkEveryCoin
open FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge.ZkSession
open Rounds (Message History)

set_option synthInstance.maxSize 100000
set_option synthInstance.maxHeartbeats 1000000 -- instance search over the view's and the randomness's product types

variable {s : Setting} {t : _root_.Flock.Stmt}

/-- `t`'s `--zk` level 0 is a `ZkTab`'s. -/
theorem lv0Zk_eq (z : ZkHidden.ZkTab t) : lv0Zk t = lv0Z z := by
  unfold lv0Zk
  rw [z.hz]

/-- **Repetition `r`'s level-0 query positions at Core's coins are opened positions** (the deployed `q0At_opened`):
each is below `2^d` (`positions_lt_d`), queried by the model's coins (`q0s`, below `2^logLen`), of which there are
`2·q = t_pad`, so `padPos` opens it, at the tree position of some opened position (`coinedOf_s0_val`). -/
theorem q0Zk_opened (z : ZkHidden.ZkTab t) (c : Message × Live s) (r : Fin 2) {p : ℕ}
    (hp : p ∈ q0Zk s t c.2 r.val) :
    p < 2 ^ (lv0Z z).d ∧
      ∃ a : Fin (tabZk z.table t).z.nS, (((tabZk z.table t).T (czZk s t z.table c)).s0 (.inl a)).val = p := by
  obtain ⟨-, -, -, -, ht2, hdim, hlv, -, -⟩ := FlockSoundness.Discharge.ZkExec.zk_schedule_seams _ _ _ _ z.hz
  obtain ⟨-, hL2, -, -, -, -, -⟩ := hdim
  obtain ⟨hd, -, -, -, -, -⟩ := Claims.ZKMal.Masked.zkLevel0 z.hz
  obtain ⟨hrate, -⟩ := FlockSoundness.Discharge.ZkExec.zk_schedule_pad _ _ _ z.hz
  have hd' : (lv0Z z).d = (lv0Z z).cols + (lv0Z z).rate := hd
  have hrate' : (lv0Z z).rate = 1 := hrate
  obtain ⟨hts, hLs, hcs⟩ := tabSizesZ z
  have hseam : FlockSoundness.Refine.LevelSeam (lv0Z z) := hlv 0 (by omega)
  have hq : q0Zk s t c.2 r.val = _root_.Flock.positions (lv0Z z)
      ((Array.range (lv0Z z).q).map fun e => ligCoin s t c.2 r.val (fun sch => sch.k0 + 8) e) := by
    unfold q0Zk
    rw [lv0Zk_eq z]
  rw [hq] at hp
  have hlt : p < 2 ^ (lv0Z z).d := FlockComplete.Replay.Lg.positions_lt_d hseam _ p hp
  refine ⟨hlt, ?_⟩
  have hd1 : (lv0Z z).d = z.table.sch.level₀.logCols + 1 := by
    rw [hcs]
    omega
  obtain ⟨e, he, hep⟩ := Array.mem_iff_getElem.1 hp
  have hsz : (_root_.Flock.positions (lv0Z z)
      ((Array.range (lv0Z z).q).map fun e => ligCoin s t c.2 r.val (fun sch => sch.k0 + 8) e)).size = (lv0Z z).q :=
    FlockSoundness.Refine.positions_size _ hseam _
  have he2 : e < z.table.t / 2 := by
    show e < z.tPad / 2
    have ht2' : z.tPad = 2 * (lv0Z z).q := ht2
    rw [ht2']
    omega
  have hmem : p ∈ (Composed.bodyOf z.table t).queries (czZk s t z.table c).rest := by
    show p ∈ (List.ofFn ((czZk s t z.table c).rest.q0s 0) ++ List.ofFn ((czZk s t z.table c).rest.q0s 1)).map Fin.val
    have hv : ((czZk s t z.table c).rest.q0s r ⟨e, he2⟩).val = p := by
      show (q0Zk s t c.2 r.val)[e]! % 2 ^ z.table.sch.level₀.logLen = p
      rw [hq, getElem!_pos _ e he, hep,
        Nat.mod_eq_of_lt (lt_of_lt_of_le hlt (Nat.pow_le_pow_right (by norm_num) (by omega)))]
    refine List.mem_map.2 ⟨_, ?_, hv⟩
    fin_cases r
    · exact List.mem_append_left _ (List.mem_ofFn.2 ⟨_, rfl⟩)
    · exact List.mem_append_right _ (List.mem_ofFn.2 ⟨_, rfl⟩)
  have hlen : ((Composed.bodyOf z.table t).queries (czZk s t z.table c).rest).length ≤ z.table.t := by
    show ((List.ofFn ((czZk s t z.table c).rest.q0s 0) ++ List.ofFn ((czZk s t z.table c).rest.q0s 1)).map
      Fin.val).length ≤ _
    simp only [List.length_map, List.length_append, List.length_ofFn]
    omega
  obtain ⟨a, ha⟩ := Claims.ZKMal.Masked.FinRep.padPos_mem hlen hmem
    (show p < 2 ^ (z.table.sch.level₀.logCols + 1) by rw [← hd1]; exact hlt)
  exact ⟨a, (Composed.coinedOf_s0_val Claims.ZKMal.Masked.PE _ _ _ hts hLs (.inl a)).trans ha⟩

end FlockArgument.Masked
