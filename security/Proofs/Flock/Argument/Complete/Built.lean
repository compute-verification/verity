import Proofs.Flock.Argument.Complete.Kernel
import Proofs.Flock.VBridge.Family.Structure
import Proofs.Flock.Soundness.Refine.Walk
import Proofs.Flock.Claims.Complete.Zk.Json.Stmt
import Proofs.Flock.Claims.JsonNorm

/-!
# What a built setting gives

Facts of a setting `Session.setting` built (`Built`), each from the setup's accept.
-/

namespace FlockArgument

open _root_.Flock FlockSoundness.Refine in
-- `walk_step` down `Stmt.setupHidden`'s unfolded do-block with a sample and without, a goal per branch
set_option maxHeartbeats 4000000 in
/-- What `Stmt.setupHidden` returns has each region's bytes its free bits (its `checkRegionBytes`). -/
theorem setupHidden_regionBytes {tags : Tags} {cf pf : ByteArray} {coins : Coins} {tables : List (String × ByteArray)}
    {draw partition : Option Lean.Json} {program : Option ByteArray} {st : Stmt}
    (h : Stmt.setupHidden tags cf pf coins tables draw partition program = .ok st) :
    FlockVBridge.Family.RegionBytes st := by
  refine (checkRegionBytes_ok _ _).1 ?_
  cases draw <;> unfold Stmt.setupHidden at h <;> dsimp only at h <;> simp only [throw_bind', pure_bind] at h <;>
    repeat' walk_step
  all_goals
    simp only [pure, Except.pure, Except.ok.injEq] at h
    subst h
    assumption

open Claims.Json (Same) in
theorem same_of_good {j : Lean.Json} (h : Claims.Json.Good j) : Same j j := by
  induction h with
  | null => exact .null
  | bool b => exact .bool b
  | num m => exact .num _
  | str x => exact .str x
  | arr _ ih => exact .arr rfl fun i h₁ _ => ih _ (Array.getElem_mem h₁)
  | obj hm _ ih =>
    refine .obj hm hm (fun _ => rfl) fun k a b ha hb => ?_
    rw [ha] at hb
    obtain rfl := Option.some.inj hb
    exact ih k a ha

open Claims.Json (Same) in
/-- A printable value is alike its rebuilt form. -/
theorem same_norm {j : Lean.Json} (h : Claims.Json.Good j) : Same j (_root_.Flock.norm j) := by
  induction h with
  | null => exact .null
  | bool b => exact .bool b
  | num m => exact .num _
  | str x => exact .str x
  | @arr a _ ih =>
    rw [FlockDeploy.norm_arr]
    exact .arr (by simp) fun i h₁ _ => by
      rw [Array.getElem_map]
      exact ih _ (Array.getElem_mem h₁)
  | @obj m hm _ ih =>
    have hM : (m.map fun _ v => _root_.Flock.norm v).WF := ⟨⟨Std.DTreeMap.Internal.Impl.WF.map hm.out.out⟩⟩
    have hL : m.toList.map (fun p => (p.1, _root_.Flock.norm p.2)) = (m.map fun _ v => _root_.Flock.norm v).toList :=
      (Std.TreeMap.Raw.toList_map (f := fun _ v => _root_.Flock.norm v)).symm
    have hget : ∀ k, (_root_.Flock.normObj (m.toList.map fun p => (p.1, _root_.Flock.norm p.2))).get? k =
        (m.get? k).map _root_.Flock.norm := fun k => by
      have e := (Std.TreeMap.Raw.equiv_iff_toList_eq
        (FlockDeploy.wf_normObj (m.toList.map fun p => (p.1, _root_.Flock.norm p.2))) hM).2
        (by rw [FlockDeploy.toList_normObj, hL, FlockDeploy.toList_ofList_toList hM])
      rw [Std.TreeMap.Raw.get?_eq_getElem?, Std.TreeMap.Raw.get?_eq_getElem?,
        Std.TreeMap.Raw.Equiv.getElem?_eq (FlockDeploy.wf_normObj _) hM e, Std.TreeMap.Raw.getElem?_map hm]
    rw [FlockDeploy.norm_obj]
    refine .obj hm (FlockDeploy.wf_normObj _) (fun k => ?_) fun k a b ha hb => ?_
    · rw [hget]
      cases m.get? k <;> rfl
    · rw [hget, ha] at hb
      obtain rfl := Option.some.inj hb
      exact ih k a ha

/-- The rebuilt form of a printable value is printable. -/
theorem good_norm {j : Lean.Json} (h : Claims.Json.Good j) : Claims.Json.Good (_root_.Flock.norm j) := (same_norm h).good h

/-- The hiding scheme is the one registered under its name. -/
theorem named_hm96 : _root_.Flock.MerkleScheme.hm96Sha512.Named := by
  intro s' h
  have e : _root_.Flock.MerkleScheme.find? _root_.Flock.MerkleScheme.hm96Sha512.id =
      some _root_.Flock.MerkleScheme.hm96Sha512 := rfl
  rw [e] at h
  exact (Option.some.inj h).symm

namespace Stated

open Verity Verity.Flock Verity.Flock.Argument FlockSoundness FlockSoundness.Refine
open FlockComplete.JsonRT (Good SlotOk SampleOk helloJ)
open Lean (Json)

variable {tags : _root_.Flock.Tags} {s : Setting} {t : _root_.Flock.Stmt} (B : Stated tags s t)
include B

theorem tags_eq : t.tags = tags := FlockSoundness.Discharge.HiddenExec.setupHidden_tags B.hidden

/-- The session names its one table. -/
theorem tables : s.spec.tables = #[s.profile.files.tags.table] := by
  rw [B.spec_eq]
  show #[t.tags.table] = _
  rw [B.tags_eq, B.name]

theorem points : s.spec.points = 2 := by rw [B.spec_eq]; rfl

/-- The session's coin tree is the profile's one table's. -/
theorem coinTree : s.spec.coinTree = some (_root_.Flock.Zk.coinSpec #[s.profile.files.tags.table]) := by
  rw [B.spec_eq]
  exact FlockComplete.JsonRT.setupHidden_coinTree B.hidden

theorem leaves : t.merkle = _root_.Flock.MerkleScheme.hm96Sha512 :=
  FlockSoundness.Discharge.Hidden.setupHidden_hm96 B.tags.leaf B.hidden

theorem registered : (_root_.Flock.Setup.ofCircuit t).merkle ∈ _root_.Flock.MerkleScheme.all := by
  show t.merkle ∈ _
  rw [B.leaves]
  simp [_root_.Flock.MerkleScheme.all]

theorem named : (_root_.Flock.Setup.ofCircuit t).merkle.Named := by
  show t.merkle.Named
  rw [B.leaves]
  exact named_hm96

/-- Every region's bytes are its free bits. -/
theorem regions_fit : FlockComplete.RegionsFit t := fun reg h =>
  setupHidden_regionBytes B.hidden reg (Array.mem_toList_iff.2 h)

theorem regions_le : t.regions.size ≤ 1024 :=
  FlockVBridge.Family.spec_regions_le (FlockSoundness.Discharge.Hidden.setupHidden_spec' B.hidden)

/-- The circuit's ranges fold. -/
theorem slots : ∀ r ∈ t.c.ranges.toList, SlotOk t.c r := by
  obtain ⟨ls, h⟩ := FlockSoundness.Discharge.Hidden.parseCommit_check B.tags.untyped
    (FlockSoundness.Discharge.Hidden.setupHidden_spec' B.hidden).parse
  exact FlockComplete.JsonRT.hm_check_kinds h

/-- The verifier's `Hello` is an object whose `coins` is an object, printable with a nonce put in. -/
theorem hello_obj : ∃ m kvs : Std.TreeMap.Raw String Json compare, s.hello = .obj m ∧ m.WF ∧ kvs.WF ∧
    m.get? "coins" = some (.obj kvs) ∧ Good (helloJ (.obj m)) := by
  obtain ⟨m, kvs, hp, h⟩ := FlockComplete.JsonRT.helloZk_of
    (FlockSoundness.Discharge.Hidden.setupHidden_spec' B.hidden).hello
  have hh := B.hello
  rw [B.spec_eq] at hh
  exact ⟨m, kvs, Except.ok.inj (hh.symm.trans hp), h⟩

/-- The honest prover's own record finds its `Hello`. -/
theorem helloOf_ok : ∃ hc, FlockComplete.helloOf s.spec = .ok hc := by
  obtain ⟨m, kvs, hm, -, -, -, hg⟩ := B.hello_obj
  obtain ⟨hz, hc, -⟩ := FlockComplete.JsonRT.canon_ok _ hg
  exact ⟨_, FlockComplete.JsonRT.helloOf_some B.coinTree (B.hello.trans (congrArg Except.ok hm)) hc⟩

/-- The statement's sample is the setting's, rebuilt; it decodes to the statement's instances. -/
theorem sample_ok : s.spec.unitSample = some (_root_.Flock.norm s.sample) ∧ SampleOk s.spec := by
  have h1 : FlockSoundness.Discharge.HiddenExec.setupOne tags s.profile.files.circuitFile
      s.profile.files.publicFile (.tree (_root_.Flock.Zk.coinSpec #[s.profile.files.tags.table])) s.profile.files.tables
      (some (_root_.Flock.norm s.sample)) s.profile.files.partition s.profile.files.program = .ok t := by
    rw [FlockSoundness.Discharge.HiddenExec.setupOne_hidden B.tags.hidden]
    exact B.hidden
  obtain ⟨⟨c, pop, hl, hd⟩, hinst, -⟩ := FlockComplete.JsonRT.setupOne_stmt h1
  have hu := FlockComplete.JsonRT.unitSample_of hl (hd _ rfl)
  have hU : s.spec.unitSample = some (_root_.Flock.norm s.sample) := by
    rw [B.spec_eq]
    simp [_root_.Flock.Stmt.spec, hu, Except.toOption]
  refine ⟨hU, ?_⟩
  obtain ⟨D, hD, hn⟩ := hinst _ hu
  unfold SampleOk
  rw [hU]
  refine ⟨fun hn' => ?_, good_norm B.good, D, hD, by rw [B.spec_eq]; exact hn⟩
  rw [hn'] at hD
  cases hD

theorem sigma_pos : 0 < s.spec.sigma.size := by
  rw [B.spec_eq]
  show 0 < t.sigma.size
  rw [(FlockSoundness.Discharge.Hidden.setupHidden_spec' B.hidden).sigma, _root_.Flock.Sha512.hash_size]
  omega

end Stated

namespace Built

open Verity Verity.Flock Verity.Flock.Argument FlockSoundness FlockSoundness.Refine

variable {s : Setting} {t : _root_.Flock.Stmt} (B : Built s t)
include B

/-- The setup's statement, at the profile's own tags. -/
theorem stated : Stated s.profile.files.tags s t :=
  have h := setupHidden_of_plain B.tags.hidden B.tags.hm96 B.count B.setup
  ⟨B.tags, rfl, h.1, h.2, B.hello, B.good⟩

theorem levels : _root_.Flock.fast100 t.m = some (levelsOf t) := by
  obtain ⟨sch, h⟩ := Option.isSome_iff_exists.1 B.sch
  unfold levelsOf
  rw [h]
  rfl

/-- `fast100` has a schedule only for sizes from 22 to 35. -/
theorem size : 22 ≤ t.m ∧ t.m ≤ 35 := FlockVBridge.Family.fast100_range B.levels

theorem wf : StmtWF t ∧ RegionsWF t := plain_wf B.tags.hidden B.tags.hm96 B.count B.setup

end Built

open Verity.Flock.Argument in
/-- The bytes at position 2 of a session's run are its root. -/
theorem runBytes_root {s : Setting} {first : Rounds.Message} {ω : Live s} {n : ByteArray} {run : Session} {b : ByteArray}
    (h : run.root = some b) : (runBytes s first ω n run).getD 2 .empty = b := by
  rw [runBytes_getD (by rw [turns_length]; omega)]
  unfold runByte honestAt
  simp only [show ¬ (2 = 1) by omega, show ¬ (2 = 0) by omega, show 2 % 2 = 0 from rfl, ↓reduceIte, h, Option.map_some]
  exact bytesOf_some (toBytes_ofBytes b)

end FlockArgument
