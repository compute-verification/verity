module

public import Proofs.Constructions.FlockTyped.DeployedOpeningConverseFinal
public import Proofs.Constructions.FlockTyped.DeployedOpeningForwardLoop

/-! The deployed opening's level loop runs where the typed check's levels above level 0 accept (`loop_of_typed`),
from any typed state after level 0: Flock's own, or masked Flock's. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed.Converse
open Constructions.FlockTyped Constructions.FlockTyped.Deployed
open _root_.Flock (F128 F256 LigeritoProof Round LState)
open _root_.Flock.RecAlgebra (RunsT RunsL)
open FlockSoundness.Refine (lforIn_range_eq)

/-- **The coin counts the deployed run reads above level 0**: `Answered` at every level l ≥ 1. -/
structure AnsweredAbove (m : ℕ) (C : Array (Array F128)) (k : ℕ) : Prop where
  lanes : ∀ l < levelsAt m, 1 ≤ l → ∀ i < (levelAt m l).lanes, (C[startAt m k l + i]!).size = 2
  samples : ∀ l, l + 1 < levelsAt m → 1 ≤ l →
    (C[startAt m k l + (levelAt m l).lanes]!).size = (levelAt m l).cols + 1 ∧
      (C[startAt m k l + (levelAt m l).lanes + 1]!).size = 1 ∧
      (C[startAt m k l + (levelAt m l).lanes + 2]!).size = (levelAt m l).cols + 1 ∧
      (C[startAt m k l + (levelAt m l).lanes + 3]!).size = 1
  queries : ∀ l < levelsAt m, 1 ≤ l → (C[queryAt m k l]!).size = (levelAt m l).queries ∧
    (C[queryAt m k l + 1]!).size = Nat.log2 ((levelAt m l).queries - 1) + 1 ∧ (C[queryAt m k l + 2]!).size = 1

theorem Answered.above {m : ℕ} {C : Array (Array F128)} {k : ℕ} (h : Answered m C k) : AnsweredAbove m C k :=
  ⟨fun l hl _ => h.lanes l hl, fun l hl _ => h.samples l hl, fun l hl _ => h.queries l hl⟩

/-- **The deployed level loop runs where the typed levels above level 0 accept**: from the deployed state beside
the typed state `a₁` after level 0 (`Sim` at level 1), on coins with the counts the loop reads (`AnsweredAbove`) and
a proof whose lists and paths above level 0 have the shape it reads, the loop runs to its end beside the typed state
after the last level. -/
theorem loop_of_typed {ms : _root_.Flock.MerkleScheme} {word : F128 → Word}
    {leaf : List Word → List Bool → ByteArray} (hh : Hashes ms word leaf) (salted : ms.saltBytes ≠ 0)
    (pack : Word → F128) (hpw : ∀ x, pack (word x) = x) (S : Constraints) (sch : _root_.Flock.Schedule)
    (hM : MatchesAbove S.m sch) (cap : Array ByteArray) (p : LigeritoProof) (C : Array (Array F128)) (k : ℕ)
    (hans : AnsweredAbove S.m C k) (hyr : p.finalProof.yr.size = 2 ^ (lastCols S.m + 1))
    (hmsz : p.messages.size = msgAt S.m (levelsAt S.m - 1) + 4)
    (hosz : p.oodValues.size = 2 * (levelsAt S.m - 1) + 1) (hcsz : p.claimNonces.size = 3 * (levelsAt S.m - 1) + 2)
    (hqsz : p.queryNonces.size = levelsAt S.m) (hnsz : p.consistencyNonces.size = levelsAt S.m)
    (hwid : ∀ l < levelsAt S.m, 1 ≤ l → Widths S.m cap p l)
    (hpaths : ∀ l < levelsAt S.m, 1 ≤ l → PathsAt S.m ms.node leaf (8 * ms.saltBytes) word cap p (roundsOf C) k l)
    (a₁ : Carried F128 F128 × List (List ByteArray) × List (List ℕ))
    (v₀ : ℕ × Array ByteArray × Array (Array F256) × ℕ) (st₀ : LState) (kk₀ : ℕ)
    (h₀ : Sim S.m p (roundsOf C) k 1 v₀ st₀ ⟨roundsOf C, kk₀, ByteArray.empty⟩ a₁.1) :
    let L := lastOf pack word S.m p (roundsOf C) k (typedFrom pack word S.m p (roundsOf C) k a₁ (levelsAt S.m - 1)).1
    ∃ v' st' k', RunsL C (forIn [:sch.levels.size - 1] v₀ (levelBody ms sch p)) st₀ kk₀ k' v' st' ∧
      (k' = startAt S.m k (levelsAt S.m - 1) + 7 ∧
        (st'.s = wide L.1.claim.1 ∧ st'.oods = (L.1.samples.map oodCtx).toArray ∧
          st'.conss = (L.1.cons.map consCtx).toArray) ∧
        st'.ood = p.oodValues.size ∧ st'.qn = p.queryNonces.size ∧ st'.cn = p.consistencyNonces.size ∧
        st'.cbn = p.claimNonces.size ∧ v'.2.2.1 = levelArrays L.1.levels ∧ v'.2.2.2 = lastCols S.m) := by
  intro L
  obtain ⟨hn, hk0, hext, hsz, hdim, h3, hlv⟩ := hM
  have hcols : ∀ l, (levelAt S.m l).cols = S.m - 7 - firstLanes S.m - 3 * l := fun l => rfl
  have hc3 := (hlv (levelsAt S.m - 1) (by omega) (by omega)).2.2.2.2.2.2.2.2.2.2
  rw [hcols] at hc3
  have hmR : msgAt S.m (levelsAt S.m - 1) = firstLanes S.m + 4 + 7 * (levelsAt S.m - 1 - 1) := by
    simp only [msgAt]; rw [ite_eq_right (by omega)]
  refine loop_runs_range _ (sch.levels.size - 1)
    (fun i v st kk => Sim S.m p (roundsOf C) k (i + 1) v st ⟨roundsOf C, kk, ByteArray.empty⟩
      (typedFrom pack word S.m p (roundsOf C) k a₁ (i + 1)).1)
    (fun v st kk => kk = startAt S.m k (levelsAt S.m - 1) + 7 ∧
      (st.s = wide L.1.claim.1 ∧ st.oods = (L.1.samples.map oodCtx).toArray ∧
        st.conss = (L.1.cons.map consCtx).toArray) ∧
      st.ood = p.oodValues.size ∧ st.qn = p.queryNonces.size ∧ st.cn = p.consistencyNonces.size ∧
      st.cbn = p.claimNonces.size ∧ v.2.2.1 = levelArrays L.1.levels ∧ v.2.2.2 = lastCols S.m)
    ?hmid ?hlast v₀ st₀ kk₀ (by omega) h₀
  case hmid =>
    intro i v st kk hi hsim
    unfold levelBody
    have hl := hlv (i + 1) (by omega) (by omega)
    have hsl := hans.samples (i + 1) (by omega) (by omega)
    have hql := hans.queries (i + 1) (by omega) (by omega)
    have hla : (levelAt S.m (i + 1)).lanes = 4 := levelAt_lanes _ _ (by omega)
    have hqa : queryAt S.m k (i + 1) = startAt S.m k (i + 1) + (levelAt S.m (i + 1)).lanes + 2 + 1 + 1 := by
      unfold queryAt; rw [ite_eq_left (by omega)]
    have hpre := pre_of_sim hsim
    have hmi : msgAt S.m (i + 1) = firstLanes S.m + 4 + 7 * i := by simp [msgAt]
    obtain ⟨htr, hmsg, hood, hcbn, hqn, hcn, hoods, hconss⟩ := hpre
    have hmc : _root_.Flock.merkleCheck ms v.2.1 (sch.levels.getD (i + 1) default).cap
        (sch.levels.getD (i + 1) default).d
        (_root_.Flock.positions (sch.levels.getD (i + 1) default) C[queryAt S.m k (i + 1)]!) (p.recursiveProofs[i]!).rows
        (p.recursiveProofs[i]!).siblings (p.recursiveProofs[i]!).salts
        (2 ^ (sch.levels.getD (i + 1) default).lanes) = .ok () := by
      rw [hsim.prev]
      exact merkle_of_paths hh salted S.m cap p (roundsOf C) k (i + 1) (by omega) _ hl.2.1 hl.2.2.2.1 hl.2.2.2.2.1
        hl.2.2.2.2.2.1 hl.2.2.2.2.2.2.1 hl.1 _ _ _ (by simp [openedAt, show i + 1 < levelsAt S.m - 1 by omega]) _
        (coinsAt_roundsOf C _).symm (by rw [hql.1, hl.2.1]) (hwid _ (by omega) (by omega)) (hpaths _ (by omega) (by omega))
    have hmc' := FlockSoundness.Refine.merkleCheck_rows hmc
    rw [FlockSoundness.Refine.positions_size _ hl.1] at hmc'
    have hsp := hsim.split
    have hat := hsim.at_
    dsimp only at hat
    subst hat
    try dsimp only
    rw [ite_eq_right (show ¬ v.1 < 4 by omega)]
    try dsimp only
    rw [lforIn_range_eq 4]
    refine RunsL.ex_bind_at (startAt S.m k (i + 1) + (levelAt S.m (i + 1)).lanes) (lanes_runs p 4 0 #[] _ _
      (fun j hj => hans.lanes (i + 1) (by omega) (by omega) j (by omega)) (by rw [hmsg]; omega)) (by rw [hla]) ?_
    try dsimp only
    rw [ite_eq_left (show i + 1 < sch.levels.size - 1 by omega)]
    refine RunsL.ex_bind (RunsL.lift (RunsT.absorbBytes _)) ?_
    refine RunsL.ex_bind_at (startAt S.m k (i + 1) + (levelAt S.m (i + 1)).lanes + 2)
      (_root_.Flock.RecAlgebra.oodIntro_runs (by omega) (by rw [hsl.1]; simp [levelAt] at hsp ⊢; omega) hsl.2.1
        (Array.getElem?_eq_getElem (by dsimp only; omega)) (Array.getElem?_eq_getElem (by dsimp only; omega))
        (by dsimp only; omega)) rfl ?_
    refine RunsL.ex_bind_at (queryAt S.m k (i + 1))
      (_root_.Flock.RecAlgebra.oodIntro_runs (by omega) (by rw [hsl.2.2.1]; simp [levelAt] at hsp ⊢; omega) hsl.2.2.2
        (Array.getElem?_eq_getElem (by dsimp only; omega)) (Array.getElem?_eq_getElem (by dsimp only; omega))
        (by dsimp only; omega)) (by rw [hqa]) ?_
    try dsimp only
    refine RunsL.ex_bind (_root_.Flock.RecAlgebra.queryLevel_runs (by omega) (by rw [hql.1, hl.2.1])
      (by rw [hql.2.1, hl.2.1]) (by dsimp only; omega) (by dsimp only; omega) hmc) ?_
    refine RunsL.ex_bind (_root_.Flock.RecAlgebra.nextMsg_runs (Array.getElem?_eq_getElem (by dsimp only; omega))) ?_
    refine RunsL.ex_bind (_root_.Flock.RecAlgebra.claimPow_runs (by dsimp only; omega)) ?_
    refine RunsL.ex_bind (RunsL.lift (RunsT.sample hql.2.2)) ?_
    refine RunsL.ex_bind (RunsL.modify' _) ?_
    try dsimp only
    rw [ite_eq_right (show ¬ v.1 - 4 + 1 < 4 by simp [levelAt] at hsp hc3; omega)]
    refine ⟨_, _, _, _root_.Flock.RecAlgebra.RunsL.pure _, _, rfl, ?_⟩
    rw [typedFrom_succ _ _ _ _ _ _ _ _ (by omega)]
    refine sim_of_pre (pre_step pack word hpw S.m p C k (i + 1) _ _ _ htr _ hoods _ hconss
      _ ?ms _ ?ws _ _ ?y1 ?y2 _ _ _ ?m1 ?m2 ?mq _ _ ?z1 ?z2 _ _ _ ?b1 ?b2 ?bq _ _
      (by unfold openingsOf; rw [getD_range_map _ (by omega)]; simp [openedAt, show i + 1 < levelsAt S.m - 1 by omega]; rfl)
      hmc'.1 (fun j hj => by rw [hmc'.2 j hj, hl.2.2.2.1, widesFrom]; simp [hla])
      _ ?alpha (by rw [hql.2.1, hl.2.1]; have := Nat.lt_log2_self (n := (levelAt S.m (i + 1)).queries - 1); omega)
      _ (by simp) _ ?pos _ ?cols _ rfl rfl ?msg ?ood ?cbn ?qn ?cn rfl rfl) ?cur ?split rfl ?levels ?lsize ?lanes
    case ms => simp [msgsFrom, foldAt, hla, hmsg]
    case ws => simp only [lanesOf, hla]
    case y1 => exact getElem!_eq _ (by omega) _
    case y2 => exact getElem!_eq _ (by omega) _
    case m1 => exact getElem!_eq _ (by rw [hla, hmsg]) _
    case m2 => exact getElem!_eq _ (by rw [hla, hmsg]) _
    case mq => exact getElem!_eq _ (by rw [hla, hmsg]) _
    case z1 => rfl
    case z2 => rfl
    case b1 => rfl
    case b2 => rfl
    case bq => rw [hqa]
    case alpha => rw [hqa]
    case pos =>
      rw [pos_deployed S.m C k (i + 1) _ hl.2.2.2.2.1 hl.2.2.2.2.2.2.1 hl.2.1 (by rw [hql.1, hl.2.1]),
        posOf_eq _ _ _ _ (by omega)]
    case cols => simp [levelAt] at hsp ⊢; omega
    case msg => dsimp only; rw [msgAt_succ, hla, hmsg]
    case ood => dsimp only; omega
    case cbn => dsimp only; omega
    case qn => dsimp only; omega
    case cn => dsimp only; omega
    case cur => rw [hqa, hla]; simp [startAt]; omega
    case split => have := hl.2.2.2.2.2.2.2.2.2.1 (by omega); dsimp only; omega
    case levels =>
      rw [stepT, levelT_eq, ite_eq_right (by omega), levelArrays_push, ← hsim.levels]
      simp [wides, lanesOf, hla]
    case lsize => simp [hsim.lsize]
    case lanes =>
      intro x hx
      simp only [Array.toList_push, List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact hsim.lanes x hx
      · simp [widesFrom]
  case hlast =>
    intro i v st kk hi hsim
    unfold levelBody
    have e : i + 1 = levelsAt S.m - 1 := by omega
    rw [e] at hsim
    have hl := hlv (levelsAt S.m - 1) (by omega) (by omega)
    have hql := hans.queries (levelsAt S.m - 1) (by omega) (by omega)
    have hla : (levelAt S.m (levelsAt S.m - 1)).lanes = 4 := levelAt_lanes _ _ (by omega)
    have hqa : queryAt S.m k (levelsAt S.m - 1) = startAt S.m k (levelsAt S.m - 1) + 4 := by
      unfold queryAt; rw [ite_eq_right (by omega), hla]
    have hpre := pre_of_sim hsim
    obtain ⟨htr, hmsg, hood, hcbn, hqn, hcn, hoods, hconss⟩ := hpre
    have hmc : _root_.Flock.merkleCheck ms v.2.1 (sch.levels.getD (sch.levels.size - 1) default).cap
        (sch.levels.getD (sch.levels.size - 1) default).d
        (_root_.Flock.positions (sch.levels.getD (sch.levels.size - 1) default)
          C[startAt S.m k (levelsAt S.m - 1) + 4]!)
        p.finalProof.rows p.finalProof.siblings p.finalProof.salts
        (2 ^ (sch.levels.getD (sch.levels.size - 1) default).lanes) = .ok () := by
      have hcapL : capOf cap p (levelsAt S.m - 1) = p.recursiveCaps[levelsAt S.m - 1 - 1]! := by
        simp [capOf, show levelsAt S.m - 1 ≠ 0 by omega]
      rw [hsim.prev, hsz, ← hcapL, ← hqa]
      exact merkle_of_paths hh salted S.m cap p (roundsOf C) k _ (by omega) _ hl.2.1 hl.2.2.2.1 hl.2.2.2.2.1
        hl.2.2.2.2.2.1 hl.2.2.2.2.2.2.1 hl.1 p.finalProof.rows p.finalProof.siblings p.finalProof.salts
        (by simp [openedAt, show levelsAt S.m - 1 ≠ 0 by omega]) _
        (coinsAt_roundsOf C _).symm (by rw [hql.1, hl.2.1]) (hwid _ (by omega) (by omega)) (hpaths _ (by omega) (by omega))
    have hmc' := FlockSoundness.Refine.merkleCheck_rows hmc
    rw [FlockSoundness.Refine.positions_size _ (hsz ▸ hl.1)] at hmc'
    have hsp := hsim.split
    have hat := hsim.at_
    dsimp only at hat
    subst hat
    try dsimp only
    rw [ite_eq_right (show ¬ v.1 < 4 by omega)]
    try dsimp only
    rw [lforIn_range_eq 4]
    refine RunsL.ex_bind_at (startAt S.m k (levelsAt S.m - 1) + 4) (lanes_runs p 4 0 #[] _ _
      (fun j hj => hans.lanes _ (by omega) (by omega) j (by omega)) (by rw [hmsg]; omega)) rfl ?_
    try dsimp only
    rw [ite_eq_right (show ¬ i + 1 < sch.levels.size - 1 by omega)]
    refine RunsL.ex_get ?_
    rw [ite_eq_right (by simp only [bne_iff_ne, ne_eq, not_not]; omega)]
    try dsimp only
    rw [ite_eq_right (by simp only [bne_iff_ne, ne_eq, not_not]; rw [hyr, hsp, Nat.add_sub_cancel]; rfl)]
    try dsimp only
    rw [← Array.forIn_toList]
    refine RunsL.ex_bind (_root_.Flock.RecAlgebra.forIn_absorbF_runs _ _ _) ?_
    refine RunsL.ex_bind (_root_.Flock.RecAlgebra.queryLevel_runs
      (by rw [hsz, hl.2.1]; have := hl.2.2.2.2.2.2.2.1; omega) (by rw [← hqa, hql.1, hsz, hl.2.1])
      (by rw [hsz, ← hqa, hql.2.1, hl.2.1]) (by dsimp only; rw [hqn, hqsz]; omega)
      (by dsimp only; rw [hcn, hnsz]; omega) hmc) ?_
    refine RunsL.ex_bind (_root_.Flock.RecAlgebra.claimPow_runs (by dsimp only; omega)) ?_
    refine RunsL.ex_bind (RunsL.lift (RunsT.sample (by rw [← hqa]; exact hql.2.2))) ?_
    refine RunsL.ex_bind (RunsL.modify' _) ?_
    refine ⟨_, _, _, _root_.Flock.RecAlgebra.RunsL.pure _, _, rfl, rfl,
      last_step pack word hpw S.m p C k _ _ _ htr _ hoods _ hconss _ ?ms _ ?ws _ ?bq _ _
        (by unfold openingsOf; rw [getD_range_map _ (by omega)]; simp [openedAt, show levelsAt S.m - 1 ≠ 0 by omega]; rfl)
        hmc'.1 (fun j hj => by rw [hmc'.2 j hj, hsz, hl.2.2.2.1, widesFrom]; simp [hla])
        _ rfl (by rw [hsz, ← hqa, hql.2.1, hl.2.1]; have := Nat.lt_log2_self (n := (levelAt S.m (levelsAt S.m - 1)).queries - 1); omega)
        _ (by simp) (_root_.Flock.positions (sch.levels.getD (sch.levels.size - 1) default)
          C[startAt S.m k (levelsAt S.m - 1) + 4]!) ?pos (v.1 - 4) ?cols _ rfl rfl ?hc, ?ood, ?qn, ?cn, ?cbn, ?levels, ?ext⟩
    case ms => simp [hmsg]
    case ws => rfl
    case bq => rfl
    case pos =>
      rw [hsz, ← hqa, pos_deployed S.m C k _ _ hl.2.2.2.2.1 hl.2.2.2.2.2.2.1 hl.2.1 (by rw [hql.1, hl.2.1])]
      unfold posOf
      rw [ite_eq_right (by omega), hla, hqa]
    case cols => simp [levelAt] at hsp ⊢; omega
    case hc => dsimp only; rw [hsz]
    case ood => dsimp only; omega
    case qn => dsimp only; omega
    case cn => dsimp only; omega
    case cbn => dsimp only; omega
    case levels =>
      show v.2.2.1.push _ = _
      simp only [L, lastOf, query, levelArrays_push, ← hsim.levels]
      simp [wides]
    case ext => simp [lastCols] at hsp ⊢; omega

end Constructions.FlockTyped.Deployed.Converse
