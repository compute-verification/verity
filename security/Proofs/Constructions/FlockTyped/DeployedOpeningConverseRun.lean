import Proofs.Constructions.FlockTyped.DeployedOpeningConverseFinal

/-! The deployed opening runs where the typed check accepts (`ligerito_of_typed`), its levels in order: level 0 before
the loop, a level below the last and the last level as the loop's iterations, then the final check; at the deployed
scheme, `ligerito_of_typed_hm96`. -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed.Converse
open Constructions.FlockTyped Constructions.FlockTyped.Deployed
open _root_.Flock (F128 F256 LigeritoProof Round LState)
open _root_.Flock.RecAlgebra (RunsT RunsL)
open FlockSoundness.Refine (lforIn_range_eq)

open FlockSoundness.Refine (origE) in
/-- **The deployed opening accepts where the typed check accepts.** For 22 ≤ m ≤ 35, a deployed schedule of
`Flock.fast100 m`, any prover's proof whose lists have the shape the deployed run reads (`Shape`), on coins with the
counts the run reads (`Answered`) and a deployed basis that is the typed one at the original point (`width`,
`basis`): when the typed check's equation holds and its bit is true on the proof and the coins read as the typed ones,
the deployed `Flock.ligerito` runs from round k to the end of the opening's rounds on every record whose rounds there
are the coins and retained the bytes it frames (`RunsT`). -/
theorem ligerito_of_typed {ms : _root_.Flock.MerkleScheme} {word : F128 → Word} {node : Root → Root → Root}
    {leaf : List Word → List Bool → Root} (hh : Hashes ms word node leaf) (salted : ms.saltBytes ≠ 0)
    (pack : Word → F128) (hpw : ∀ x, pack (word x) = x) (S : Constraints) (low : 22 ≤ S.m) (high : S.m ≤ 35)
    (sch : _root_.Flock.Schedule) (hsch : sch ∈ _root_.Flock.fast100 S.m) (cap : Array ByteArray)
    (p : LigeritoProof) (basisAtD : Array F256 → ℕ → Array F256) (b : Batched F128 F128 S)
    (C : Array (Array F128)) (k : ℕ) (hans : Answered S.m C k) (hshape : Shape S.m cap p)
    (hwidth : (basisAtD (origE (wides (lanesOf S.m (roundsOf C) k 0))
      (levelArrays (lanesAfter S.m (roundsOf C) k))) (lastCols S.m)).size = 2 ^ lastCols S.m)
    (hbasis : ∀ y < 2 ^ lastCols S.m, (basisAtD (origE (wides (lanesOf S.m (roundsOf C) k 0))
      (levelArrays (lanesAfter S.m (roundsOf C) k))) (lastCols S.m))[y]! =
        wide (Constructions.FlockTyped.basisAt (S.m - 7) (fun y => if h : y < 2 ^ (S.m - 7) then b.basis ⟨y, h⟩ else 0)
          (origT (lanesOf S.m (roundsOf C) k 0) (lanesAfter S.m (roundsOf C) k) ++ bitsT (lastCols S.m) y)))
    (hhold : Hold (checkOpening omega pack (fun x : F128 => x.lo.toNat) node leaf (8 * ms.saltBytes) S
      (cap.toList.map root) b (openingResponse S.m p) (openingCoins S.m (roundsOf C) k) (openingsOf S.m word p)).1)
    (hbit : (checkOpening omega pack (fun x : F128 => x.lo.toNat) node leaf (8 * ms.saltBytes) S (cap.toList.map root) b
      (openingResponse S.m p) (openingCoins S.m (roundsOf C) k) (openingsOf S.m word p)).2 = true) :
    RunsT C (_root_.Flock.ligerito ms sch b.total cap p basisAtD) k (startAt S.m k (levelsAt S.m - 1) + 7) () := by
  obtain ⟨hn, hk0, hext, hsz, hdim, h3, hlv⟩ := matches_of S.m low high sch hsch
  obtain ⟨hyr, hpaths⟩ := bit_paths pack word node leaf _ S h3 cap p (roundsOf C) k b hbit
  obtain ⟨hcap, hmsz, hosz, hcsz, hqsz, hnsz, hwid⟩ := hshape
  have hl0 := hlv 0 (by omega)
  have hs0 := hans.samples 0 (by omega)
  have hq0 := hans.queries 0 (by omega)
  have hst0 : startAt S.m k 0 = k + 2 := rfl
  have hla0 : (levelAt S.m 0).lanes = sch.k0 := by rw [hk0]; rfl
  have hmR : msgAt S.m (levelsAt S.m - 1) = firstLanes S.m + 4 + 7 * (levelsAt S.m - 1 - 1) := by
    simp only [msgAt]; rw [ite_eq_right (by omega)]
  have hcols : ∀ l, (levelAt S.m l).cols = S.m - 7 - firstLanes S.m - 3 * l := fun l => rfl
  have hc3 := (hlv (levelsAt S.m - 1) (by omega)).2.2.2.2.2.2.2.2.2.2
  rw [hcols] at hc3
  have hqa0 : queryAt S.m k 0 = startAt S.m k 0 + (levelAt S.m 0).lanes + 2 + 1 + 1 := by
    unfold queryAt; rw [ite_eq_left (by omega)]
  have hmc0 : _root_.Flock.merkleCheck ms cap (sch.levels.getD 0 default).cap (sch.levels.getD 0 default).d
      (_root_.Flock.positions (sch.levels.getD 0 default) C[queryAt S.m k 0]!) p.initialProof.rows
      p.initialProof.siblings p.initialProof.salts (2 ^ (sch.levels.getD 0 default).lanes) = .ok () :=
    merkle_of_paths hh salted S.m cap p (roundsOf C) k 0 (by omega) _ hl0.2.1 hl0.2.2.2.1 hl0.2.2.2.2.1
      hl0.2.2.2.2.2.1 hl0.2.2.2.2.2.2.1 hl0.1 _ _ _ rfl _ (coinsAt_roundsOf C _).symm (by rw [hq0.1, hl0.2.1])
      (hwid 0 (by omega)) (hpaths 0 (by omega))
  unfold _root_.Flock.ligerito
  refine RunsT.bind (RunsT.check hcap) ?_
  refine RunsT.bind (RunsT.label _) ?_
  refine RunsT.bind (RunsT.absorbF _) ?_
  refine RunsT.bind (RunsT.absorbBytes _) ?_
  refine RunsT.of_ex ?_
  refine RunsL.ex_bind (RunsL.lift (RunsT.sampleVec (by omega) (by rw [hans.point, hn]))) ?_
  refine RunsL.ex_bind (_root_.Flock.RecAlgebra.nextOod_runs (Array.getElem?_eq_getElem (by dsimp only; omega))) ?_
  refine RunsL.ex_bind (RunsL.lift (RunsT.absorbF _)) ?_
  refine RunsL.ex_bind (_root_.Flock.RecAlgebra.claimPow_runs (by dsimp only; omega)) ?_
  refine RunsL.ex_bind (RunsL.lift (RunsT.sample hans.batch)) ?_
  refine RunsL.ex_bind (RunsL.modify' _) ?_
  refine RunsL.ex_bind (_root_.Flock.RecAlgebra.nextMsg_runs (Array.getElem?_eq_getElem (by dsimp only; omega))) ?_
  refine RunsL.ex_bind (RunsL.modify' _) ?_
  dsimp only
  rw [lforIn_range_eq sch.k0]
  refine RunsL.ex_bind_at (startAt S.m k 0 + (levelAt S.m 0).lanes) (lanes_runs p sch.k0 0 #[] _ (k + 1 + 1)
    (fun i hi => by rw [show k + 1 + 1 + i = startAt S.m k 0 + i by rfl]; exact hans.lanes 0 (by omega) i (by omega))
    (by dsimp only; omega)) (by rw [hla0]; rfl) ?_
  refine RunsL.ex_bind (RunsL.lift (RunsT.absorbBytes _)) ?_
  refine RunsL.ex_bind_at (startAt S.m k 0 + (levelAt S.m 0).lanes + 2)
    (_root_.Flock.RecAlgebra.oodIntro_runs (by omega) (by rw [hs0.1]; simp [hn, hk0, levelAt]) hs0.2.1
      (Array.getElem?_eq_getElem (by dsimp only; omega)) (Array.getElem?_eq_getElem (by dsimp only; omega))
      (by dsimp only; omega)) rfl ?_
  refine RunsL.ex_bind_at (queryAt S.m k 0)
    (_root_.Flock.RecAlgebra.oodIntro_runs (by omega) (by rw [hs0.2.2.1]; simp [hn, hk0, levelAt]) hs0.2.2.2
      (Array.getElem?_eq_getElem (by dsimp only; omega)) (Array.getElem?_eq_getElem (by dsimp only; omega))
      (by dsimp only; omega)) (by rw [hqa0]) ?_
  dsimp only
  refine RunsL.ex_bind (_root_.Flock.RecAlgebra.queryLevel_runs (by omega) (by rw [hq0.1, hl0.2.1])
    (by rw [hq0.2.1, hl0.2.1]) (by dsimp only; omega) (by dsimp only; omega)
    hmc0) ?_
  refine RunsL.ex_bind (_root_.Flock.RecAlgebra.nextMsg_runs (Array.getElem?_eq_getElem (by dsimp only; omega))) ?_
  refine RunsL.ex_bind (_root_.Flock.RecAlgebra.claimPow_runs (by dsimp only; omega)) ?_
  refine RunsL.ex_bind (RunsL.lift (RunsT.sample hq0.2.2)) ?_
  refine RunsL.ex_bind (RunsL.modify' _) ?_
  refine RunsL.ex_seq (loop_runs_range _ (sch.levels.size - 1)
    (fun i v st kk => Sim S.m p (roundsOf C) k (i + 1) v st ⟨roundsOf C, kk, ByteArray.empty⟩
      (typedAt pack word S.m cap p (roundsOf C) k b.total (i + 1)).1)
    (fun v st kk => kk = startAt S.m k (levelsAt S.m - 1) + 7 ∧
      (st.s = wide (lastT pack word S.m cap p (roundsOf C) k b.total).1.claim.1 ∧
      st.oods = ((lastT pack word S.m cap p (roundsOf C) k b.total).1.samples.map oodCtx).toArray ∧
      st.conss = ((lastT pack word S.m cap p (roundsOf C) k b.total).1.cons.map consCtx).toArray) ∧
      st.ood = p.oodValues.size ∧ st.qn = p.queryNonces.size ∧ st.cn = p.consistencyNonces.size ∧
      st.cbn = p.claimNonces.size ∧ v.2.2.1 = levelArrays (lastT pack word S.m cap p (roundsOf C) k b.total).1.levels ∧
      v.2.2.2 = lastCols S.m) ?hmid ?hlast _ _ _ (by omega) ?inv0) ?fin
  case inv0 =>
    have hmc0' := FlockSoundness.Refine.merkleCheck_rows hmc0
    rw [FlockSoundness.Refine.positions_size _ hl0.1] at hmc0'
    refine sim_of_pre (pre_step pack word hpw S.m p C k 0 _ _ _
      (start_tracks p C k b.total _ _ (getElem!_pos _ _ _) (getElem!_pos _ _ _)) _ (start_oods p C k b.total) #[] rfl
      _ ?ms _ ?ws _ _ ?y1 ?y2 _ _ _ ?m1 ?m2 ?mq _ _ ?z1 ?z2 _ _ _ ?b1 ?b2 ?bq _ _
      (by unfold openingsOf; rw [getD_range_map _ (by omega)]; rfl) hmc0'.1
      (fun j hj => by rw [hmc0'.2 j hj, hl0.2.2.2.1, widesFrom]; simp [hla0])
      _ ?alpha (by rw [hq0.2.1, hl0.2.1]; have := Nat.lt_log2_self (n := (levelAt S.m 0).queries - 1); omega)
      _ (by simp) _ ?pos _ ?cols _ rfl rfl ?msg rfl rfl rfl rfl rfl rfl) ?k ?split rfl rfl rfl (by simp)
    case ms => simp [msgsFrom, foldAt, msgAt, hla0, Nat.add_comm]
    case ws => simp only [lanesOf, hst0, hla0]
    case y1 => exact getElem!_pos _ _ _
    case y2 => exact getElem!_pos _ _ _
    case m1 => exact getElem!_eq _ (by simp [msgAt, hla0]) _
    case m2 => exact getElem!_eq _ (by simp [msgAt, hla0]) _
    case mq => exact getElem!_eq _ (by simp [msgAt, hla0]) _
    case z1 => rfl
    case z2 => rfl
    case b1 => rfl
    case b2 => rfl
    case bq => rw [hqa0]
    case alpha => rw [hqa0]
    case pos =>
      rw [pos_deployed S.m C k 0 _ hl0.2.2.2.2.1 hl0.2.2.2.2.2.2.1 hl0.2.1 (by rw [hq0.1, hl0.2.1]),
        posOf_eq _ _ _ _ (by omega)]
    case cols => simp [hn, hk0, levelAt]
    case msg => dsimp only; rw [msgAt_succ]; simp only [msgAt, ite_true, hla0]
    case k => rw [hqa0]; simp [startAt, hla0, hk0]; omega
    case split => show sch.n - sch.k0 + 1 = _; simp [levelAt, hn, hk0]; omega
  case hmid =>
    intro i v st kk hi hsim
    have hl := hlv (i + 1) (by omega)
    have hsl := hans.samples (i + 1) (by omega)
    have hql := hans.queries (i + 1) (by omega)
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
        (coinsAt_roundsOf C _).symm (by rw [hql.1, hl.2.1]) (hwid _ (by omega)) (hpaths _ (by omega))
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
      (fun j hj => hans.lanes (i + 1) (by omega) j (by omega)) (by rw [hmsg]; omega)) (by rw [hla]) ?_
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
    rw [typedAt_succ]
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
    have e : i + 1 = levelsAt S.m - 1 := by omega
    rw [e] at hsim
    have hl := hlv (levelsAt S.m - 1) (by omega)
    have hql := hans.queries (levelsAt S.m - 1) (by omega)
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
        (coinsAt_roundsOf C _).symm (by rw [hql.1, hl.2.1]) (hwid _ (by omega)) (hpaths _ (by omega))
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
      (fun j hj => hans.lanes _ (by omega) j (by omega)) (by rw [hmsg]; omega)) rfl ?_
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
      last_step pack word hpw S.m cap p C k b.total _ _ htr _ hoods _ hconss _ ?ms _ ?ws _ ?bq _ _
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
      simp only [lastT, query, levelArrays_push, ← hsim.levels]
      simp [wides]
    case ext => simp [lastCols] at hsp ⊢; omega
  case fin =>
    rintro v st kk ⟨hk, ⟨hs, hoo, hco⟩, hood, hqn, hcn, hcbn, hlev, hext'⟩
    refine ⟨(), st, kk, ⟨le_rfl, fun P => ⟨P, fun _ => ByteArray.empty, fun rs _ => ?_⟩⟩, hk⟩
    have hF := final_runs pack word S low high sch hsch cap p basisAtD b C k hans hwidth hbasis hhold st hs hoo hco
      ⟨hood, hqn, hcn, hcbn⟩ ⟨rs, kk, P⟩
    have hinit : (#[] ++ ((widesFrom (roundsOf C) (k + 1 + 1) sch.k0).map wide).toArray) =
        wides (lanesOf S.m (roundsOf C) k 0) := by
      simp [wides, lanesOf, hst0, hla0]
    rw [← hinit, ← lastT_levels pack word S.m cap p (roundsOf C) k b.total (by omega), ← hlev, ← hext'] at hF
    exact hF

end Constructions.FlockTyped.Deployed.Converse
