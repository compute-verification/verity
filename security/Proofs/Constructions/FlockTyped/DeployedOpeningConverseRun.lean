module

public import Proofs.Constructions.FlockTyped.DeployedOpeningConverseLoop

/-! The deployed opening runs where the typed check accepts (`ligerito_of_typed`), its levels in order: level 0 before
the loop, a level below the last and the last level as the loop's iterations, then the final check; at the deployed
scheme, `ligerito_of_typed_hm96`. -/

@[expose] public section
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
theorem ligerito_of_typed {ms : _root_.Flock.MerkleScheme} {word : F128 → Word}
    {leaf : List Word → List Bool → ByteArray} (hh : Hashes ms word leaf) (salted : ms.saltBytes ≠ 0)
    (pack : Word → F128) (hpw : ∀ x, pack (word x) = x) (S : Constraints) (low : 22 ≤ S.m) (high : S.m ≤ 35)
    (sch : _root_.Flock.Schedule) (hsch : sch ∈ _root_.Flock.fast100 S.m) (cap : Array ByteArray)
    (p : LigeritoProof) (basisAtD : Array F256 → ℕ → Array F256) (b : Batched F128 F128 S)
    (C : Array (Array F128)) (k : ℕ) (hans : Answered S.m C k) (hshape : Shape S.m cap p)
    (hwidth : (basisAtD (origE (wides (lanesOf S.m (roundsOf C) k 0))
      (levelArrays (lanesAfter S.m (roundsOf C) k))) (lastCols S.m)).size = 2 ^ lastCols S.m)
    (hbasis : ∀ y < 2 ^ lastCols S.m, (basisAtD (origE (wides (lanesOf S.m (roundsOf C) k 0))
      (levelArrays (lanesAfter S.m (roundsOf C) k))) (lastCols S.m))[y]! =
        wide (Constructions.FlockTyped.basisAt (S.m - 7) (fun y => if h : y < 2 ^ (S.m - 7) then b.basis[y] else 0)
          (origT (lanesOf S.m (roundsOf C) k 0) (lanesAfter S.m (roundsOf C) k) ++ bitsT (lastCols S.m) y)))
    (hhold : Hold (checkOpening omega pack (fun x : F128 => x.lo.toNat) ms.node leaf (8 * ms.saltBytes) S
      cap.toList b (openingResponse S.m p) (openingCoins S.m (roundsOf C) k) (openingsOf S.m word p)).1)
    (hbit : (checkOpening omega pack (fun x : F128 => x.lo.toNat) ms.node leaf (8 * ms.saltBytes) S cap.toList b
      (openingResponse S.m p) (openingCoins S.m (roundsOf C) k) (openingsOf S.m word p)).2 = true) :
    RunsT C (_root_.Flock.ligerito ms sch b.total cap p basisAtD) k (startAt S.m k (levelsAt S.m - 1) + 7) () := by
  obtain ⟨hn, hk0, -, -, -, h3, hlv⟩ := matches_of S.m low high sch hsch
  obtain ⟨hyr, hpaths⟩ := bit_paths pack word ms.node leaf _ S h3 cap p (roundsOf C) k b hbit
  obtain ⟨hcap, hmsz, hosz, hcsz, hqsz, hnsz, hwid⟩ := hshape
  have hl0 := hlv 0 (by omega)
  have hs0 := hans.samples 0 (by omega)
  have hq0 := hans.queries 0 (by omega)
  have hst0 : startAt S.m k 0 = k + 2 := rfl
  have hla0 : (levelAt S.m 0).lanes = sch.k0 := by rw [hk0]; rfl
  have hmR : msgAt S.m (levelsAt S.m - 1) = firstLanes S.m + 4 + 7 * (levelsAt S.m - 1 - 1) := by
    simp only [msgAt]; rw [ite_eq_right (by omega)]
  have hc3 := (hlv (levelsAt S.m - 1) (by omega)).2.2.2.2.2.2.2.2.2.2
  rw [show ∀ l, (levelAt S.m l).cols = S.m - 7 - firstLanes S.m - 3 * l from fun l => rfl] at hc3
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
  refine RunsL.ex_seq (loop_of_typed hh salted pack hpw S sch (matches_of S.m low high sch hsch).above cap p C k
    hans.above hyr hmsz hosz hcsz hqsz hnsz (fun l hl _ => hwid l hl) (fun l hl _ => hpaths l hl)
    (typedAt pack word S.m cap p (roundsOf C) k b.total 1) _ _ _ ?inv0) ?fin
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
  case fin =>
    rintro v st kk ⟨hk, ⟨hs, hoo, hco⟩, hood, hqn, hcn, hcbn, hlev, hext'⟩
    simp only [← typedAt_from pack word S.m cap p (roundsOf C) k b.total _ (show 1 ≤ levelsAt S.m - 1 by omega),
      ← lastT_eq] at hs hoo hco hlev
    refine ⟨(), st, kk, ⟨le_rfl, fun P => ⟨P, fun _ => ByteArray.empty, fun rs _ => ?_⟩⟩, hk⟩
    have hF := final_runs pack word S low high sch hsch cap p basisAtD b C k hans hwidth hbasis hhold st hs hoo hco
      ⟨hood, hqn, hcn, hcbn⟩ ⟨rs, kk, P⟩
    have hinit : (#[] ++ ((widesFrom (roundsOf C) (k + 1 + 1) sch.k0).map wide).toArray) =
        wides (lanesOf S.m (roundsOf C) k 0) := by
      simp [wides, lanesOf, hst0, hla0]
    rw [← hinit, ← lastT_levels pack word S.m cap p (roundsOf C) k b.total (by omega), ← hlev, ← hext'] at hF
    exact hF

end Constructions.FlockTyped.Deployed.Converse
