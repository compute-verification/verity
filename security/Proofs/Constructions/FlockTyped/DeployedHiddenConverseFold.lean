import Proofs.Constructions.FlockTyped.DeployedHiddenRuns

/-! The converse's typed fold from the masked level 0: the forward fold's step and last level are the converse's
(`stepT_forward`, `lastOf_forward`), and its samples and queries have the deployed final check's dimensions
(`typedFrom_dims`, `lastOf_dims`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed.Converse
open Constructions.FlockTyped Constructions.FlockTyped.Deployed
open _root_.Flock (F128 F256 LigeritoProof Round LState)

theorem stepT_forward (m : ℕ) (p : LigeritoProof) (rs : Array Round) (k : ℕ) :
    Converse.stepT packing.pack word m p rs k = Deployed.stepT m word p rs k := rfl

theorem lastOf_forward (m : ℕ) (p : LigeritoProof) (rs : Array Round) (k : ℕ) (s : Carried F128 F128) :
    lastOf packing.pack word m p rs k s = Deployed.lastT m word p rs k s := rfl

/-- **The fold's dimensions from any state after level 0**: `Dims` at level 1 carries through the levels above. -/
theorem typedFrom_dims (pack : Word → F128) (word : F128 → Word) (m : ℕ) (p : LigeritoProof)
    (C : Array (Array F128)) (k : ℕ) (hans : AnsweredAbove m C k)
    (a : Carried F128 F128 × List (List ByteArray) × List (List ℕ)) (h1 : Dims m 1 a.1) :
    ∀ l, 1 ≤ l → l < levelsAt m → Dims m l (typedFrom pack word m p (roundsOf C) k a l).1
  | 0, h, _ => absurd h (by omega)
  | 1, _, _ => h1
  | l + 2, _, hl => by
    obtain ⟨d1, d2, d3, d4⟩ := typedFrom_dims pack word m p C k hans a h1 (l + 1) (by omega) (by omega)
    rw [typedFrom_succ _ _ _ _ _ _ _ _ (by omega), stepT, levelT_eq]
    have h0 : l + 1 ≠ 0 := by omega
    refine ⟨?_, ?_, ?_, ?_⟩
    · simp [d1]
    · intro x hx
      simp only [h0, ↓reduceIte, List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact d2 x hx
      · rw [lanesOf_length, levelAt_lanes m _ h0]
    · intro o ho
      simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at ho
      have s0 := (hans.samples (l + 1) (by omega) (by omega)).1
      have s1 := (hans.samples (l + 1) (by omega) (by omega)).2.2.1
      rcases ho with ho | rfl | rfl
      · rcases d3 o ho with h | ⟨j, hj, h⟩
        · exact .inl h
        · exact .inr ⟨j, by omega, h⟩
      · exact .inr ⟨l + 1, by omega, rfl, by simp [coinsAt_roundsOf, s0]⟩
      · exact .inr ⟨l + 1, by omega, rfl, by simp [coinsAt_roundsOf, s1]⟩
    · intro cs hcs
      simp only [List.mem_append, List.mem_singleton] at hcs
      rcases hcs with hcs | rfl
      · obtain ⟨a, b, e⟩ := d4 cs hcs
        exact ⟨by omega, b, e⟩
      · dsimp only
        refine ⟨by omega, rfl, batching_fit _ _ _ _ ?_⟩
        have := (hans.queries (l + 1) (by omega) (by omega)).2.1
        unfold queryAt at this
        rw [ite_eq_left (show l + 1 + 1 < levelsAt m by omega)] at this
        simpa [coinsAt_roundsOf] using this

/-- `lastT_dims` from any state after level 0 with level 1's dimensions. -/
theorem lastOf_dims (pack : Word → F128) (word : F128 → Word) (m : ℕ) (p : LigeritoProof) (C : Array (Array F128))
    (k : ℕ) (hans : AnsweredAbove m C k) (a : Carried F128 F128 × List (List ByteArray) × List (List ℕ))
    (h1 : Dims m 1 a.1) (h2 : 2 ≤ levelsAt m) :
    let L := (lastOf pack word m p (roundsOf C) k (typedFrom pack word m p (roundsOf C) k a (levelsAt m - 1)).1).1
    Dims m (levelsAt m) L ∧ ∀ o ∈ L.samples, (o.split = none ∧ o.point.length = m - 7) ∨
      ∃ j, j + 1 < levelsAt m ∧ o.split = some j ∧ o.point.length = (levelAt m j).cols + 1 := by
  intro L
  obtain ⟨d1, d2, d3, d4⟩ := typedFrom_dims pack word m p C k hans a h1 (levelsAt m - 1) (by omega) (by omega)
  refine ⟨⟨?_, ?_, ?_, ?_⟩, ?_⟩
  · simp only [L, lastOf, query, List.length_append, d1, List.length_singleton]
    omega
  · intro x hx
    simp only [L, lastOf, query, List.mem_append, List.mem_singleton] at hx
    rcases hx with hx | rfl
    · exact d2 x hx
    · simp [widesFrom]
  · intro o ho
    rcases d3 o ho with h | ⟨j, hj, h⟩
    · exact .inl h
    · exact .inr ⟨j, by omega, h⟩
  · intro cs hcs
    simp only [L, lastOf, query, List.mem_append, List.mem_singleton] at hcs
    rcases hcs with hcs | rfl
    · obtain ⟨a, b, e⟩ := d4 cs hcs
      exact ⟨by omega, b, e⟩
    · dsimp only
      refine ⟨by omega, rfl, batching_fit _ _ _ _ ?_⟩
      have := (hans.queries (levelsAt m - 1) (by omega) (by omega)).2.1
      unfold queryAt at this
      rw [ite_eq_right_iff.mpr (fun h' => absurd h' (by omega)), levelAt_lanes m _ (by omega)] at this
      simpa [queryCoinsAt, coinsAt_roundsOf] using this
  · intro o ho
    rcases d3 o ho with h | ⟨j, hj, h⟩
    · exact .inl h
    · exact .inr ⟨j, by omega, h⟩

theorem typedFrom_levels (pack : Word → F128) (word : F128 → Word) (m : ℕ) (p : LigeritoProof) (rs : Array Round)
    (k : ℕ) (a : Carried F128 F128 × List (List ByteArray) × List (List ℕ)) :
    ∀ l, 1 ≤ l → (typedFrom pack word m p rs k a l).1.levels =
      a.1.levels ++ (List.range (l - 1)).map fun j => lanesOf m rs k (j + 1)
  | 0, h => absurd h (by omega)
  | 1, _ => by simp [typedFrom]
  | l + 2, _ => by
    rw [typedFrom_succ _ _ _ _ _ _ _ _ (by omega), stepT, levelT_eq,
      typedFrom_levels pack word m p rs k a (l + 1) (by omega)]
    simp only [show l + 1 ≠ 0 by omega, ↓reduceIte, Nat.add_sub_cancel, List.append_assoc]
    rw [show l + 2 - 1 = l + 1 by omega, List.range_succ, List.map_append]
    rfl

theorem lastOf_levels (pack : Word → F128) (word : F128 → Word) (m : ℕ) (p : LigeritoProof) (rs : Array Round)
    (k : ℕ) (a : Carried F128 F128 × List (List ByteArray) × List (List ℕ)) (ha : a.1.levels = [])
    (h2 : 2 ≤ levelsAt m) :
    (lastOf pack word m p rs k (typedFrom pack word m p rs k a (levelsAt m - 1)).1).1.levels = lanesAfter m rs k := by
  simp only [lastOf, query]
  rw [typedFrom_levels pack word m p rs k a (levelsAt m - 1) (by omega), ha, List.nil_append, lanesAfter]
  conv_rhs => rw [show levelsAt m - 1 = levelsAt m - 1 - 1 + 1 by omega, List.range_succ, List.map_append]
  simp only [List.map_cons, List.map_nil, lanesOf, show levelsAt m - 1 - 1 + 1 = levelsAt m - 1 by omega,
    levelAt_lanes m (levelsAt m - 1) (by omega)]

open FlockSoundness.Refine (origE oodFixed consFixed lhsE resE) in
open FlockSoundness.Discharge.ZkExec (finalProgZ) in
/-- **The deployed masked final check passes** where the typed equation holds, from the typed state after level 0
`a`: on the deployed state beside the typed state after the last level and a deployed basis that is the typed one at
the original point (`width`, `basis`), returning the lane phase's record. -/
theorem final_runsZ (S : Constraints) (high : S.m ≤ 35) (sch : _root_.Flock.Schedule) (hM : MatchesAbove S.m sch) (p : LigeritoProof)
    (basisAtD : Array F256 → ℕ → Array F256) (b : ℕ → F128) (C : Array (Array F128)) (k : ℕ)
    (hans : AnsweredAbove S.m C k) (a : Carried F128 F128 × List (List ByteArray) × List (List ℕ))
    (h1 : Dims S.m 1 a.1) (ha : a.1.levels = []) (hfl : (widesFrom (roundsOf C) k (firstLanes S.m)).length = firstLanes S.m)
    (width : (basisAtD (origE (wides (widesFrom (roundsOf C) k (firstLanes S.m)))
      (levelArrays (lanesAfter S.m (roundsOf C) k))) (lastCols S.m)).size = 2 ^ lastCols S.m)
    (basis : ∀ y < 2 ^ lastCols S.m, (basisAtD (origE (wides (widesFrom (roundsOf C) k (firstLanes S.m)))
      (levelArrays (lanesAfter S.m (roundsOf C) k))) (lastCols S.m))[y]! =
        wide (Constructions.FlockTyped.basisAt (S.m - 7) b
          (origT (widesFrom (roundsOf C) k (firstLanes S.m)) (lanesAfter S.m (roundsOf C) k) ++
            bitsT (lastCols S.m) y)))
    (hold : Hold (lastEquation (lastCols S.m) (residual omega (S.m - 7) (lastCols S.m) b
      (widesFrom (roundsOf C) k (firstLanes S.m))
      (lastOf packing.pack word S.m p (roundsOf C) k (typedFrom packing.pack word S.m p (roundsOf C) k a
        (levelsAt S.m - 1)).1).1.levels
      (lastOf packing.pack word S.m p (roundsOf C) k (typedFrom packing.pack word S.m p (roundsOf C) k a
        (levelsAt S.m - 1)).1).1.samples
      (lastOf packing.pack word S.m p (roundsOf C) k (typedFrom packing.pack word S.m p (roundsOf C) k a
        (levelsAt S.m - 1)).1).1.cons) p.finalProof.yr.toList
      (lastOf packing.pack word S.m p (roundsOf C) k (typedFrom packing.pack word S.m p (roundsOf C) k a
        (levelsAt S.m - 1)).1).1.claim.1))
    (st : LState)
    (hs : st.s = wide (lastOf packing.pack word S.m p (roundsOf C) k (typedFrom packing.pack word S.m p (roundsOf C) k a
      (levelsAt S.m - 1)).1).1.claim.1)
    (hoo : st.oods = ((lastOf packing.pack word S.m p (roundsOf C) k (typedFrom packing.pack word S.m p (roundsOf C) k a
      (levelsAt S.m - 1)).1).1.samples.map oodCtx).toArray)
    (hco : st.conss = ((lastOf packing.pack word S.m p (roundsOf C) k (typedFrom packing.pack word S.m p (roundsOf C) k a
      (levelsAt S.m - 1)).1).1.cons.map consCtx).toArray)
    (hleft : st.ood = p.oodValues.size ∧ st.qn = p.queryNonces.size ∧ st.cn = p.consistencyNonces.size ∧
      st.cbn = p.claimNonces.size) (T : F128) (rho : F256 × F256) (tr : _root_.Flock.Transcript) :
    finalProgZ p basisAtD sch.n T (wides (widesFrom (roundsOf C) k (firstLanes S.m))) rho
      (levelArrays (lanesAfter S.m (roundsOf C) k)) (lastCols S.m) st tr =
      .ok (((⟨T, #[((st.oods[0]!).beta, p.oodValues[0]!)], wides (widesFrom (roundsOf C) k (firstLanes S.m)),
        rho⟩ : _root_.Flock.Zk.L0Rec), st), tr) := by
  obtain ⟨hn, -, -, -, -, h3, hlv⟩ := hM
  obtain ⟨⟨-, -, -, dcons⟩, dsam⟩ := lastOf_dims packing.pack word S.m p C k hans a h1 (by omega)
  have hL := lastOf_levels packing.pack word S.m p (roundsOf C) k a ha (by omega)
  have hlen : (lanesAfter S.m (roundsOf C) k).length = levelsAt S.m - 1 := by simp [lanesAfter]
  have hfour : ∀ x ∈ lanesAfter S.m (roundsOf C) k, x.length = 4 := by
    intro x hx
    simp only [lanesAfter, List.mem_map, List.mem_range] at hx
    obtain ⟨j, _, rfl⟩ := hx
    rw [lanesOf_length, levelAt_lanes _ _ (by omega)]
  have hc3 := (hlv (levelsAt S.m - 1) (by omega) (by omega)).2.2.2.2.2.2.2.2.2.2
  have horig : (origE (wides (widesFrom (roundsOf C) k (firstLanes S.m)))
      (levelArrays (lanesAfter S.m (roundsOf C) k))).size = firstLanes S.m + 3 * (levelsAt S.m - 1) := by
    rw [origE_eq, wides_size]
    unfold origT
    rw [tails_length _ hfour, hfl, hlen]
  rw [hL] at hold
  have hres := residual_deployed basisAtD (S.m - 7) (lastCols S.m) b (widesFrom (roundsOf C) k (firstLanes S.m))
    (lanesAfter S.m (roundsOf C) k) _ _ st hoo hco (by omega) (fun cs hcs => (dcons cs hcs).2.2) width basis
  rw [lastEquation_deployed _ _ _ hres] at hold
  refine finalProgZ_of ?_ width ?_ ?_ ?_ hleft
  · rw [horig, hn]
    simp only [lastCols, levelAt] at hc3 ⊢
    omega
  · intro o ho
    rw [hoo, List.toList_toArray, List.mem_map] at ho
    obtain ⟨sm, hsm, rfl⟩ := ho
    rcases dsam sm hsm with ⟨hsp, hlen'⟩ | ⟨j, hj, hsp, hlen'⟩
    · simp only [oodCtx, oodFixed, hsp, List.size_toArray, hlen', horig]
      simp only [lastCols, levelAt] at hc3 ⊢
      omega
    · simp only [oodCtx, oodFixed, hsp, List.size_toArray, hlen']
      rw [split_eq, wides_size]
      unfold splitT
      rw [split_length _ (fun x hx => hfour x (List.mem_of_mem_drop hx))
        (by rw [Ne, List.drop_eq_nil_iff, hlen]; omega), List.length_drop, hlen]
      simp only [lastCols, levelAt] at hc3 ⊢
      omega
  · intro cs hcs
    rw [hco, List.toList_toArray, List.mem_map] at hcs
    obtain ⟨c, hc, rfl⟩ := hcs
    obtain ⟨hst, hcc, -⟩ := dcons c hc
    simp only [consCtx]
    rw [consFixed_eq, wides_size]
    unfold fixedT
    rw [tails_length _ (fun x hx => hfour x (List.mem_of_mem_drop hx)), List.length_drop, hlen, hcc,
      List.length_nil]
    simp only [lastCols, levelAt] at hc3 ⊢
    omega
  · rw [hn, hold, hs]

end Constructions.FlockTyped.Deployed.Converse
