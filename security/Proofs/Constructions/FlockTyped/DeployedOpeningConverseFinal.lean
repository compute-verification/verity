module

public import Proofs.Constructions.FlockTyped.DeployedOpeningConverseLevel

/-! The deployed final check where the typed equation holds: the dimensions of the typed state after the last level
(`lastT_dims`), the lengths of the points the deployed check fixes (`tails_length`, `split_length`), and the deployed
final check passing on the deployed state beside the typed one (`final_runs`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed.Converse
open Constructions.FlockTyped Constructions.FlockTyped.Deployed
open _root_.Flock (F128 F256 LigeritoProof Round LState Poly OodCtx ConsCtx)

/-! ## Lengths -/

theorem tails_length (L : List (List (Wide F128))) (hL : ∀ x ∈ L, x.length = 4) :
    ∀ acc : List (Wide F128), (L.foldl (fun acc l => acc ++ l.tail) acc).length = acc.length + 3 * L.length := by
  induction L with
  | nil => intro acc; simp
  | cons x L ih =>
    intro acc
    rw [List.foldl_cons, ih (fun y hy => hL y (List.mem_cons_of_mem _ hy)), List.length_append, List.length_tail,
      hL x (List.mem_cons_self ..), List.length_cons]
    omega

theorem split_tails (L : List (List (Wide F128))) : ∀ acc : List (Wide F128), acc ≠ [] →
    L.foldl (fun acc l => if acc.isEmpty then l else acc ++ l.tail) acc = L.foldl (fun acc l => acc ++ l.tail) acc := by
  induction L with
  | nil => intro acc _; rfl
  | cons x L ih =>
    intro acc h
    rw [List.foldl_cons, List.foldl_cons, show acc.isEmpty = false by simpa using h]
    exact ih _ (by simp [h])

theorem split_length (L : List (List (Wide F128))) (hL : ∀ x ∈ L, x.length = 4) (hne : L ≠ []) :
    (L.foldl (fun acc l => if acc.isEmpty then l else acc ++ l.tail) []).length = 4 + 3 * (L.length - 1) := by
  obtain ⟨x, L, rfl⟩ := List.exists_cons_of_ne_nil hne
  have hx := hL x (List.mem_cons_self ..)
  rw [List.foldl_cons, show ([] : List (Wide F128)).isEmpty = true from rfl, ite_eq_left rfl,
    split_tails L x (by intro h; rw [h] at hx; simp at hx), tails_length L (fun y hy => hL y (List.mem_cons_of_mem _ hy)),
    hx, List.length_cons]
  omega

/-! ## The typed state after the last level -/

theorem lastT_dims (pack : Word → F128) (word : F128 → Word) (m : ℕ) (cap : Array ByteArray) (p : LigeritoProof)
    (C : Array (Array F128)) (k : ℕ) (T : F128) (hans : Answered m C k) (h2 : 2 ≤ levelsAt m) :
    Dims m (levelsAt m) (lastT pack word m cap p (roundsOf C) k T).1 ∧
      ∀ o ∈ (lastT pack word m cap p (roundsOf C) k T).1.samples, (o.split = none ∧ o.point.length = m - 7) ∨
        ∃ j, j + 1 < levelsAt m ∧ o.split = some j ∧ o.point.length = (levelAt m j).cols + 1 := by
  obtain ⟨d1, d2, d3, d4⟩ := typedAt_dims pack word m cap p C k T hans (levelsAt m - 1) (by omega)
  refine ⟨⟨?_, ?_, ?_, ?_⟩, ?_⟩
  · simp only [lastT, query, List.length_append, d1, List.length_singleton]
    omega
  · intro x hx
    simp only [lastT, query, List.mem_append, List.mem_singleton] at hx
    rcases hx with hx | rfl
    · exact d2 x hx
    · simp [widesFrom]
  · intro o ho
    rcases d3 o ho with h | ⟨j, hj, h⟩
    · exact .inl h
    · exact .inr ⟨j, by omega, h⟩
  · intro cs hcs
    simp only [lastT, query, List.mem_append, List.mem_singleton] at hcs
    rcases hcs with hcs | rfl
    · obtain ⟨a, b, e⟩ := d4 cs hcs
      exact ⟨by omega, b, e⟩
    · dsimp only
      refine ⟨by omega, rfl, batching_fit _ _ _ _ ?_⟩
      have := (hans.queries (levelsAt m - 1) (by omega)).2.1
      unfold queryAt at this
      rw [ite_eq_right_iff.mpr (fun h' => absurd h' (by omega)), levelAt_lanes m _ (by omega)] at this
      simpa [queryCoinsAt, coinsAt_roundsOf] using this
  · intro o ho
    rcases d3 o ho with h | ⟨j, hj, h⟩
    · exact .inl h
    · exact .inr ⟨j, by omega, h⟩

/-- The lane coins of the levels after level 0. -/
def lanesAfter (m : ℕ) (rs : Array Round) (k : ℕ) : List (List (Wide F128)) :=
  (List.range (levelsAt m - 1)).map fun j => lanesOf m rs k (j + 1)

theorem typedAt_levels (pack : Word → F128) (word : F128 → Word) (m : ℕ) (cap : Array ByteArray) (p : LigeritoProof)
    (rs : Array Round) (k : ℕ) (T : F128) :
    ∀ l, (typedAt pack word m cap p rs k T l).1.levels = (List.range (l - 1)).map fun j => lanesOf m rs k (j + 1)
  | 0 => rfl
  | l + 1 => by
    rw [typedAt_succ, stepT, levelT_eq, typedAt_levels pack word m cap p rs k T l]
    rcases l with _ | l
    · rfl
    · simp only [Nat.add_one_ne_zero, ↓reduceIte, Nat.add_sub_cancel]
      rw [List.range_succ (n := l), List.map_append]
      rfl

theorem lastT_levels (pack : Word → F128) (word : F128 → Word) (m : ℕ) (cap : Array ByteArray) (p : LigeritoProof)
    (rs : Array Round) (k : ℕ) (T : F128) (h2 : 2 ≤ levelsAt m) :
    (lastT pack word m cap p rs k T).1.levels = lanesAfter m rs k := by
  simp only [lastT, query, typedAt_levels, lanesAfter]
  conv_rhs => rw [show levelsAt m - 1 = levelsAt m - 1 - 1 + 1 by omega, List.range_succ, List.map_append]
  simp only [List.map_cons, List.map_nil, lanesOf, show levelsAt m - 1 - 1 + 1 = levelsAt m - 1 by omega,
    levelAt_lanes m (levelsAt m - 1) (by omega)]

/-! ## The final check -/

open FlockSoundness.Refine (origE oodFixed consFixed finalProg lhsE resE) in
/-- **The deployed final check passes** where the typed equation holds: on the deployed state beside the typed state
after the last level (its sum the typed claim, its samples and queries the typed ones, no proof list left over), and a
deployed basis that is the typed one at the original point (`width`, `basis`). -/
theorem final_runs {node : ByteArray → ByteArray → ByteArray} {leaf : List Word → List Bool → ByteArray} {sb : ℕ} (pack : Word → F128)
    (word : F128 → Word) (S : Constraints) (low : 22 ≤ S.m) (high : S.m ≤ 35) (sch : _root_.Flock.Schedule)
    (hsch : sch ∈ _root_.Flock.fast100 S.m) (cap : Array ByteArray) (p : LigeritoProof)
    (basisAtD : Array F256 → ℕ → Array F256) (b : Batched F128 F128 S) (C : Array (Array F128)) (k : ℕ)
    (hans : Answered S.m C k)
    (width : (basisAtD (origE (wides (lanesOf S.m (roundsOf C) k 0)) (levelArrays (lanesAfter S.m (roundsOf C) k)))
      (lastCols S.m)).size = 2 ^ lastCols S.m)
    (basis : ∀ y < 2 ^ lastCols S.m, (basisAtD (origE (wides (lanesOf S.m (roundsOf C) k 0))
      (levelArrays (lanesAfter S.m (roundsOf C) k))) (lastCols S.m))[y]! =
        wide (Constructions.FlockTyped.basisAt (S.m - 7) (fun y => if h : y < 2 ^ (S.m - 7) then b.basis[y] else 0)
          (origT (lanesOf S.m (roundsOf C) k 0) (lanesAfter S.m (roundsOf C) k) ++ bitsT (lastCols S.m) y)))
    (hold : Hold (checkOpening omega pack (fun x : F128 => x.lo.toNat) node leaf sb S cap.toList b
      (openingResponse S.m p) (openingCoins S.m (roundsOf C) k) (openingsOf S.m word p)).1)
    (st : LState) (hs : st.s = wide (lastT pack word S.m cap p (roundsOf C) k b.total).1.claim.1)
    (hoo : st.oods = ((lastT pack word S.m cap p (roundsOf C) k b.total).1.samples.map oodCtx).toArray)
    (hco : st.conss = ((lastT pack word S.m cap p (roundsOf C) k b.total).1.cons.map consCtx).toArray)
    (hleft : st.ood = p.oodValues.size ∧ st.qn = p.queryNonces.size ∧ st.cn = p.consistencyNonces.size ∧
      st.cbn = p.claimNonces.size) (tr : _root_.Flock.Transcript) :
    finalProg p basisAtD sch.n (wides (lanesOf S.m (roundsOf C) k 0)) (levelArrays (lanesAfter S.m (roundsOf C) k))
      (lastCols S.m) st tr = .ok (((), st), tr) := by
  obtain ⟨hn, -, -, -, -, h3, hlv⟩ := matches_of S.m low high sch hsch
  obtain ⟨⟨-, -, -, dcons⟩, dsam⟩ := lastT_dims pack word S.m cap p C k b.total hans (by omega)
  have hL := lastT_levels pack word S.m cap p (roundsOf C) k b.total (by omega)
  have hlen : (lanesAfter S.m (roundsOf C) k).length = levelsAt S.m - 1 := by simp [lanesAfter]
  have hfour : ∀ x ∈ lanesAfter S.m (roundsOf C) k, x.length = 4 := by
    intro x hx
    simp only [lanesAfter, List.mem_map, List.mem_range] at hx
    obtain ⟨j, _, rfl⟩ := hx
    rw [lanesOf_length, levelAt_lanes _ _ (by omega)]
  have hinit : (lanesOf S.m (roundsOf C) k 0).length = firstLanes S.m := by
    rw [lanesOf_length]; simp [levelAt]
  have hc3 := (hlv (levelsAt S.m - 1) (by omega)).2.2.2.2.2.2.2.2.2.2
  have horig : (origE (wides (lanesOf S.m (roundsOf C) k 0)) (levelArrays (lanesAfter S.m (roundsOf C) k))).size =
      firstLanes S.m + 3 * (levelsAt S.m - 1) := by
    rw [origE_eq, wides_size]
    unfold origT
    rw [tails_length _ hfour, hinit, hlen]
  have hres := residual_deployed basisAtD (S.m - 7) (lastCols S.m) _ (lanesOf S.m (roundsOf C) k 0)
    (lanesAfter S.m (roundsOf C) k) _ _ st hoo hco (by omega)
    (fun cs hcs => (dcons cs hcs).2.2) width basis
  have hH := hold
  rw [check_typed pack word node leaf sb S h3 cap p (roundsOf C) k b, hL,
    lastEquation_deployed _ _ _ hres] at hH
  refine _root_.Flock.RecAlgebra.finalProg_of ?_ width ?_ ?_ ?_ hleft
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
  · rw [hn, hH, hs]

end Constructions.FlockTyped.Deployed.Converse
