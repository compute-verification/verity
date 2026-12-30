import Proofs.Constructions.FlockTyped.DeployedOpeningForwardRun

/-! The forward direction: when the deployed opening (`Flock.ligerito`) accepts, the typed `checkOpening` accepts on the
same proof and coins: the deployed refusals it cannot see hold (`Shape`), its last equation holds and its bit is true. -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open _root_.Flock (F128 F256 LigeritoProof Round LState Transcript MerkleScheme)

theorem foldl_range_congr {α : Type} (f g : α → ℕ → α) : ∀ (n : ℕ) (a : α), (∀ a l, l < n → f a l = g a l) →
    (List.range n).foldl f a = (List.range n).foldl g a
  | 0, _, _ => rfl
  | n + 1, a, h => by
    rw [List.range_succ, List.foldl_append, List.foldl_append,
      foldl_range_congr f g n a (fun a l hl => h a l (by omega))]
    simp [h _ n (by omega)]

theorem range_fold_split {α : Type} (g : α → ℕ → α) (n : ℕ) (a : α) :
    (List.range (n + 1)).foldl g a = (List.range' 1 n).foldl g (g a 0) := by
  rw [List.range_eq_range', List.range'_succ]; rfl

theorem zip_self_map {β : Type} (f : ℕ → β) : ∀ l : List ℕ, l.zip (l.map f) = l.map fun x => (x, f x)
  | [] => rfl
  | x :: l => by simp [zip_self_map f l]

section check
variable {ms : MerkleScheme} {word : F128 → Word} {node : Root → Root → Root}
  {leaf : List Word → List Bool → Root}

/-- **The forward direction**: for 22 ≤ m ≤ 35 and the deployed schedule, when the deployed opening accepts any
prover's proof on a record whose rounds are well formed, with the typed batched claim's total the deployed T and its
basis the deployed basis wherever the last weight reads it (`hbasis`), the deployed refusals the typed check cannot see
hold (`Shape`), and the typed `checkOpening` on the proof, the record's coins and the opened rows holds its last
equation and returns true. -/
theorem check_forward (hh : Hashes ms word node leaf) (salted : ms.saltBytes ≠ 0)
    (hpw : ∀ x, packing.pack (word x) = x) (S : Constraints) (low : 22 ≤ S.m) (high : S.m ≤ 35)
    (sch : _root_.Flock.Schedule) (hsch : sch ∈ _root_.Flock.fast100 S.m) (b : Batched F128 F128 S)
    (cap : Array ByteArray) (p : LigeritoProof) (basisAtD : Array F256 → ℕ → Array F256)
    (hbasis : ∀ (initial : List (Wide F128)) (levels : List (List (Wide F128))),
      (origT initial levels).length + lastCols S.m = S.m - 7 →
      (basisAtD (FlockSoundness.Refine.origE (wides initial) (levelArrays levels)) (lastCols S.m)).size =
          2 ^ lastCols S.m ∧
        ∀ y < 2 ^ lastCols S.m,
          (basisAtD (FlockSoundness.Refine.origE (wides initial) (levelArrays levels)) (lastCols S.m))[y]! =
            wide (Constructions.FlockTyped.basisAt (S.m - 7)
              (fun y => if h : y < 2 ^ (S.m - 7) then b.basis ⟨y, h⟩ else 0)
              (origT initial levels ++ bitsT (lastCols S.m) y)))
    {t t' : Transcript} (hwf : FlockSoundness.Refine.RoundsWF t.rounds)
    (h : _root_.Flock.ligerito ms sch b.total cap p basisAtD t = .ok ((), t')) :
    Shape S.m cap p ∧
    Hold (checkOpening omega packing.pack (fun c : F128 => c.lo.toNat) node leaf (8 * ms.saltBytes) S
      (cap.toList.map root) b (openingResponse S.m p) (openingCoins S.m t.rounds t.k) (openingsOf S.m word p)).1 ∧
    (checkOpening omega packing.pack (fun c : F128 => c.lo.toNat) node leaf (8 * ms.saltBytes) S
      (cap.toList.map root) b (openingResponse S.m p) (openingCoins S.m t.rounds t.k) (openingsOf S.m word p)).2 =
      true := by
  have hM := matches_of S.m low high sch hsch
  have h3 := hM.2.2.2.2.2.1
  obtain ⟨hcap, out, st, st', tr, tr', hL, hfin⟩ :=
    run_forward hh salted hpw S.m low high sch hM b.total cap p basisAtD hwf h
  have hz : (List.range ((schedule S.m).length - 1)).zip ((openingResponse S.m p).folds.zip
      (openingCoins S.m t.rounds t.k).folds) = (List.range (levelsAt S.m - 1)).map fun l =>
        (l, foldAt S.m p l, foldCoinsAt t.rounds (levelAt S.m l).lanes (startAt S.m t.k l)) := by
    simp only [schedule, List.length_map, List.length_range, openingResponse, openingCoins]
    rw [zip_map_map, zip_self_map]
  unfold checkOpening
  simp only
  rw [hz, List.foldl_map, foldl_range_congr _ (stepT S.m word p t.rounds t.k) _ _ (fun a l hl => by
    simp only [stepT, schedule, getD_range_map _ (show l < levelsAt S.m by omega)])]
  rw [show levelsAt S.m - 1 = levelsAt S.m - 2 + 1 by omega, range_fold_split]
  rw [show begin b.total (openingResponse S.m p).value (openingResponse S.m p).first
      (openingCoins S.m t.rounds t.k).point (openingCoins S.m t.rounds t.k).batch = begin b.total p.oodValues[0]!
      (unsaid p.messages[0]!) (coinsAt t.rounds t.k).toList (oneAt t.rounds (t.k + 1)) from rfl]
  generalize (List.range' 1 (levelsAt S.m - 2)).foldl (stepT S.m word p t.rounds t.k)
    (stepT S.m word p t.rounds t.k (begin b.total p.oodValues[0]! (unsaid p.messages[0]!)
      (coinsAt t.rounds t.k).toList (oneAt t.rounds (t.k + 1)), [cap.toList.map root], []) 0) = A at hL ⊢
  obtain ⟨hs, hoods, hconss, hlev, hext, hcaps, hpos, hpaths, hbound, hmsg, hyr, hood, hcbn, hqn, hcn⟩ := hL
  have hinit : ((openingCoins S.m t.rounds t.k).folds.headD ⟨[], [], ⟨[], [], 0⟩⟩).rounds =
      widesFrom t.rounds (t.k + 2) (firstLanes S.m) := by
    simp only [openingCoins]
    rw [show levelsAt S.m - 1 = levelsAt S.m - 2 + 1 by omega, List.range_succ_eq_map]
    rfl
  rw [hlev, hext] at hfin
  obtain ⟨hold, hood', hqn', hcn', hcbn'⟩ := last_holds p basisAtD (S.m - 7) (lastCols S.m) _ hbasis (by omega) _ _
    st st' tr tr' hs hoods hconss (fun cs hc => by
      have := hbound (consCtx cs) (by rw [hconss]; simp only [List.mem_map]; exact ⟨cs, hc, rfl⟩)
      simpa [consCtx] using this) hfin
  refine ⟨⟨hcap, hmsg, hood ▸ hood'.symm, hcbn ▸ hcbn'.symm, hqn ▸ hqn'.symm, hcn ▸ hcn'.symm,
    fun l hl => (hpaths l hl).1⟩, ?_⟩
  have hsl : (schedule S.m).length = levelsAt S.m := by simp [schedule]
  rw [hsl, show (schedule S.m).getD (levelsAt S.m - 1) ⟨0, 0, 0, 0⟩ = levelAt S.m (levelsAt S.m - 1) from
    getD_range_map _ (by omega) _]
  have hq : ∀ s : Carried F128 F128, query packing.pack (fun c : F128 => c.lo.toNat) (levelsAt S.m - 1)
      (levelAt S.m (levelsAt S.m - 1)) (openingCoins S.m t.rounds t.k).rounds
      ((openingsOf S.m word p).getD (levelsAt S.m - 1) ⟨[], [], []⟩) (openingCoins S.m t.rounds t.k).query none
      ⟨lanes s.claim (openingResponse S.m p).last (openingCoins S.m t.rounds t.k).rounds,
        s.levels ++ [(openingCoins S.m t.rounds t.k).rounds], s.samples, s.cons⟩ = lastT S.m word p t.rounds t.k s :=
    fun _ => rfl
  rw [hq, hpos, hcaps, hinit]
  refine ⟨by convert hold using 2; rfl, ?_⟩
  simp only [schedule, zip_map_map, Bool.and_eq_true, beq_iff_eq, List.all_eq_true]
  refine ⟨⟨⟨⟨⟨⟨by simp [openingResponse], by simp [openingCoins]⟩, by simp [openingsOf]; omega⟩,
    by simp [openingResponse]⟩, by simp [openingResponse, hyr]⟩, by simp [openingResponse, foldAt]⟩, ?_⟩
  intro x hx
  obtain ⟨l, hl, rfl⟩ : ∃ l < levelsAt S.m, x = ((levelAt S.m l, (capOf cap p l).toList.map root,
      posOf S.m t.rounds t.k l), l) := by
    rw [List.mem_iff_getElem] at hx
    obtain ⟨j, hj, rfl⟩ := hx
    simp only [List.length_zipIdx, List.length_map, List.length_range] at hj
    exact ⟨j, hj, by simp⟩
  exact (hpaths l hl).2

end check

open _root_.Flock (Switched) in
/-- **The forward direction at the deployed scheme** (`hm96-sha512/v1`, its salts of 1536 bits): for 22 ≤ m ≤ 35 and
the deployed schedule, when the deployed opening accepts any prover's proof on the ring switch's T and basis (the
switched claims of the deployed claims, which are the typed ones, `same`, their points read from the record's rounds
from round k₀, `seven`) on a record whose rounds are well formed, `Shape` holds, and the typed `checkOpening`, on the
typed batched claim of total T and the ring switch's typed basis, holds its last equation and returns true. -/
theorem ligerito_forward (S : Constraints) (low : 22 ≤ S.m) (high : S.m ≤ 35) (sch : _root_.Flock.Schedule)
    (hsch : sch ∈ _root_.Flock.fast100 S.m) (claims : Array _root_.Flock.Claim) (cs : Fin S.claims → Claim F128 F128 S)
    (same : ∀ k : Fin S.claims, IsClaim S claims[k.val]! (cs k)) (rounds : Array Round) (k₀ : ℕ)
    (seven : ∀ k : Fin S.claims, (rounds[k₀ + k.val]!).coins.size = 7) (T : F128) (cap : Array ByteArray)
    (p : LigeritoProof) {t t' : Transcript} (hwf : FlockSoundness.Refine.RoundsWF t.rounds)
    (h : _root_.Flock.ligerito MerkleScheme.hm96Sha512 sch T cap p (_root_.Flock.basis (switched S claims rounds k₀)) t =
      .ok ((), t')) :
    Shape S.m cap p ∧
      Hold (checkOpening omega packing.pack (fun c : F128 => c.lo.toNat) hmNode hmLeaf 1536 S (cap.toList.map root)
        ⟨T, fun w => basisTable S cs rounds k₀ w.val⟩ (openingResponse S.m p) (openingCoins S.m t.rounds t.k)
        (openingsOf S.m word p)).1 ∧
      (checkOpening omega packing.pack (fun c : F128 => c.lo.toNat) hmNode hmLeaf 1536 S (cap.toList.map root)
        ⟨T, fun w => basisTable S cs rounds k₀ w.val⟩ (openingResponse S.m p) (openingCoins S.m t.rounds t.k)
        (openingsOf S.m word p)).2 = true := by
  have hb : (fun y => if h : y < 2 ^ (S.m - 7) then basisTable S cs rounds k₀ (⟨y, h⟩ : Fin (2 ^ (S.m - 7))).val
      else 0) = basisTable S cs rounds k₀ := by
    funext y; unfold basisTable; split_ifs <;> rfl
  exact check_forward hm96_hashes (by decide) pack_word S low high sch hsch ⟨T, fun w => basisTable S cs rounds k₀ w.val⟩
    cap p _ (fun initial levels hqe => by
      simp only [hb]; exact basis_residual S claims cs same rounds k₀ seven initial levels _ hqe) hwf h

end Constructions.FlockTyped.Deployed
