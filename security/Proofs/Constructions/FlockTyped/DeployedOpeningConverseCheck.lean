module

public import Proofs.Constructions.FlockTyped.DeployedOpeningConverseFold

/-! The typed check on the deployed proof, as its levels (`check_typed`): its equation is the last level's
(`lastT`), its bit that the last word has its length and every level's paths verify (`bit_paths`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed.Converse
open Constructions.FlockTyped Constructions.FlockTyped.Deployed
open _root_.Flock (F128 F256 LigeritoProof Round LState)

theorem zip_range_map {β γ : Type} (f : ℕ → β) (g : ℕ → γ) : ∀ l : List ℕ,
    l.zip ((l.map f).zip (l.map g)) = l.map fun x => (x, f x, g x)
  | [] => rfl
  | x :: l => by simp [zip_range_map f g l]

theorem foldl_zip_range {α β γ : Type} (G : α → ℕ × β × γ → α) (f : ℕ → β) (g : ℕ → γ) (n : ℕ) (a : α) :
    ((List.range n).zip (((List.range n).map f).zip ((List.range n).map g))).foldl G a =
      (List.range n).foldl (fun a l => G a (l, f l, g l)) a := by
  rw [zip_range_map, List.foldl_map]

theorem foldl_congr_mem {α β : Type} (f g : α → β → α) : ∀ (l : List β), (∀ a, ∀ x ∈ l, f a x = g a x) → ∀ a,
    l.foldl f a = l.foldl g a
  | [], _, _ => rfl
  | x :: l, h, a => by
    rw [List.foldl_cons, List.foldl_cons, h a x (List.mem_cons_self ..)]
    exact foldl_congr_mem f g l (fun a y hy => h a y (List.mem_cons_of_mem _ hy)) _

theorem all_const_true {α : Type} (l : List α) : (l.all fun _ => true) = true := by simp

theorem schedule_length (m : ℕ) : (schedule m).length = levelsAt m := by simp [schedule]

theorem schedule_getD (m l : ℕ) (hl : l < levelsAt m) (d : Level) : (schedule m).getD l d = levelAt m l :=
  getD_range_map _ hl d

theorem headD_range_map {α : Type} (f : ℕ → α) (n : ℕ) (hn : 0 < n) (d : α) : ((List.range n).map f).headD d = f 0 := by
  obtain ⟨n, rfl⟩ : ∃ j, n = j + 1 := ⟨n - 1, by omega⟩
  rw [List.range_succ_eq_map]
  rfl

section
variable (pack : Word → F128) (word : F128 → Word) (m : ℕ) (cap : Array ByteArray) (p : LigeritoProof)
  (rs : Array Round) (k : ℕ) (T : F128)

/-- **The typed check's last level**, after the levels below it: its lane rounds, then its queries. -/
def lastT : Carried F128 F128 × List ℕ :=
  query pack (fun x : F128 => x.lo.toNat) (levelsAt m - 1) (levelAt m (levelsAt m - 1))
    (widesFrom rs (startAt m k (levelsAt m - 1)) 4) ((openingsOf m word p).getD (levelsAt m - 1) ⟨[], [], []⟩)
    (queryCoinsAt rs (startAt m k (levelsAt m - 1) + 4)) none
    { (typedAt pack word m cap p rs k T (levelsAt m - 1)).1 with
      claim := lanes (typedAt pack word m cap p rs k T (levelsAt m - 1)).1.claim
        (msgsFrom p (msgAt m (levelsAt m - 1)) 4) (widesFrom rs (startAt m k (levelsAt m - 1)) 4),
      levels := (typedAt pack word m cap p rs k T (levelsAt m - 1)).1.levels ++
        [widesFrom rs (startAt m k (levelsAt m - 1)) 4] }

/-- **The typed check's last level** after the state s of the levels below it. -/
def lastOf (s : Carried F128 F128) : Carried F128 F128 × List ℕ :=
  query pack (fun x : F128 => x.lo.toNat) (levelsAt m - 1) (levelAt m (levelsAt m - 1))
    (widesFrom rs (startAt m k (levelsAt m - 1)) 4) ((openingsOf m word p).getD (levelsAt m - 1) ⟨[], [], []⟩)
    (queryCoinsAt rs (startAt m k (levelsAt m - 1) + 4)) none
    { s with
      claim := lanes s.claim (msgsFrom p (msgAt m (levelsAt m - 1)) 4) (widesFrom rs (startAt m k (levelsAt m - 1)) 4),
      levels := s.levels ++ [widesFrom rs (startAt m k (levelsAt m - 1)) 4] }

theorem lastT_eq :
    lastT pack word m cap p rs k T = lastOf pack word m p rs k (typedAt pack word m cap p rs k T (levelsAt m - 1)).1 :=
  rfl
end

/-- **The typed check on the deployed proof**: its equation is the last level's, at the weight of the levels' coins,
samples and queries; its bit, that the last word has 2^(ext + 1) words and every level's paths verify. -/
theorem check_typed (pack : Word → F128) (word : F128 → Word) (node : ByteArray → ByteArray → ByteArray)
    (leaf : List Word → List Bool → ByteArray) (sb : ℕ) (S : Constraints) (h3 : 3 ≤ levelsAt S.m) (cap : Array ByteArray)
    (p : LigeritoProof) (rs : Array Round) (k : ℕ) (b : Batched F128 F128 S) :
    checkOpening omega pack (fun x : F128 => x.lo.toNat) node leaf sb S cap.toList b (openingResponse S.m p)
      (openingCoins S.m rs k) (openingsOf S.m word p) =
   (lastEquation (lastCols S.m) (residual omega (S.m - 7) (lastCols S.m) (fun y => if h : y < 2 ^ (S.m - 7) then b.basis[y] else 0)
      (lanesOf S.m rs k 0) (lastT pack word S.m cap p rs k b.total).1.levels (lastT pack word S.m cap p rs k b.total).1.samples
      (lastT pack word S.m cap p rs k b.total).1.cons) p.finalProof.yr.toList (lastT pack word S.m cap p rs k b.total).1.claim.1,
    (p.finalProof.yr.toList.length == 2 ^ (lastCols S.m + 1)) &&
      ((schedule S.m).zip ((typedAt pack word S.m cap p rs k b.total (levelsAt S.m - 1)).2.1.zip
        ((typedAt pack word S.m cap p rs k b.total (levelsAt S.m - 1)).2.2 ++ [(lastT pack word S.m cap p rs k b.total).2]))).zipIdx.all
        fun ((lv, cp, ps), l) => paths node leaf sb lv cp ps ((openingsOf S.m word p).getD l ⟨[], [], []⟩)) := by
  unfold checkOpening checkOpeningOn checkOpeningWith checkFrom opened
  simp only [openingResponse, openingCoins, schedule_length, foldl_zip_range]
  rw [foldl_congr_mem _ (stepT pack word S.m p rs k) _ (fun a l hl => by
    rw [schedule_getD _ l (by simp at hl; omega)]; rfl)]
  rw [headD_range_map _ _ (by omega), schedule_getD _ _ (by omega)]
  refine Prod.ext rfl ?_
  dsimp only
  simp only [openingsOf, List.length_map, List.length_range, List.all_map, Function.comp_def, foldAt,
    beq_self_eq_true, Bool.true_and, Nat.sub_add_cancel (show 1 ≤ levelsAt S.m by omega), List.length_cons,
    List.length_nil]
  rw [all_const_true, Bool.and_true,
    (openingResponse_sends S.m p).1, (openingResponse_sends S.m p).2, Bool.and_true, Bool.and_true]
  rfl

theorem zipIdx_range_map {α : Type} (f : ℕ → α) (n : ℕ) :
    ((List.range n).map f).zipIdx = (List.range n).map fun i => (f i, i) := by
  apply List.ext_getElem (by simp)
  intro i h1 h2
  simp [List.getElem_zipIdx]

theorem lastT_pos (pack : Word → F128) (word : F128 → Word) (m : ℕ) (cap : Array ByteArray) (p : LigeritoProof)
    (rs : Array Round) (k : ℕ) (T : F128) (h : 2 ≤ levelsAt m) :
    (lastT pack word m cap p rs k T).2 = posOf m rs k (levelsAt m - 1) := by
  unfold lastT query posOf
  rw [ite_eq_right_iff.mpr (fun h' => absurd h' (by omega)), levelAt_lanes m _ (by omega)]
  rfl

/-- **What the typed bit says**: the last word has 2^(ext + 1) words, and every level's paths verify. -/
theorem bit_paths (pack : Word → F128) (word : F128 → Word) (node : ByteArray → ByteArray → ByteArray)
    (leaf : List Word → List Bool → ByteArray) (sb : ℕ) (S : Constraints) (h3 : 3 ≤ levelsAt S.m) (cap : Array ByteArray)
    (p : LigeritoProof) (rs : Array Round) (k : ℕ) (b : Batched F128 F128 S)
    (hbit : (checkOpening omega pack (fun x : F128 => x.lo.toNat) node leaf sb S cap.toList b
      (openingResponse S.m p) (openingCoins S.m rs k) (openingsOf S.m word p)).2 = true) :
    p.finalProof.yr.size = 2 ^ (lastCols S.m + 1) ∧ ∀ l < levelsAt S.m, PathsAt S.m node leaf sb word cap p rs k l := by
  rw [check_typed pack word node leaf sb S h3 cap p rs k b] at hbit
  simp only [Bool.and_eq_true, beq_iff_eq, Array.length_toList] at hbit
  obtain ⟨hw, hall⟩ := hbit
  refine ⟨hw, fun l hl => ?_⟩
  have hp : (typedAt pack word S.m cap p rs k b.total (levelsAt S.m - 1)).2.2 ++
      [(lastT pack word S.m cap p rs k b.total).2] = (List.range (levelsAt S.m)).map (posOf S.m rs k) := by
    rw [typedAt_pos _ _ _ _ _ _ _ _ _ (by omega), lastT_pos _ _ _ _ _ _ _ _ (by omega)]
    conv_rhs => rw [show levelsAt S.m = levelsAt S.m - 1 + 1 by omega, List.range_succ, List.map_append]
    rfl
  rw [typedAt_caps, show levelsAt S.m - 1 + 1 = levelsAt S.m by omega, hp,
    show schedule S.m = (List.range (levelsAt S.m)).map (levelAt S.m) from rfl, zip_map_map, zip_map_map] at hall
  rw [zipIdx_range_map, List.all_map, List.all_eq_true] at hall
  exact hall l (List.mem_range.mpr hl)

end Constructions.FlockTyped.Deployed.Converse
