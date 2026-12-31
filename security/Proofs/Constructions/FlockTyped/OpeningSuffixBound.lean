module

public import Proofs.Constructions.FlockTyped.OpeningSuffix
public import Proofs.Constructions.FlockTyped.OpeningSuffixClaim
public import Proofs.Constructions.FlockTyped.OpeningTerminal

/-! Count the intermediate verifier step at the challenges it actually reads. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Common

/-- Splitting a folded word gives the dimension of the next table. -/
theorem next_columns (m l : ℕ) (h1 : 22 ≤ m) (h2 : m ≤ 35) (hl : l < lastIndex m) :
    (levelOf m l).cols + 1 = (levelOf m (l + 1)).cols + 4 ∧
      (levelOf m (l + 1)).lanes = 4 := by
  have hs := schedule_shape m h1 h2
  simp only [lastIndex, length_schedule] at hl
  rw [levelOf, levelOf, schedule_getD _ _ (by omega), schedule_getD _ _ (by omega)]
  simp only [levelAt, Nat.add_one_ne_zero, ↓reduceIte, and_true]
  omega

/-- The two samples followed by the query block, with the lane
challenges held fixed. -/
def suffixDraws {F : Type} (elements : List F) (S : Constraints) (l : ℕ) :=
  Transfer.pairs (sampleDraws elements ((levelOf S.m l).cols + 1))
    (draws elements (slotCount S l + alphaCount S l + 1))

/-- The list bound is needed at the next level only. -/
def suffixBound {F : Type} (elements : List F) (S : Constraints) (rad : ℕ → ℕ) (l L : ℕ) :=
  let samples := sampleDraws elements ((levelOf S.m l).cols + 1)
  let queries := draws elements (slotCount S l + alphaCount S l + 1)
  samplesBound S.m (fun _ => L) elements.length l * queries.length +
    samples.length * queriesBound S rad elements.length L l

private theorem suffixBound_mono {F : Type} (elements : List F) (S : Constraints)
    (rad : ℕ → ℕ) (l : ℕ) {a b : ℕ} (le : a ≤ b) :
    suffixBound elements S rad l a ≤ suffixBound elements S rad l b := by
  unfold suffixBound samplesBound queriesBound
  dsimp only
  gcongr

variable {F Digest ι : Type} [Field F] [CharP F 2] [Extension F]
  (packing : Packing F) (ω : ℕ → F) (low : F → ℕ)

/-- A successful continuation may be chosen after all challenges. The
sample values used in it must follow the earlier challenge prefixes. -/
theorem suffix_level_bound (coin : Codec F) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
    (elements : List F) (nodup : elements.Nodup) (S : Constraints) (rad L : ℕ → ℕ)
    (h1 : 22 ≤ S.m) (h2 : S.m ≤ 35) (l : ℕ) (hl : l < lastIndex S.m)
    (lists : ListSize packing ω S rad L)
    (uniform : ∀ t ≤ (levelOf S.m l).d, ∀ v < 2 ^ t,
      hits elements (fun x => low x % 2 ^ t = v) * 2 ^ t = elements.length)
    (word next : ℕ → List Word) (W : Front F)
    (size : W.size = 2 ^ ((levelOf S.m l).lanes + (levelOf S.m l).cols))
    (s : Carried F F) (c : ι → FoldCoins F) (f : ι → Fold Digest F) (o : ι → Queried Digest)
    (fit : ∀ x, FoldFits S.m l (c x))
    (shape : ∀ x, lanesAt S.m l - 1 ≤ (f x).rounds.length ∧ (f x).samples.length = 2)
    (same : ∀ x y, (c x).rounds = (c y).rounds)
    (order : ∀ x y, (foldPhase coin bits digest width S.m l).Follows (c x) (c y) (f x) (f y))
    (rows : ∀ x, let pos := positions low (levelOf S.m l) (c x).query.queries
      (o x).rows = pos.map word ∧ ∀ p ∈ pos, (word p).length = 2 ^ (levelOf S.m l).lanes) :
    let lv := levelOf S.m l
    let A := fun x => (lanes s.claim (f x).rounds (c x).rounds).1
    hits (suffixDraws elements S l) (fun t => ∃ x, (c x).samples = t.1 ∧
      (c x).query = toQueryCoins (slotCount S l) (alphaCount S l) t.2 ∧
      Folds packing ω S rad word l W (c x).rounds ∧
      (∀ g, Near packing ω lv (rad l) word g → A x ≠ (foldedAt W (c x).rounds g).inner) ∧
      ¬ Doomed packing ω S rad next (l + 1) (level packing.pack low l lv (f x) (c x) (o x) s).1.claim.1
        (W.close ω low lv (c x))) ≤ suffixBound elements S rad l (L (l + 1)) := by
  intro lv A
  refine hits_of_some _ _ _ ?_
  rintro _ _ ⟨ref, _, _, fold, off, _⟩
  let n := lv.cols + 1
  let rs := (c ref).rounds
  have hi : l + 1 < levelsAt S.m := by simp only [lastIndex, length_schedule] at hl; omega
  have levelEq : lv = levelAt S.m l := schedule_getD _ _ (by omega)
  obtain ⟨cols, lanesNext⟩ := next_columns S.m l h1 h2 hl
  have points : n = (levelAt S.m (l + 1)).cols + 4 := by
    rw [← schedule_getD _ _ hi]
    exact cols
  have len : rs.length = lv.lanes := by rw [levelEq]; exact (fit ref).1
  have ne : rs ≠ [] := by
    have pos : 0 < rs.length := by rw [len, levelEq]; exact lanesAt_pos _ _
    exact List.ne_nil_of_length_pos pos
  have dim : (W.rounds true rs).1.size = 2 ^ n := by
    change W.size = 2 ^ (lv.lanes + lv.cols) at size
    rw [(rounds_halves _ _).2 ne]
    simp only [Front.split, halveAll_size, len, size, pow_add, Nat.mul_div_cancel_left _ (Nat.two_pow_pos _)]
    exact (pow_succ' 2 lv.cols).symm
  have rep (x : ι) : ∃ (z w : Fin n → F) (β γ : F),
      (c x).samples = [(List.ofFn z, β), (List.ofFn w, γ)] := by
    rw [points]
    obtain ⟨_, _, z, w, β, γ, _, _, _, eq⟩ := foldFits_ofFn (lanesAt_pos S.m l) (fit x)
    exact ⟨z, w, β, γ, by rw [eq]⟩
  choose z w β γ drawn using rep
  obtain ⟨Y₀, Y₁, step⟩ := suffix_level_order ref packing.pack low lv s coin bits digest width S.m l n
    c f z w β γ fit shape drawn same order
  obtain ⟨G, small, _, cover⟩ := near_list packing ω _ _ next _ _ (lists (l + 1) hl next)
  have N : (W.rounds true rs).1.size =
      2 ^ ((levelOf S.m (l + 1)).cols + (levelOf S.m (l + 1)).lanes) := by
    rw [dim, lanesNext, ← cols]
  have main := suffix_samples_queries packing ω low elements nodup S rad l word next W rs ne dim
    (A ref) off fold G (by rw [N]; exact cover) Y₀ Y₁ uniform _ (slots_le S l)
  refine (hits.mono _ ?_).trans (main.trans ?_)
  · rintro ⟨a, t⟩ ⟨x, sa, qt, _, _, good⟩
    unfold Doomed at good
    simp only [not_forall, ne_eq, not_not] at good
    obtain ⟨g, near, eq⟩ := good
    have hr := (rows x).2
    rw [(step x).2.2 (o x), (rows x).1, Front.close, same x ref, sa, qt] at eq
    rw [qt] at hr
    refine ⟨fun j hj => hr _ ?_, g, near, eq⟩
    let pos := positions low lv (toQueryCoins (slotCount S l) (alphaCount S l) t).queries
    have plen : pos.length = slotCount S l :=
      positions_length low lv fun i : Fin (slotCount S l) => t ⟨i.val, by omega⟩
    change pos.getD j 0 ∈ pos
    rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (show j < pos.length by rw [plen]; exact hj),
      Option.getD_some]
    exact List.getElem_mem _
  · refine le_trans ?_ (suffixBound_mono elements S rad l small)
    unfold suffixBound samplesBound
    dsimp only
    rw [← cols]
    exact le_rfl

end Constructions.FlockTyped
