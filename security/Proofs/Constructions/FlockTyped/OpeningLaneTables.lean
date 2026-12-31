module

public import Proofs.Constructions.FlockTyped.OpeningLanesCount
public import Proofs.Constructions.FlockTyped.OpeningSound

/-! Lane soundness at a fixed word, weight and incoming claim. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Common

theorem seqs_draws {A : Type} (xs : List A) : ∀ n, seqs xs n = (draws xs n).map List.ofFn
  | 0 => rfl
  | n + 1 => by
    rw [Constructions.Common.seqs_succ, seqs_draws xs n, draws, List.map_flatMap]
    congr 1
    funext a
    simp [List.ofFn_succ, Function.comp_def]

section near
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] (packing : Packing E) (ω : Nat → E)

/-- **The near tables as a list**: where pairwise distinct tables near a word number at most L, some L of them stand
    for all, each near table agreeing with one of them on the first N entries. -/
theorem near_list (lv : Level) (rad : Nat) (word : Nat → List Word) (L N : Nat)
    (bound : ∀ gs : List (Nat → E), gs.Pairwise (fun g g' => ∃ i < N, g i ≠ g' i) →
      (∀ g ∈ gs, Near packing ω lv rad word g) → gs.length ≤ L) :
    ∃ G : List (Nat → E), G.length ≤ L ∧ (∀ g ∈ G, Near packing ω lv rad word g) ∧
      ∀ g, Near packing ω lv rad word g → ∃ g' ∈ G, ∀ i < N, g i = g' i := by
  classical
  let P := fun k => ∃ gs : List (Nat → E), gs.length = k ∧ gs.Pairwise (fun g g' => ∃ i < N, g i ≠ g' i) ∧
    ∀ g ∈ gs, Near packing ω lv rad word g
  have p0 : P 0 := ⟨[], rfl, List.Pairwise.nil, fun _ h => absurd h List.not_mem_nil⟩
  obtain ⟨gs, len, pw, near⟩ := Nat.findGreatest_spec (P := P) (Nat.zero_le L) p0
  refine ⟨gs, len ▸ Nat.findGreatest_le L, near, fun g hg => ?_⟩
  by_contra none
  push Not at none
  have more : P (Nat.findGreatest P L + 1) := ⟨g :: gs, by simp [len], List.pairwise_cons.mpr
    ⟨fun g' h => by obtain ⟨i, hi, ne⟩ := none g' h; exact ⟨i, hi, ne⟩, pw⟩,
    fun g' h => by rcases List.mem_cons.mp h with rfl | h; exacts [hg, near g' h]⟩
  have le : Nat.findGreatest P L + 1 ≤ L := by
    have := bound _ more.choose_spec.2.1 more.choose_spec.2.2
    rw [more.choose_spec.1] at this
    exact this
  exact Nat.findGreatest_is_greatest (Nat.lt_succ_self _) le more

end near

/-- If every nearby table is off the incoming claim, at most two
challenges per lane and candidate can put its fold on the new claim.
The messages need only be causal. -/
theorem lanes_near_count {F : Type} [Field F] [CharP F 2] [Extension F] [IsDomain (Wide F)]
    (packing : Packing F) (ω : ℕ → F) (S : Constraints) (rad L : ℕ → ℕ) (l : ℕ) (hl : l ≤ lastIndex S.m)
    (word : ℕ → List Word) (W : Front F)
    (hw : W.size = 2 ^ ((levelOf S.m l).lanes + (levelOf S.m l).cols))
    (size : ListSize packing ω S rad L) (elements : List (Wide F)) (nodup : elements.Nodup)
    (n : ℕ) (hn : (levelOf S.m l).lanes = n) (A : Wide F) (M : (Fin n → Wide F) → ℕ → Said F)
    (causal : ∀ k r r', (∀ j : Fin n, j.val < k → r j = r' j) → M r k = M r' k) :
    hits (draws elements n) (fun r => Doomed packing ω S rad word l A W ∧
      ∃ g, Near packing ω (levelOf S.m l) (rad l) word g ∧
        lanesAfter A (M r) (List.ofFn r) n = (foldedAt W (List.ofFn r) g).inner) ≤
      L l * (n * (2 * elements.length ^ (n - 1))) := by
  obtain ⟨G, hG, nearG, cover⟩ := near_list packing ω (levelOf S.m l) (rad l) word (L l)
    (2 ^ ((levelOf S.m l).cols + (levelOf S.m l).lanes)) (size l hl word)
  have div : 2 ^ n ∣ W.size := by rw [hw, hn]; exact pow_dvd_pow 2 (by omega)
  refine (hits.mono _ fun r ev => ?_).trans ((hits.union _ G (fun g r => A ≠ (W.withTable g).inner ∧
      lanesAfter A (M r) (List.ofFn r) n = (halveAll (List.ofFn r) (W.withTable g)).inner)
    (fun _ => n * (2 * elements.length ^ (n - 1))) fun g _ =>
      lanes_count elements nodup n (W.withTable g) div A M causal).trans ?_)
  · obtain ⟨off, g, near, eq⟩ := ev
    obtain ⟨u, hu, agree⟩ := cover g near
    refine ⟨u, hu, off u (nearG u hu), ?_⟩
    rw [eq, foldedAt, (rounds_halves _ _).1]
    refine halveAll_inner_congr _ _ _ rfl (fun i hi => ?_) rfl
    change i < W.size at hi
    rw [hw, Nat.add_comm] at hi
    simp only [Front.withTable, Function.comp_apply, agree i hi]
  · rw [List.map_const', List.sum_replicate, smul_eq_mul]
    exact Nat.mul_le_mul_right _ hG

end Constructions.FlockTyped
