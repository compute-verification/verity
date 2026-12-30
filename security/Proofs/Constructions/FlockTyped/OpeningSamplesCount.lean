import Proofs.Constructions.FlockTyped.OpeningQueries

/-! The out-of-domain samples' count, of the sample coins alone (`samples_count`): two points, each with its batching
coin drawn after the value sent at the point. A table off the claim is put on it by one of the two batching coins
at most; two tables that differ on the front's entries both stay on it only where one batching coin joins them or
both points are roots of their difference (`hits_eqAt`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Finset
open Constructions.Common (hits_flatMap hits_map sum_two)

variable {F : Type} [Field F] [CharP F 2] [Extension F]

/-- Every draw of a level's two samples from `elements`: each point's n coordinates, then its batching coin. -/
def sampleDraws (elements : List F) (n : ℕ) : List (List (List F × F)) :=
  (draws elements n).flatMap fun z₀ => elements.flatMap fun β₀ => (draws elements n).flatMap fun z₁ =>
    elements.map fun β₁ => [(List.ofFn z₀, β₀), (List.ofFn z₁, β₁)]

omit [Field F] [CharP F 2] [Extension F] in
theorem mem_sampleDraws (elements : List F) (n : ℕ) (z₀ z₁ : Fin n → F) (β₀ β₁ : F) :
    [(List.ofFn z₀, β₀), (List.ofFn z₁, β₁)] ∈ sampleDraws elements n ↔
      z₀ ∈ draws elements n ∧ β₀ ∈ elements ∧ z₁ ∈ draws elements n ∧ β₁ ∈ elements := by
  simp only [sampleDraws, List.mem_flatMap, List.mem_map, List.cons.injEq, Prod.mk.injEq, List.ofFn_inj, and_true]
  constructor
  · rintro ⟨a, ha, b, hb, c, hc, d, hd, ⟨rfl, rfl⟩, rfl, rfl⟩
    exact ⟨ha, hb, hc, hd⟩
  · rintro ⟨ha, hb, hc, hd⟩
    exact ⟨z₀, ha, β₀, hb, z₁, hc, β₁, hd, ⟨rfl, rfl⟩, rfl, rfl⟩

omit [CharP F 2] [Extension F] in
/-- A batch joins two sums at one coin at most, unless they and the numbers the coin multiplies are the same. -/
theorem hits_batch_one (elements : List F) (nodup : elements.Nodup) (A B u v : Wide F) (nz : ¬ (A = B ∧ u = v)) :
    hits elements (fun β => A + u * β = B + v * β) ≤ 1 := by
  by_cases h : A = B
  · subst h
    refine (hits.mono _ fun β hβ => ?_).trans (hits_value elements nodup 0)
    rcases batch_cancel A u v β hβ with h0 | h0
    · exact h0
    · exact absurd ⟨rfl, h0⟩ nz
  · exact hits_batch_off elements nodup A B u v (Ne.symm h)

omit [CharP F 2] [Extension F] in
open Classical in
/-- A sum that takes one bound where E holds and another elsewhere. -/
theorem sum_le_ite {A : Type} (l : List A) (f : A → ℕ) (E : A → Prop) (X Y : ℕ)
    (h : ∀ a ∈ l, f a ≤ if E a then X else Y) : (l.map f).sum ≤ hits l E * X + l.length * Y := by
  classical
  refine (sum_le l (g := fun a => if E a then X else Y) h).trans ?_
  rw [sum_two E _ X Y l (fun a _ h => by simp [h]) (fun a _ h => by simp [h])]
  have : hits l (fun a => ¬ E a) ≤ l.length := by unfold hits; exact List.countP_le_length
  nlinarith

omit [CharP F 2] [Extension F] in
/-- **The last batching coin**: draws of the two samples on which a + u·β₁ = b + v·β₁ (each read at the coins before
    β₁) number at most |elements|^(2n+1) plus |elements| times the draws of the coins before β₁ on which a = b and
    u = v. -/
theorem hits_last_batch (elements : List F) (nodup : elements.Nodup) (n : ℕ) (E : List (List F × F) → Prop)
    (a b u v : (Fin n → F) → F → (Fin n → F) → Wide F) (K : (Fin n → F) → F → (Fin n → F) → Prop)
    (hK : ∀ z₀ β₀ z₁, a z₀ β₀ z₁ = b z₀ β₀ z₁ ∧ u z₀ β₀ z₁ = v z₀ β₀ z₁ → K z₀ β₀ z₁)
    (ev : ∀ z₀ β₀ z₁ β₁, E [(List.ofFn z₀, β₀), (List.ofFn z₁, β₁)] →
      a z₀ β₀ z₁ + u z₀ β₀ z₁ * β₁ = b z₀ β₀ z₁ + v z₀ β₀ z₁ * β₁) (kb : ℕ)
    (few : hits ((draws elements n).flatMap fun z₀ => elements.flatMap fun β₀ =>
      (draws elements n).map fun z₁ => (z₀, β₀, z₁)) (fun t => K t.1 t.2.1 t.2.2) ≤ kb) :
    hits (sampleDraws elements n) E ≤ elements.length ^ (2 * n + 1) + elements.length * kb := by
  classical
  let T := (draws elements n).flatMap fun z₀ => elements.flatMap fun β₀ =>
    (draws elements n).map fun z₁ => (z₀, β₀, z₁)
  have hS : sampleDraws elements n = T.flatMap fun t =>
      elements.map fun β₁ => [(List.ofFn t.1, t.2.1), (List.ofFn t.2.2, β₁)] := by
    simp only [sampleDraws, T, List.flatMap_assoc, List.flatMap_map]
  have hT : T.length = elements.length ^ (2 * n) * elements.length := by
    simp only [T, List.length_flatMap, List.length_map, length_draws, sum_const]
    ring
  rw [hS, hits.flatMap]
  refine (sum_le_ite T _ (fun t => K t.1 t.2.1 t.2.2) elements.length 1 fun t _ => ?_).trans ?_
  · rw [hits_map]
    split_ifs with hk
    · unfold hits; exact List.countP_le_length
    · exact (hits.mono _ fun β h => ev _ _ _ β h).trans
        (hits_batch_one elements nodup _ _ _ _ fun h => hk (hK _ _ _ h))
  · rw [hT, pow_succ, Nat.mul_one]
    nlinarith [Nat.mul_le_mul_right elements.length few]

omit [CharP F 2] [Extension F] in
/-- **The first batching coin**: of the draws of the first point, its batching coin and the second point, those on
    which a₀ + u₀·β₀ = b₀ + v₀·β₀ (read at the first point) and Q holds of the second point number at most
    (|elements|^n + |elements|·p)·q, where a₀ = b₀ and u₀ = v₀ at p of the first points and Q holds at q of the
    second. -/
theorem hits_first_batch (elements : List F) (nodup : elements.Nodup) (n : ℕ)
    (a₀ b₀ u₀ v₀ : (Fin n → F) → Wide F) (Q : (Fin n → F) → Prop) (K : (Fin n → F) → F → (Fin n → F) → Prop)
    (hK : ∀ z₀ β₀ z₁, K z₀ β₀ z₁ → a₀ z₀ + u₀ z₀ * β₀ = b₀ z₀ + v₀ z₀ * β₀ ∧ Q z₁) (p q : ℕ)
    (hp : hits (draws elements n) (fun z => a₀ z = b₀ z ∧ u₀ z = v₀ z) ≤ p) (hq : hits (draws elements n) Q ≤ q) :
    hits ((draws elements n).flatMap fun z₀ => elements.flatMap fun β₀ =>
      (draws elements n).map fun z₁ => (z₀, β₀, z₁)) (fun t => K t.1 t.2.1 t.2.2) ≤
        (elements.length ^ n + elements.length * p) * q := by
  classical
  rw [hits.flatMap]
  refine (sum_le_ite _ _ (fun z => a₀ z = b₀ z ∧ u₀ z = v₀ z) (elements.length * q) q fun z₀ _ => ?_).trans ?_
  · rw [hits.flatMap]
    refine (sum_le_ite _ _ (fun β₀ => a₀ z₀ + u₀ z₀ * β₀ = b₀ z₀ + v₀ z₀ * β₀) q 0 fun β₀ _ => ?_).trans ?_
    · split_ifs with h
      · rw [hits_map]; exact (hits.mono _ fun z₁ hz => (hK _ _ _ hz).2).trans hq
      · rw [hits_map]; exact Nat.le_of_eq (hits.zero _ fun z₁ _ hz => h (hK _ _ _ hz).1)
    · rw [Nat.mul_zero, Nat.add_zero]
      split_ifs with h
      · have : hits elements (fun β₀ => a₀ z₀ + u₀ z₀ * β₀ = b₀ z₀ + v₀ z₀ * β₀) ≤ elements.length := by
          unfold hits; exact List.countP_le_length
        exact Nat.mul_le_mul_right q this
      · have := hits_batch_one elements nodup (a₀ z₀) (b₀ z₀) (u₀ z₀) (v₀ z₀) h
        nlinarith
  · rw [length_draws]
    nlinarith [Nat.mul_le_mul_right (elements.length * q) hp]

/-- A table's sum at a point: its sum against eq at the point, over the front's entries. -/
def Front.at (V : Front F) (g : ℕ → F) (z : List F) : Wide F :=
  ({ V.withTable g with weight := fun y => Wide.ofE (eqList z y) } : Front F).inner

/-- **A table's sum against the sampled weight**: its sum against the front, with its sum at each point at the
    point's batching coin. -/
theorem sampled_two_inner (V : Front F) (g : ℕ → F) (z₀ z₁ : List F) (β₀ β₁ : F) :
    ((V.sampled [(z₀, β₀), (z₁, β₁)]).withTable g).inner =
      (V.withTable g).inner + V.at g z₀ * β₀ + V.at g z₁ * β₁ := by
  show (((V.withTable g).join _ β₀).join _ β₁).inner = _
  rw [join_inner, join_inner]
  rfl

/-- **Two tables apart at a point**: tables that differ on the front's 2^n entries have the same sum at no more than
    n·|elements|^(n−1) of the draws of the point. -/
theorem hits_at_apart (elements : List F) (nodup : elements.Nodup) (n : ℕ) (V : Front F) (hV : V.size = 2 ^ n)
    (g g' : ℕ → F) (apart : ∃ i < V.size, g i ≠ g' i) :
    hits (draws elements n) (fun z => V.at g (List.ofFn z) = V.at g' (List.ofFn z)) ≤
      n * elements.length ^ (n - 1) := by
  obtain ⟨i, hi, ne⟩ := apart
  refine (hits.mono _ fun z hz => ?_).trans (hits_eqAt elements nodup n (fun u => g u - g' u) i (hV ▸ hi)
    (sub_ne_zero.mpr ne))
  unfold Front.at at hz
  rw [inner_eq, inner_eq] at hz
  have h0 := congrArg Wide.c0 hz
  simp only [Front.withTable, Function.comp_apply, hV, sum_c0, wide_mul, wide_ofE, eqList_ofFn, mul_zero,
    add_zero] at h0
  rw [← sub_eq_zero, ← sum_sub_distrib] at h0
  rw [← h0]
  exact sum_congr rfl fun u _ => by ring

/-- **The samples' count**: of the draws of the two samples, those on which some table of G, whose sum against the
    front V is off the claim A, is on the claim after the samples (each value Y read at the coins before its batching
    coin), or two tables of H that differ on V's entries have the same sum against the sampled weight, number at most
    |G|·2·|elements|^(2n+1) + |H|²·(|elements|^(2n+1) + |elements|·(|elements|^n + |elements|·n·|elements|^(n−1))·
    n·|elements|^(n−1)). Of the parameters: V has 2^n entries, n the points' length. -/
theorem samples_count (elements : List F) (nodup : elements.Nodup) (n : ℕ) (V : Front F) (hV : V.size = 2 ^ n)
    (A : Wide F) (Y₀ : (Fin n → F) → Wide F) (Y₁ : (Fin n → F) → F → (Fin n → F) → Wide F) (G H : List (ℕ → F))
    (off : ∀ g ∈ G, A ≠ (V.withTable g).inner) (E : List (List F × F) → Prop)
    (ev : ∀ z₀ β₀ z₁ β₁, [(List.ofFn z₀, β₀), (List.ofFn z₁, β₁)] ∈ sampleDraws elements n →
      E [(List.ofFn z₀, β₀), (List.ofFn z₁, β₁)] → (∃ g ∈ G, A + Y₀ z₀ * β₀ + Y₁ z₀ β₀ z₁ * β₁ =
        ((V.sampled [(List.ofFn z₀, β₀), (List.ofFn z₁, β₁)]).withTable g).inner) ∨
      ∃ h ∈ H, ∃ h' ∈ H, (∃ i < V.size, h i ≠ h' i) ∧
        ((V.sampled [(List.ofFn z₀, β₀), (List.ofFn z₁, β₁)]).withTable h).inner =
          ((V.sampled [(List.ofFn z₀, β₀), (List.ofFn z₁, β₁)]).withTable h').inner) :
    hits (sampleDraws elements n) E ≤ G.length * (2 * elements.length ^ (2 * n + 1)) +
      H.length * H.length * (elements.length ^ (2 * n + 1) + elements.length *
        ((elements.length ^ n + elements.length * (n * elements.length ^ (n - 1))) *
          (n * elements.length ^ (n - 1)))) := by
  classical
  let pk := fun (z₀ : Fin n → F) (β₀ : F) (z₁ : Fin n → F) (β₁ : F) => [(List.ofFn z₀, β₀), (List.ofFn z₁, β₁)]
  have inj : ∀ {z₀ β₀ z₁ β₁ z₀' β₀' z₁' β₁'}, pk z₀ β₀ z₁ β₁ = pk z₀' β₀' z₁' β₁' →
      z₀ = z₀' ∧ β₀ = β₀' ∧ z₁ = z₁' ∧ β₁ = β₁' := fun h => by
    simp only [pk, List.cons.injEq, Prod.mk.injEq, List.ofFn_inj, and_true] at h
    exact ⟨h.1.1, h.1.2, h.2.1, h.2.2⟩
  have shape : ∀ s ∈ sampleDraws elements n, ∃ z₀ β₀ z₁ β₁, s = pk z₀ β₀ z₁ β₁ := fun s hs => by
    simp only [sampleDraws, List.mem_flatMap, List.mem_map] at hs
    obtain ⟨z₀, -, β₀, -, z₁, -, β₁, -, rfl⟩ := hs
    exact ⟨z₀, β₀, z₁, β₁, rfl⟩
  let L := elements.length
  -- the event of one table of G, and of one pair of H
  let Eg := fun (g : ℕ → F) (s : List (List F × F)) => ∃ z₀ β₀ z₁ β₁, s = pk z₀ β₀ z₁ β₁ ∧
    A + Y₀ z₀ * β₀ + Y₁ z₀ β₀ z₁ * β₁ = ((V.sampled (pk z₀ β₀ z₁ β₁)).withTable g).inner
  let Eh := fun (hh : (ℕ → F) × (ℕ → F)) (s : List (List F × F)) => ∃ z₀ β₀ z₁ β₁, s = pk z₀ β₀ z₁ β₁ ∧
    (∃ i < V.size, hh.1 i ≠ hh.2 i) ∧
    ((V.sampled (pk z₀ β₀ z₁ β₁)).withTable hh.1).inner = ((V.sampled (pk z₀ β₀ z₁ β₁)).withTable hh.2).inner
  refine (hits.mono_mem _ (c := fun s => (∃ g ∈ G, Eg g s) ∨ ∃ hh ∈ Transfer.pairs H H, Eh hh s)
    fun s hs e => ?_).trans ((hits.split _ fun _ h => h).trans (Nat.add_le_add
      ((hits.union _ G Eg (fun _ => 2 * L ^ (2 * n + 1)) fun g hg => ?_).trans (by rw [sum_const]))
      ((hits.union _ (Transfer.pairs H H) Eh (fun _ => L ^ (2 * n + 1) + L * ((L ^ n + L * (n * L ^ (n - 1))) *
        (n * L ^ (n - 1)))) fun hh hh' => ?_).trans (by rw [sum_const]; simp [Transfer.pairs, L]))))
  · obtain ⟨z₀, β₀, z₁, β₁, rfl⟩ := shape s hs
    rcases ev z₀ β₀ z₁ β₁ hs e with ⟨g, hg, eq⟩ | ⟨h, hh, h', hh', apart, eq⟩
    · exact .inl ⟨g, hg, z₀, β₀, z₁, β₁, rfl, eq⟩
    · exact .inr ⟨(h, h'), by simp [Transfer.pairs, hh, hh'], z₀, β₀, z₁, β₁, rfl, apart, eq⟩
  · refine (hits_last_batch elements nodup n (Eg g) (fun z₀ β₀ _ => A + Y₀ z₀ * β₀) (fun z₀ β₀ _ =>
      (V.withTable g).inner + V.at g (List.ofFn z₀) * β₀) Y₁ (fun _ _ z₁ => V.at g (List.ofFn z₁))
      (fun z₀ β₀ _ => A + Y₀ z₀ * β₀ = (V.withTable g).inner + V.at g (List.ofFn z₀) * β₀) (fun _ _ _ h => h.1)
      (fun z₀ β₀ z₁ β₁ ⟨z₀', β₀', z₁', β₁', e, eq⟩ => ?_) _
      (hits_first_batch elements nodup n (fun _ => A) (fun _ => (V.withTable g).inner) Y₀
        (fun z₀ => V.at g (List.ofFn z₀)) (fun _ => True) _ (fun _ _ _ h => ⟨h, trivial⟩) 0 (L ^ n)
        (Nat.le_of_eq (hits.zero _ fun z _ h => off g hg h.1))
        (by unfold hits; simp [L, length_draws]))).trans (Nat.le_of_eq ?_)
    · obtain ⟨rfl, rfl, rfl, rfl⟩ := inj e
      rw [eq, sampled_two_inner]
    · simp only [L]; ring
  · obtain ⟨h, h'⟩ := hh
    have mem : h ∈ H ∧ h' ∈ H := by simpa [Transfer.pairs] using hh'
    refine (hits.mono _ (b := fun s => ∃ z₀ β₀ z₁ β₁, s = pk z₀ β₀ z₁ β₁ ∧ (∃ i < V.size, h i ≠ h' i) ∧
      ((V.sampled (pk z₀ β₀ z₁ β₁)).withTable h).inner = ((V.sampled (pk z₀ β₀ z₁ β₁)).withTable h').inner)
      fun s e => e).trans ?_
    by_cases apart : ∃ i < V.size, h i ≠ h' i
    · have sz := hits_at_apart elements nodup n V hV h h' apart
      refine hits_last_batch elements nodup n _ (fun z₀ β₀ _ => (V.withTable h).inner + V.at h (List.ofFn z₀) * β₀)
        (fun z₀ β₀ _ => (V.withTable h').inner + V.at h' (List.ofFn z₀) * β₀) (fun _ _ z₁ => V.at h (List.ofFn z₁))
        (fun _ _ z₁ => V.at h' (List.ofFn z₁)) _ (fun _ _ _ k => k)
        (fun z₀ β₀ z₁ β₁ ⟨z₀', β₀', z₁', β₁', e, _, eq⟩ => ?_) _
        (hits_first_batch elements nodup n (fun _ => (V.withTable h).inner) (fun _ => (V.withTable h').inner)
          (fun z₀ => V.at h (List.ofFn z₀)) (fun z₀ => V.at h' (List.ofFn z₀))
          (fun z₁ => V.at h (List.ofFn z₁) = V.at h' (List.ofFn z₁)) _ (fun _ _ _ k => k) _ _
          ((hits.mono _ fun z hz => hz.2).trans sz) sz)
      obtain ⟨rfl, rfl, rfl, rfl⟩ := inj e
      rw [sampled_two_inner, sampled_two_inner] at eq
      exact eq
    · refine (Nat.le_of_eq (hits.zero _ fun s _ e => ?_)).trans (Nat.zero_le _)
      obtain ⟨_, _, _, _, _, ap, _⟩ := e
      exact apart ap

end Constructions.FlockTyped
