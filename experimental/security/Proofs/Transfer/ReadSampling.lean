module

public import security.Definitions.Reads
public import security.Proofs.Transfer.Sampling

/-! Distinct-slot sampling and its consequence for any storage–work bound.
    The local checks and their error are premises. No gate model is needed
    to establish the sampling error. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.Reads
open SPOT Security

variable {q k t n err scale : Nat}

/-- With fewer than k correct slots in a pool of q, t uniform draws with
    replacement miss every error with probability at most ((k-1)/q)^t. -/
theorem coverage (pos : 0 < k) (enough : k ≤ q) (samples : 0 < t) :
    Coverage (allChildren (fun _ : Fin q => 1)) (draws (List.finRange q) t) [()]
      (fun M => (List.finRange q).countP (fun i => !(M i)) < k) ⟨(k-1)^t,q^t⟩ := by
  apply replacement _ _ (by simpa using Nat.lt_of_lt_of_le pos enough)
  · exact decide_eq_true (Nat.pow_lt_pow_left (by omega) (Nat.ne_of_gt samples))
  intro M h
  have eq := List.length_eq_countP_add_countP M (l := List.finRange q)
  simp only [List.length_finRange] at eq ⊢
  have diff : (fun i => decide (¬M i = true)) = (fun i => !(M i)) := by funext i; simp
  rw [diff] at eq
  rw [Nat.mul_comm (q^t)]
  exact Nat.mul_le_mul_right _ (Nat.pow_le_pow_left (by omega) _)

/-- The pool may depend on the entire transcript before sampling. A sampled
    occurrence must establish a correct receipt for its slot. Repeated
    occurrences of the same slot cannot occupy multiple pool positions. -/
theorem sampledSlots {W : Type} {ws : List W} (right : W → Fin n → Bool)
    (pool : W → Fin q → Fin n) (unique : ∀ x, Function.Injective (pool x))
    (pos : 0 < k) (enough : k ≤ q) (samples : 0 < t)
    {accept : W → List (Fin q) × Unit → Prop}
    (exception : W → List (Fin q) × Unit → Prop)
    (checked : ∀ x z, accept x z → ¬exception x z → ∀ i ∈ z.1, right x (pool x i) = true)
    (error : let zs := pairs (draws (List.finRange q) t) [()]
             scale * hits (pairs ws zs) (fun p => exception p.1 p.2) ≤ err * (pairs ws zs).length) :
    AcceptedOutside ws (pairs (draws (List.finRange q) t) [()]) accept (fun _ => id)
      (fun _ x => k ≤ (List.finRange n).countP (right x))
      ((k-1)^t * scale + err * q^t) (q^t * scale) := by
  let M (x : W) (i : Fin q) := !(right x (pool x i))
  let bad (x : W) (_ : List (Fin q)) (i : Fin q) (_ : Fin 1) := M x i = true
  have outside := sampled (ws := ws) (accept := accept) (coverage pos enough samples)
    M bad (fun _ _ _ _ _ h => ⟨0,h⟩) exception (fun x z ok valid =>
      selected_all.mpr (fun i hi _ => by simp [bad,M,checked x z ok valid i hi])) error
  refine Nat.le_trans (Nat.mul_le_mul_left _ (hits.mono _ ?_)) outside
  rintro ⟨x,z⟩ ⟨ok,few⟩
  refine ⟨ok,fun h => h ?_⟩
  have sub : ((List.finRange q).map (pool x)).filter (right x) ⊆
      (List.finRange n).filter (right x) :=
    fun i hi => List.mem_filter.mpr ⟨List.mem_finRange i,(List.mem_filter.mp hi).2⟩
  have nd : ((List.finRange q).map (pool x)).Nodup :=
    (List.nodup_finRange q).map (pool x) (fun _ _ ne h => ne (unique x h))
  have le := List.Nodup.length_le_of_subset (nd.filter (right x)) sub
  rw [← List.countP_eq_length_filter,← List.countP_eq_length_filter,List.countP_map] at le
  simpa [M,Function.comp_def] using Nat.lt_of_le_of_lt le (Nat.lt_of_not_ge few)

/-- A circuit below L gates can pass with probability at most the sum
    of the complexity error and the audit error. The audit can use any
    design proving the same distinct-slot guarantee. -/
theorem WorkBound.acceptance {H S Y I J R : Type} {m d b L w num den : Nat}
    {Op : Nat → Type} {eval : ∀ {p}, Op p → Bits p → Bool} [DecidableEq Y]
    {ws : List (H × (Fin m → S))} {X : H × (Fin m → S) → I → Bool}
    {name : Fin n → Bits d} {pack : (Fin m → Y) → J → Bool}
    {policy : (H × (Fin m → S) → Fin m → Fin n) → Prop}
    {f : H × (Fin m → S) → Fin m → Fin n → Y}
    (bound : WorkBound eval ws X name pack policy f b k L num den)
    {a : H × (Fin m → S) → Fin m → Fin n} {sent : H × (Fin m → S) → Fin m → Y}
    (allowed : policy a) (live : Live (fun _ => True) a) (time : Timely sent) (small : w < L)
    (run : Complexity.Prepared eval (fun _ => True) Prod.fst X (outputs name a (pack ∘ sent)) w b)
    {hs : List R} {accept : H × (Fin m → S) → R → Prop}
    (audit : AcceptedOutside ws hs accept (fun _ => id)
      (fun _ x => k ≤ (List.finRange n).countP (covered (f x) (a x) (sent x))) err scale) :
    (den * scale) * hits (pairs ws hs) (fun p => accept p.1 p.2) ≤
      (num * scale + err * den) * (pairs ws hs).length := by
  have limit := bound a sent w allowed live time small run
  have main := lift_bound (win := fun _ _ => True) (num := num) (den := den)
    ⟨id,fun _ _ => rfl⟩ audit (fun _ => by simpa only [and_true] using limit)
  simpa only [and_true] using main

end Verity.Transfer.Reads
