module

public import security.Proofs.Complexity.Trace
public import security.Proofs.Finite

/-! Supply required values to a receiver and recover every other result.
    Prices refer to a single decoder for the whole family E. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Complexity
variable {Op : Nat → Type} {W I J O : Type} {eval : ∀ {n}, Op n → Bits n → Bool}
    {E : W → Prop} {X : W → I → Bool} {Y : W → J → Bool} {Z : W → O → Bool}
    {g k : Nat}

/-- A required bit can come from a computed gate or an imported bit.
    Giving the whole tuple Y to the receiver saves at least one of those
    resources for each distinct required bit absent from the local wires.
    Even unobserved intermediate values can be included in Z. -/
theorem subtract (run : X ⟶[eval, E, g, k] Z)
    (positions : List J) (located : Matches E Z Y (fun _ => True) (· ∈ positions))
    (different : DistinctOn E Y positions)
    (novel : ∀ j ∈ positions, ¬∃ i, ∀ w, E w → X w i = Y w j) :
    ∃ u b, u ≤ g ∧ b ≤ k ∧ u + b + positions.length ≤ g + k ∧
      joint X Y ⟶[eval, E, u, b] Z := by
  classical
  obtain ⟨m,C,cap,feed,read,ok⟩ := run
  let τ := fun w => C.evaluate eval (joint X m w ∘ feed)
  have full : joint X m ⟶[eval, E, g] τ := ⟨C,cap,feed,id,fun _ _ => rfl⟩
  -- Remove exactly those message slots supplied by Y.
  let supplied := fun i => decide (∃ j, ∀ w, E w → m w i = Y w j)
  let lost := (List.finRange k).filter supplied
  let rest := (List.finRange k).filter fun i => decide ¬supplied i = true
  have split : k = lost.length + rest.length := by
    simpa only [List.length_finRange,List.countP_eq_length_filter] using
      List.length_eq_countP_add_countP (l := List.finRange k) supplied
  let msg := fun w => m w ∘ rest.get
  let base := joint X msg
  let both := joint base Y
  have keep (i : Fin k) (h : i ∉ lost) : ∃ j, ∀ w, E w → msg w j = m w i := by
    have mem : i ∈ rest := by simpa [lost,rest] using h
    obtain ⟨j,rfl⟩ := List.mem_iff_get.mp mem
    exact ⟨j,fun _ _ => rfl⟩
  have reuse (i : I ⊕ Fin k) (h : i ∉ lost.map (Sum.inr : Fin k → I ⊕ Fin k)) :
      ∃ a, ∀ w, E w → base w a = joint X m w i := by
    cases i with
    | inl a => exact ⟨.inl a,fun _ _ => rfl⟩
    | inr i =>
      obtain ⟨j,e⟩ := keep i (fun mem => h (List.mem_map_of_mem mem))
      exact ⟨.inr j,e⟩
  have replace (i : I ⊕ Fin k) : ∃ a, ∀ w, E w → both w a = joint X m w i := by
    by_cases h : i ∈ lost.map (Sum.inr : Fin k → I ⊕ Fin k)
    · obtain ⟨i,hi,rfl⟩ := List.mem_map.mp h
      obtain ⟨j,e⟩ := of_decide_eq_true (List.mem_filter.mp hi).2
      exact ⟨.inr j,fun w hw => (e w hw).symm⟩
    · obtain ⟨a,e⟩ := reuse i h
      exact ⟨.inl a,e⟩
  have before := missing_le C E base τ eval full _ reuse
  rw [List.length_map] at before
  have save := across_inputs C E base τ Y E (fun _ => id) positions (by
      intro j hj
      obtain ⟨i,_,e⟩ := located j hj
      exact ⟨read i,trivial,fun w hw => (congrFun (ok w hw) i).trans (e w hw)⟩)
    (by
      rintro j hj ⟨a|i,e⟩
      · exact novel j hj ⟨a,e⟩
      · have ne := of_decide_eq_true (List.mem_filter.mp (rest.get_mem i)).2
        exact ne (decide_eq_true (show ∃ a, ∀ w, E w → m w (rest.get i) = Y w a from ⟨j,e⟩)))
    different
  let u := (missing C E both τ).length
  have small : u ≤ g := by
    simpa only [List.length_nil,Nat.add_zero] using
      missing_le C E both τ eval full [] (fun i _ => replace i)
  change u + positions.length ≤ _ at save
  refine ⟨u,rest.length,small,by omega,by omega,msg,?_⟩
  have valid := fun w (_ : E w) => C.evaluate_correct eval (joint X m w ∘ feed)
  have replay : both ⟶[eval, E, u] τ := by
    apply (trace_iff C E both τ (fun i => (replace (feed i)).choose) eval valid ?_).mpr
    · exact Nat.le_refl _
    intro i hi
    obtain ⟨j,h⟩ := replace (feed i)
    exact ⟨j,fun w hw => (h w hw).trans (C.evaluate_input eval (joint X m w ∘ feed) i hi).symm⟩
  obtain ⟨D,cost,f,r,eq⟩ := replay
  let route : (I ⊕ Fin rest.length) ⊕ J → (I ⊕ J) ⊕ Fin rest.length :=
    Sum.elim (Sum.elim (Sum.inl ∘ Sum.inl) Sum.inr) (Sum.inl ∘ Sum.inr)
  refine ⟨D,cost,route ∘ f,r ∘ read,?_⟩
  intro w hw
  have swap : joint (joint X Y) msg w ∘ route = both w := by
    funext i
    rcases i with (i|i)|i <;> rfl
  change (D.evaluate eval ((joint (joint X Y) msg w ∘ route) ∘ f) ∘ r) ∘ read = Z w
  rw [swap,eq w hw]
  exact ok w hw

/-- Counting only the required bits recovers the usual width bound. -/
theorem distinct (positions : List J) (different : DistinctOn E Y positions)
    (novel : ∀ j ∈ positions, ¬∃ i, ∀ w, E w → X w i = Y w j)
    (run : X ⟶[eval, E, g, k] Y) : positions.length ≤ g + k := by
  obtain ⟨_,_,_,_,cost,_⟩ := subtract run positions
    (fun j _ => ⟨j,trivial,fun _ _ => rfl⟩) different novel
  omega

/-- A fixed circuit cannot introduce additional choices. Count the input
    and the entire message, even if the message depends on the secret. -/
theorem capacity {m : Nat} (run : X ⟶[eval, E, g, k] Z)
    (inputs : Accounting.possibilities E X m) :
    Accounting.possibilities E Z (m * 2^k) := by
  obtain ⟨msg,C,_,feed,read,ok⟩ := run
  apply (inputs.pair (Accounting.bits E msg)).map
    (fun p => C.evaluate eval (Sum.elim p.1 p.2 ∘ feed) ∘ read)
  exact fun w hw => (ok w hw).symm

/-- Even with unlimited postprocessing, the observation has at most this
    many possible values. The bound on X and Y is joint, so dependence
    between them can help. Count only the bits that can remain. -/
theorem residual {m : Nat} (run : X ⟶[eval, E, g, k] Z)
    (positions : List J) (located : Matches E Z Y (fun _ => True) (· ∈ positions))
    (different : DistinctOn E Y positions)
    (novel : ∀ j ∈ positions, ¬∃ i, ∀ w, E w → X w i = Y w j)
    (inputs : Accounting.possibilities E (joint X Y) m) :
    Accounting.possibilities E Z (m * 2^(min k (g+k-positions.length))) := by
  obtain ⟨u,b,_,_,_,rest⟩ := subtract run positions located different novel
  exact capacity (relax eval E rest (Nat.le_refl u) (by omega)) inputs

end Verity.Complexity
