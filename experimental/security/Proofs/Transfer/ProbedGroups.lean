module

public import security.Proofs.Transfer.LocalTests
public import security.Proofs.Transfer.Robust
public import security.Proofs.Transfer.DenseProducts

/-! Turn local properties of a declared table into a bound on the actual
    circuit. A column of the table can be a function of arbitrarily many
    coins. Only the number needed to force a test enters the probability. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program Classical

variable {W I J R V : Type} {X : W → I → Bool} {C : CircuitDescription BitOp}
  {feed : C.Gate → I} {n u maxDegree k r d e : Nat} {coins : List (V → Bool)}

/-- Partition the coins into groups. A cell reads at most u groups.
    Each group affects at most maxDegree cells. A cell may read an arbitrary
    number of bits from each group. -/
def Locality (T : (V → Bool) → J × R → Bool) (u maxDegree : Nat) :=
  0 < u ∧ ∃ (G : Type) (group : V → G) (scope : J → List G) (incident : G → List J),
    (∀ i, (scope i).length ≤ u) ∧ (∀ v, (incident v).length ≤ maxDegree) ∧
    (∀ i v, v ∈ scope i → i ∈ incident v) ∧
    ∀ i a z w, (∀ v, group v ∈ scope i → z v = w v) → T z (i,a) = T w (i,a)

/-- On a sufficiently large family of answers with few erroneous cells,
    recover distinct actual gates with the declared pairwise properties. -/
theorem probed_groups (draw : (V → Bool) → W)
    (js : List J) (nd : js.Nodup)
    (pin : J × R → C.Gate) (T : (V → Bool) → J × R → Bool)
    (locality : Locality T u maxDegree)
    (primary : ∀ p, (∃ b, ∀ z, X (draw z) p = b) ∨
      ∃ (v : V) (f : Bool → Bool), ∀ z, X (draw z) p = f (z v))
    (different : ∀ i j a b, (i,a) ≠ (j,b) → Forceable k
      (fun z => T z (i,a) ≠ T z (j,b)))
    (constant : ∀ i a b, Forceable k (fun z => T z (i,a) ≠ b))
    (single : ∀ i a v (f : Bool → Bool), Forceable k
      (fun z => T z (i,a) ≠ f (z v)))
    (vs : List V) (full : ∀ v, v ∈ vs) (coinsUniform : Uniform coins)
    (wrong : (V → Bool) → J → Bool)
    (ok : ∀ z i, wrong z i ≠ true → ∀ a, trace C feed X (draw z) (pin (i,a)) = T z (i,a))
    (high : ((2^k-1)*r)^(d+1) * coins.length < (2^k*(r-1))^(d+1) *
      hits coins (fun z => js.countP (wrong z) ≤ e))
    (retain : n + 2*u*d*maxDegree + 2*r*e ≤ js.length) :
    ∃ keep : List J, keep.Nodup ∧ n ≤ keep.length ∧
      (∀ i ∈ keep, ∀ j ∈ keep, ∀ a b, (∀ z, trace C feed X (draw z) (pin (i,a)) =
        trace C feed X (draw z) (pin (j,b))) → (i,a) = (j,b)) ∧
      (∀ i ∈ keep, ∀ a p (f : Bool → Bool),
        ¬∀ z, trace C feed X (draw z) (pin (i,a)) = f (X (draw z) p)) ∧
      ∀ i ∈ keep, ∀ j ∈ keep, ∀ a b (P : Bool → Bool → Prop),
        Forceable k (fun z => P (T z (i,a)) (T z (j,b))) →
        ∃ z, P (trace C feed X (draw z) (pin (i,a))) (trace C feed X (draw z) (pin (j,b))) := by
  obtain ⟨pos,G,group,scope,incident,width,degree,covers,reads⟩ := locality
  obtain ⟨tiles,F,small,few,fixed,positive,probe⟩ :=
    LocalTest.frequent (k := k) (d := d) (r := r) vs full coinsUniform group (2*u) high
  obtain ⟨good,hg,_,count,rate⟩ := reliable js nd wrong few (2*r) positive
  obtain ⟨keep,hk,sub,bound,away⟩ := Parents.remove_incident good hg tiles incident degree
  have enough : n ≤ keep.length := by
    have := Nat.mul_le_mul_right maxDegree small
    omega
  have free i (hi : i ∈ keep) v (hv : v ∈ scope i) : v ∉ tiles :=
    fun h => away i hi _ h (covers i v hv)
  have find i (hi : i ∈ keep) j (hj : j ∈ keep) (l : List G) (len : l.length ≤ 2*u)
      (safe : ∀ v ∈ l, v ∉ tiles) (P) (test : LocalTest group l k P) :
      ∃ z, F z ∧ P z ∧ (∀ a, trace C feed X (draw z) (pin (i,a)) = T z (i,a)) ∧
        ∀ a, trace C feed X (draw z) (pin (j,a)) = T z (j,a) := by
    obtain ⟨z,hz,hp,clean⟩ := clean_test (k := 2) (rate := r) wrong [i,j] rfl
      (by decide) (by simp only [List.forall_mem_cons]
                      exact ⟨rate _ (sub hi),rate _ (sub hj),by simp⟩) P (probe l len safe P test)
    exact ⟨z,hz,hp,ok _ _ (clean _ (by simp)),ok _ _ (clean _ (by simp))⟩
  have pair i (hi : i ∈ keep) j (hj : j ∈ keep) a b (P : Bool → Bool → Prop)
      (test : Forceable k (fun z => P (T z (i,a)) (T z (j,b)))) :
      ∃ z, P (trace C feed X (draw z) (pin (i,a))) (trace C feed X (draw z) (pin (j,b))) := by
    have small : (scope i ++ scope j).length ≤ 2*u :=
      by rw [List.length_append,Nat.two_mul]; exact Nat.add_le_add (width i) (width j)
    have yes : LocalTest group (scope i ++ scope j) k (fun z => P (T z (i,a)) (T z (j,b))) := by
      refine ⟨?_,test⟩
      intro z w eq
      dsimp only
      rw [reads i a z w (fun v hv => eq v (List.mem_append_left _ hv)),
        reads j b z w (fun v hv => eq v (List.mem_append_right _ hv))]
      exact id
    obtain ⟨z,_,hp,left,right⟩ := find i hi j hj _ small (fun v h =>
      (List.mem_append.mp h).elim (free i hi v) (free j hj v)) _ yes
    exact ⟨z,by rw [left,right]; exact hp⟩
  have diff i (hi : i ∈ keep) j (hj : j ∈ keep) a b (eq : ∀ z,
      trace C feed X (draw z) (pin (i,a)) = trace C feed X (draw z) (pin (j,b))) : (i,a) = (j,b) := by
    apply byContradiction
    intro ne
    obtain ⟨z,h⟩ := pair i hi j hj a b Ne (different i j a b ne)
    exact h (eq z)
  have fresh i (hi : i ∈ keep) a p (m : Bool → Bool)
      (eq : ∀ z, trace C feed X (draw z) (pin (i,a)) = m (X (draw z) p)) :
      False := by
    have const (b : Bool) (same : ∀ z, F z → m (X (draw z) p) = b) : False := by
      have test : LocalTest group (scope i) k (fun z => T z (i,a) ≠ b) :=
        ⟨fun z w e => by dsimp only; rw [reads i a z w e]; exact id,constant i a b⟩
      obtain ⟨z,hz,unequal,g,_⟩ := find i hi i hi _ (by have := width i; omega)
        (free i hi) _ test
      exact unequal ((g a).symm.trans ((eq _).trans (same z hz)))
    rcases primary p with ⟨b,h⟩ | ⟨v,f,h⟩
    · exact const (m b) (fun z _ => congrArg m (h z))
    by_cases cut : group v ∈ tiles
    · obtain ⟨z,_,hz⟩ := List.countP_pos_iff.mp positive
      exact const (m (f (z v))) (fun w hw =>
        congrArg m ((h w).trans (congrArg f (fixed v cut w z hw (of_decide_eq_true hz)))))
    have test : LocalTest group (group v :: scope i) k
        (fun z => T z (i,a) ≠ m (f (z v))) := by
      refine ⟨?_,single i a v (m ∘ f)⟩
      intro z w e
      dsimp only
      rw [reads i a z w (fun p hp => e p (List.mem_cons_of_mem _ hp)),e v (by simp)]
      exact id
    obtain ⟨z,_,unequal,g,_⟩ := find i hi i hi _ (by rw [List.length_cons]; have := width i; omega)
      (by rw [List.forall_mem_cons]; exact ⟨cut,free _ hi⟩) _ test
    exact unequal ((g a).symm.trans ((eq _).trans (congrArg m (h z))))
  exact ⟨keep,hk,enough,diff,fresh,pair⟩

end Verity.Transfer
