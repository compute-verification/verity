import security.Proofs.Transfer.LocalTests
import security.Proofs.Transfer.Robust
import security.Proofs.Transfer.DenseProducts

/-! Turn local properties of a declared table into a bound on the actual
    circuit. A column of the table can be a function of arbitrarily many
    coins. Only the number needed to force a test enters the probability. -/
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program Classical

variable {W I J R V G : Type} {X : W → I → Bool} {C : CircuitDescription BitOp}
  {feed : C.Gate → I} {n Δ k r d e : Nat} {coins : List (V → Bool)}

/-- Each report cell contains one bit per slot in R. The test coins are
    grouped into tiles. Dropping a tile costs at most Δ cells. -/
theorem probed_groups (draw : (V → Bool) → W)
    (js : List J) (nd : js.Nodup)
    (pin : J × R → C.Gate) (T : (V → Bool) → J × R → Bool)
    (group : V → G) (tile : J → G) (incident : G → List J)
    (degree : ∀ v, (incident v).length ≤ Δ) (covers : ∀ j, j ∈ incident (tile j))
    (primary : ∀ p, (∃ b, ∀ z, X (draw z) p = b) ∨
      ∃ (v : V) (f : Bool → Bool), ∀ z, X (draw z) p = f (z v))
    (different : ∀ i j a b, (i,a) ≠ (j,b) → LocalTest group [tile i,tile j] k
      (fun z => T z (i,a) ≠ T z (j,b)))
    (constant : ∀ i a b, LocalTest group [tile i] k (fun z => T z (i,a) ≠ b))
    (single : ∀ i a v (f : Bool → Bool), LocalTest group [tile i,group v] k
      (fun z => T z (i,a) ≠ f (z v)))
    (vs : List V) (full : ∀ v, v ∈ vs) (u : Uniform coins)
    (wrong : (V → Bool) → J → Bool)
    (ok : ∀ z i, wrong z i ≠ true → ∀ a, trace C feed X (draw z) (pin (i,a)) = T z (i,a))
    (high : ((2^k-1)*r)^(d+1) * coins.length < (2^k*(r-1))^(d+1) *
      hits coins (fun z => js.countP (wrong z) ≤ e))
    (retain : n + 2*d*Δ + 2*r*e ≤ js.length) :
    ∃ keep : List J, keep.Nodup ∧ n ≤ keep.length ∧
      (∀ i ∈ keep, ∀ j ∈ keep, ∀ a b, (∀ z, trace C feed X (draw z) (pin (i,a)) =
        trace C feed X (draw z) (pin (j,b))) → (i,a) = (j,b)) ∧
      (∀ i ∈ keep, ∀ a p (f : Bool → Bool),
        ¬∀ z, trace C feed X (draw z) (pin (i,a)) = f (X (draw z) p)) ∧
      ∀ i ∈ keep, ∀ j ∈ keep, ∀ a b (P : Bool → Bool → Prop),
        LocalTest group [tile i,tile j] k (fun z => P (T z (i,a)) (T z (j,b))) →
        ∃ z, P (trace C feed X (draw z) (pin (i,a))) (trace C feed X (draw z) (pin (j,b))) := by
  obtain ⟨tiles,F,small,few,fixed,positive,probe⟩ :=
    LocalTest.frequent (k := k) (d := d) (r := r) vs full u group 2 high
  obtain ⟨good,hg,_,count,rate⟩ := reliable js nd wrong few (2*r) positive
  obtain ⟨keep,hk,sub,bound,away⟩ := Parents.remove_incident good hg tiles incident degree
  have enough : n ≤ keep.length := by
    have := Nat.mul_le_mul_right Δ small
    omega
  have free i (hi : i ∈ keep) : tile i ∉ tiles := fun h => away i hi _ h (covers _)
  have find i (hi : i ∈ keep) j (hj : j ∈ keep) (l : List G) (len : l.length ≤ 2)
      (safe : ∀ v ∈ l, v ∉ tiles) (P) (test : LocalTest group l k P) :
      ∃ z, F z ∧ P z ∧ (∀ a, trace C feed X (draw z) (pin (i,a)) = T z (i,a)) ∧
        ∀ a, trace C feed X (draw z) (pin (j,a)) = T z (j,a) := by
    obtain ⟨z,hz,hp,clean⟩ := clean_test (k := 2) (rate := r) wrong [i,j] rfl
      (by decide) (by simp only [List.forall_mem_cons]
                      exact ⟨rate _ (sub hi),rate _ (sub hj),by simp⟩) P (probe l len safe P test)
    exact ⟨z,hz,hp,ok _ _ (clean _ (by simp)),ok _ _ (clean _ (by simp))⟩
  have diff i (hi : i ∈ keep) j (hj : j ∈ keep) a b (eq : ∀ z,
      trace C feed X (draw z) (pin (i,a)) = trace C feed X (draw z) (pin (j,b))) : (i,a) = (j,b) := by
    apply byContradiction
    intro ne
    obtain ⟨z,_,unequal,u,v⟩ := find i hi j hj _ (by simp)
      (by simp [free i hi,free j hj]) _ (different i j a b ne)
    exact unequal ((u a).symm.trans ((eq _).trans (v b)))
  have fresh i (hi : i ∈ keep) a p (m : Bool → Bool)
      (eq : ∀ z, trace C feed X (draw z) (pin (i,a)) = m (X (draw z) p)) :
      False := by
    have const (b : Bool) (same : ∀ z, F z → m (X (draw z) p) = b) : False := by
      obtain ⟨z,hz,unequal,u,_⟩ := find i hi i hi _ (by simp)
        (by simp [free i hi]) _ (constant i a b)
      exact unequal ((u a).symm.trans ((eq _).trans (same z hz)))
    rcases primary p with ⟨b,h⟩ | ⟨v,f,h⟩
    · exact const (m b) (fun z _ => congrArg m (h z))
    by_cases cut : group v ∈ tiles
    · obtain ⟨z,_,hz⟩ := List.countP_pos_iff.mp positive
      exact const (m (f (z v))) (fun w hw =>
        congrArg m ((h w).trans (congrArg f (fixed v cut w z hw (of_decide_eq_true hz)))))
    obtain ⟨z,_,unequal,u,_⟩ := find i hi i hi _ (by simp)
      (by simp [free i hi,cut]) _ (single i a v (m ∘ f))
    exact unequal ((u a).symm.trans ((eq _).trans (congrArg m (h z))))
  refine ⟨keep,hk,enough,diff,fresh,?_⟩
  intro i hi j hj a b P test
  obtain ⟨z,_,hp,u,v⟩ := find i hi j hj _ (by simp)
    (by simp [free i hi,free j hj]) _ test
  exact ⟨z,by rw [u,v]; exact hp⟩

end Verity.Transfer
