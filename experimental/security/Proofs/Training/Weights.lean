import security.Proofs.Training.Reconstruction

/-! Weights-only Φ₃. Price a subset by its multiply-accumulate (MAC)
    gates. Give the decoder a single budget for all the selected operands.
    A particular algorithm must justify its identification of MACs and
    weights. No circuit search or MAC recognition is implicit here. -/
set_option autoImplicit false
namespace Verity.Learning
open CircuitDescription
variable {Op : Nat → Type} {W I : Type} {C : CircuitDescription Op}

/-- The study fixes the MACs ahead of the optimization. A gate is charged
    at most once. Different uses of a weight can read the same gate. -/
structure MACs (C : CircuitDescription Op) where
  count : Nat
  width : Nat
  positive : 0 < width
  cost : Fin count → List C.Gate
  weight : Fin count → Fin width → C.Gate
  nonempty : 0 < ((List.finRange count).flatMap cost).length
  once : ((List.finRange count).flatMap cost).Nodup
  operations : ((List.finRange count).flatMap cost) ⊆ C.computedGates
  used : ∀ i b, ∃ g ∈ cost i, weight i b ∈ C.sources g

namespace MACs
variable (m : MACs C)
abbrev Use := Fin m.count
def mass (A : List m.Use) := (A.flatMap m.cost).length
def total := m.mass (List.finRange m.count)

theorem total_le : m.total ≤ C.computedGates.length :=
  m.once.length_le_of_subset m.operations

abbrev Positions (A : List m.Use) := {i // i ∈ A} × Fin m.width

/-- Same weight used twice? Its two output positions may fan out from one gate. -/
def weights (τ : W → C.Trace) (A : List m.Use) (w : W) (p : m.Positions A) : Bool :=
  τ w (m.weight p.1.val p.2)

/-- The sublevel set Φ₃(C; gates, p/q) ≤ bits. Using a witness avoids
    minimization over circuits. The same whole MACs are chosen on all inputs. -/
def phi3 (eval : ∀ {a}, Op a → Bits a → Bool) (free : W → I → Bool)
    (τ : W → C.Trace) (p q gates bits : Nat) : Prop :=
  0 < p ∧ p ≤ q ∧ ∃ A : List m.Use, A.Nodup ∧ p * m.total ≤ q * m.mass A ∧
    (withConstants free ⟶[eval, (fun _ => True), gates, bits] m.weights τ A)

/-- A decoder may leave at most h gates of MAC work uncovered. Adding
    trivially recoverable uses cannot increase this allowance. -/
def coversExcept (eval : ∀ {a}, Op a → Bits a → Bool) (free : W → I → Bool)
    (τ : W → C.Trace) (h gates bits : Nat) : Prop :=
  ∃ A : List m.Use, A.Nodup ∧ m.total ≤ m.mass A + h ∧
    (withConstants free ⟶[eval, (fun _ => True), gates, bits] m.weights τ A)

/-- Above the allowance this is exactly Φ₃ with a candidate-specific
    numerator. Below it the empty selection is allowed by coversExcept. -/
theorem coversExcept_iff (eval : ∀ {a}, Op a → Bits a → Bool) (free : W → I → Bool)
    (τ : W → C.Trace) {h gates bits : Nat} (small : h < m.total) :
    m.coversExcept eval free τ h gates bits ↔
      m.phi3 eval free τ (m.total - h) m.total gates bits := by
  have pos : 0 < m.total := by omega
  constructor
  · rintro ⟨A,once,cover,decoder⟩
    refine ⟨by omega, Nat.sub_le _ _, A, once, ?_, decoder⟩
    rw [Nat.mul_comm (m.total - h)]
    exact Nat.mul_le_mul_left _ (by omega)
  · rintro ⟨_,_,A,once,cover,decoder⟩
    rw [Nat.mul_comm (m.total - h)] at cover
    have enough := Nat.le_of_mul_le_mul_left cover pos
    exact ⟨A,once,by omega,decoder⟩

variable {n c k t p q : Nat}
  (eval : ∀ {a}, Op a → Bits a → Bool) (free : W → I → Bool)
  (τ : W → C.Trace) (D : CircuitDescription Op) (values : W → D.Trace)
  (reg : D.Gate → Bool) (group : D.Gate → Fin n)

/-- The correspondence needed for this particular structural test.
    Each selected weight bit matches one declared position throughout
    the task family. No claim about the rest of the actual wiring. -/
def matched (A : List m.Use) (js : List (Fin n)) : Prop :=
  ∀ i : m.Positions A, ∃ g, (∃ j ∈ js, D.touches group j g) ∧
    ∀ w, values w g = m.weights τ A w i

/-- A common set of correct blocks is sufficient. Errors in other blocks
    can change the incoming bits. Those bits are already charged. -/
theorem from_blocks
    (policy : D.policy reg group c k = true)
    (fixed : ∀ g, D.computed g = false → reg g = true → ∃ i, ∀ w, free w i = values w g)
    (A : List m.Use) (once : A.Nodup) (fraction : 0 < p) (large : p * m.total ≤ q * m.mass A)
    (valid : p ≤ q) (js : List (Fin n)) (budget : js.length ≤ t)
    (correct : ∀ j ∈ js, ∀ g ∈ D.groupGates group j, ∀ w, D.correctAt eval (values w) g)
    (link : m.matched τ D values group A js) :
    m.phi3 eval free τ p q (t*c) (t*k) := by
  refine ⟨fraction,valid,A,once,large,?_⟩
  let read := fun i => (link i).choose
  have exactValues : (fun w => values w ∘ read) = m.weights τ A :=
    funext fun w => funext fun i => (link i).choose_spec.2 w
  rw [← exactValues]
  exact D.reconstruct_blocks eval reg group free values policy fixed js budget correct read
    (fun i => (link i).choose_spec.1)

/-- Split the covered work into batches. If all were too small then
    even their sum would be too small. Mass counts gates, not MACs. -/
private theorem large_batch (batches : List (List m.Use)) (someBatch : batches ≠ [])
    (enough : batches.length * (p * m.total) ≤ q * m.mass batches.flatten) :
    ∃ A ∈ batches, p * m.total ≤ q * m.mass A := by
  apply Classical.byContradiction
  intro none
  apply Nat.not_lt_of_ge enough
  clear enough
  induction batches with
  | nil => contradiction
  | cons a rest ih =>
    have small : q * m.mass a < p * m.total :=
      Nat.lt_of_not_ge fun h => none ⟨a,List.mem_cons_self,h⟩
    have tail : q * m.mass rest.flatten ≤ rest.length * (p * m.total) := by
      by_cases r : rest = []
      · simp [r,mass]
      exact Nat.le_of_lt (ih r (fun ⟨i,hi,h⟩ => none ⟨i,List.mem_cons_of_mem _ hi,h⟩))
    have add : m.mass (a :: rest).flatten = m.mass a + m.mass rest.flatten := by
      simp [mass]
    rw [add,Nat.mul_add,List.length_cons,Nat.succ_mul,Nat.add_comm _ (p*m.total)]
    exact Nat.add_lt_add_of_lt_of_le small tail

/-- A sufficient interface between the two circuits. The number of
    uncovered MAC gates is bounded independently of any learning task.
    The same declaration, trace and choice of batches work throughout.
    The count of incorrect blocks alone cannot supply this relation. -/
def blockCover (c k t r loss : Nat) : Prop :=
  ∃ (n : Nat) (D : CircuitDescription Op) (values : W → D.Trace)
    (reg : D.Gate → Bool) (group : D.Gate → Fin n) (batches : List (List m.Use)),
    D.policy reg group c k = true ∧
    (∀ g, D.computed g = false → reg g = true → ∃ i, ∀ w, free w i = values w g) ∧
    batches ≠ [] ∧ batches.length ≤ r ∧ batches.flatten.Nodup ∧
    m.total ≤ m.mass batches.flatten + loss ∧
    ∀ A ∈ batches, ∃ js : List (Fin n), js.length ≤ t ∧
      (∀ j ∈ js, ∀ g ∈ D.groupGates group j, ∀ w, D.correctAt eval (values w) g) ∧
      m.matched τ D values group A js

/-- With at most r batches, one covers at least (L−loss)/r MAC gates. -/
theorem covered {r loss : Nat} (cover : m.blockCover eval free τ c k t r loss)
    (pos : 0 < p) (valid : p ≤ q)
    (share : r * (p * m.total) ≤ q * (m.total - loss)) :
    m.phi3 eval free τ p q (t*c) (t*k) := by
  obtain ⟨n,D,values,reg,group,batches,policy,fixed,ne,number,once,coverage,links⟩ := cover
  have enough := Nat.le_trans (Nat.mul_le_mul_right (p * m.total) number) share
  obtain ⟨A,mem,large⟩ := m.large_batch batches ne
    (Nat.le_trans enough (Nat.mul_le_mul_left q (by omega)))
  obtain ⟨js,count,ok,link⟩ := links A mem
  exact m.from_blocks eval free τ D values reg group policy fixed A
    (once.sublist (List.sublist_flatten_of_mem mem)) pos large valid js count ok link

end MACs
end Verity.Learning
