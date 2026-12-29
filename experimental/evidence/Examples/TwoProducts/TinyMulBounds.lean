import evidence.Examples.TwoProducts.TinyMul

/-! Fix the public inputs, the prover's other randomness, and the output wires.
    Each challenge occurs once. The bounds count successes before conditioning. -/
set_option autoImplicit false
namespace Verity.Example.TinyMul
open Complexity

variable {G : Type} {Op : Nat → Type} {eval : ∀ {n}, Op n → Bits n → Bool} {g k : Nat}

def four : List Pair := [(false,false), (false,true), (true,false), (true,true)]

/-- One raw product. Above 3/4, the saving holds on the entire experiment. -/
theorem one (x : Pair) {τ : Pair → G → Bool} (wire : G)
    (run : inputs ⟶[eval, allChallenges, g, k] τ) :
    four.countP (fun c => check x c (τ c wire)) ≤ 3 ∨
    ∃ u b, u ≤ g ∧ b ≤ k ∧ u + b + 1 ≤ g + k ∧
      joint inputs (target x) ⟶[eval, allChallenges, u, b] τ := by
  let ok := fun c => check x c (τ c wire)
  by_cases low : four.countP ok ≤ 3
  · exact .inl low
  have all : four.countP ok = four.length := by
    have cap := List.countP_le_length (p := ok) (l := four)
    have size : four.length = 4 := rfl
    omega
  have covers : ∀ c, c ∈ four := by simp only [Prod.forall]; decide
  exact .inr (saving (correspondence wire (fun c => List.countP_eq_length.mp all c (covers c))) run)

/-- The strict threshold matters. A constant zero wire succeeds three times. -/
theorem zero : ∀ x : Pair, four.countP (fun c => check x c false) = 3 := by
  simp only [Prod.forall]
  decide

namespace Shared
abbrev Triple := Bool × Bool × Bool
def eight : List Triple := (four.map (Prod.mk false)) ++ (four.map (Prod.mk true))

/-- The left factor is shared. Each right factor gets its own challenge bit. -/
def products (x c : Triple) (j : Bool) : Bool :=
  let (a,b,d) := x
  let (s,t,u) := c
  let left := a ^^ s
  left && (if j then d ^^ u else b ^^ t)

def available (c : Triple) : Bits 5 := #v[false,true,c.1,c.2.1,c.2.2].get

private theorem separation : ∀ x : Triple,
    eight.countP (fun c => products x c false == products x c true) = 6 ∧
    ∀ j i, eight.countP (fun c => available c i == products x c j) ≤ 6 := by
  simp only [Prod.forall]
  decide

/-- Sending the first bit twice passes exactly six challenges. -/
theorem repeated (x : Triple) :
    eight.countP (fun c => products x c false == products x c true) = 6 :=
  (separation x).1

private theorem disagree {E : Triple → Prop} (many : 6 < hits eight E)
    (f h : Triple → Bool) (cap : eight.countP (fun c => f c == h c) ≤ 6) :
    ∃ c, E c ∧ f c ≠ h c := by
  apply Classical.byContradiction
  intro no
  have same : ∀ c, E c → f c = h c := by
    intro c hc
    exact Classical.byContradiction (fun ne => no ⟨c,hc,ne⟩)
  have le := hits.mono eight same
  rw [hits.count eight (fun c => f c == h c) (fun _ => beq_iff_eq.symm)] at le
  exact Nat.not_lt.mpr (Nat.le_trans le cap) many

variable {x : Triple} {τ : Triple → G → Bool} {E : Triple → Prop}

/-- Use this for a direct response, or for a pair of actual query inputs
    once the protocol has established their values on E. -/
theorem correspondence (wire : Bool → G)
    (ok : ∀ c, E c → ∀ j, τ c (wire j) = products x c j) :
    Matches E τ (products x) (fun _ => True) (· ∈ [false, true]) :=
  fun j _ => ⟨wire j, trivial, fun c hc => ok c hc j⟩

/-- Above 6/8, both savings hold jointly on E. E can omit one challenge. -/
theorem two (located : Matches E τ (products x) (fun _ => True) (· ∈ [false, true]))
    (run : available ⟶[eval, E, g, k] τ) :
    hits eight E ≤ 6 ∨
    ∃ u b, u ≤ g ∧ b ≤ k ∧ u + b + 2 ≤ g + k ∧
      joint available (products x) ⟶[eval, E, u, b] τ := by
  by_cases low : hits eight E ≤ 6
  · exact .inl low
  have many : 6 < hits eight E := Nat.lt_of_not_le low
  right
  apply Complexity.subtract run [false,true] located
  · simp only [DistinctOn, List.pairwise_cons, List.mem_singleton, List.not_mem_nil,
      forall_eq, List.Pairwise.nil, false_implies, forall_const, and_true]
    exact disagree many _ _ (Nat.le_of_eq (separation x).1)
  · rintro j _ ⟨i, same⟩
    obtain ⟨c,hc,diff⟩ := disagree many _ _ ((separation x).2 j i)
    exact diff (same c hc)

/-- A protocol may accept outside E. Charge every such run to the
    protocol's error. No assumption on a particular hash is built in. -/
theorem with_error (accept : Triple → Prop) {bad : Nat}
    (error : hits eight (fun c => accept c ∧ ¬ E c) ≤ bad)
    (located : Matches E τ (products x) (fun _ => True) (· ∈ [false, true]))
    (run : available ⟶[eval, E, g, k] τ) :
    hits eight accept ≤ 6 + bad ∨
    ∃ u b, u ≤ g ∧ b ≤ k ∧ u + b + 2 ≤ g + k ∧
      joint available (products x) ⟶[eval, E, u, b] τ := by
  rcases two located run with low | saved
  · have cover : ∀ c, accept c → E c ∨ (accept c ∧ ¬ E c) :=
      fun c h => (Classical.em (E c)).imp_right (fun no => ⟨h,no⟩)
    exact .inl (Nat.le_trans (hits.split eight cover) (Nat.add_le_add low error))
  · exact .inr saved

end Shared
end Verity.Example.TinyMul
