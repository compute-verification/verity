import Causality
import Protocol
import Accounting.Compute.Conditional
import Policy

/-! One decoder for a whole input family. Its wiring is fixed. The extra
    bits may vary arbitrarily. Free inputs include the starting information
    and training data chosen in advance by the experiment. -/
set_option autoImplicit false
namespace Verity
variable {Op : Nat → Type} {W I O : Type} {n c k : Nat}

namespace Learning
/-- K_c(y | free) ≤ k. The decoder gets constants for free and one joint
    k-bit string per input. Repeated outputs can use the same wire. -/
def reconstruct (eval : ∀ {a}, Op a → Bits a → Bool)
    (free : W → I → Bool) (y : W → O → Bool) (c k : Nat) : Prop :=
  ∃ advice : W → Bits k, fits eval (fun _ => True)
    (fun w => Sum.elim id (Sum.elim (free w) (advice w))) y c

/-- The arrow has one fixed circuit across the whole input type W. The
    evaluator fixes the Boolean basis. Gate budget first, advice second. -/
scoped notation:50 X:51 " ⟶[" e ", " c ", " k "] " Y:51 => reconstruct e X Y c k
scoped notation:50 X:51 " ↛[" e ", " c ", " k "] " Y:51 => ¬ reconstruct e X Y c k

/-- Infinite budget means some finite circuit, with no prescribed gate cap. -/
scoped notation:50 X:51 " ⟶[" e ", " "∞" ", " k "] " Y:51 =>
  ∃ budget : Nat, reconstruct e X Y budget k
scoped notation:50 X:51 " ↛[" e ", " "∞" ", " k "] " Y:51 =>
  ¬ ∃ budget : Nat, reconstruct e X Y budget k

/-- Read the existing causality relation in input-to-output order. -/
scoped infix:50 " determines " => Security.FixedBy

/-- The converse would need an expressive basis and suitable finiteness. -/
theorem arrow_determines {eval : ∀ {a}, Op a → Bits a → Bool}
    {X : W → I → Bool} {Y : W → O → Bool} (h : X ⟶[eval, ∞, 0] Y) :
    X determines Y := by
  obtain ⟨_,msg,d,_,feed,read,ok⟩ := h
  intro u v same
  have empty : msg u = msg v := funext fun i => Fin.elim0 i
  rw [← ok u trivial, ← ok v trivial]
  simp only [same, empty]

/-- Same comparison as security.Complexity, with both constants included
    in X. Only the parentheses in the input wiring differ. -/
theorem reconstruct_iff (eval : ∀ {a}, Op a → Bits a → Bool)
    (X : W → I → Bool) (Y : W → O → Bool) :
    (X ⟶[eval, c, k] Y) ↔ Complexity.Possible eval (fun _ => True)
      (fun w => Sum.elim (id : Bool → Bool) (X w)) Y c k := by
  constructor
  · rintro ⟨msg,d,b,feed,read,ok⟩
    let route : Bool ⊕ (I ⊕ Fin k) → (Bool ⊕ I) ⊕ Fin k :=
      Sum.elim (Sum.inl ∘ Sum.inl) (Sum.elim (Sum.inl ∘ Sum.inr) Sum.inr)
    refine ⟨msg,d,b,route ∘ feed,read,?_⟩
    intro w hw
    have eq : Complexity.joint (fun v => Sum.elim id (X v)) msg w ∘ (route ∘ feed) =
        Sum.elim id (Sum.elim (X w) (msg w)) ∘ feed := by
      funext i
      simp only [Function.comp_apply]
      rcases feed i with a | (a | a) <;> rfl
    rw [eq]
    exact ok w hw
  · rintro ⟨msg,d,b,feed,read,ok⟩
    let route : (Bool ⊕ I) ⊕ Fin k → Bool ⊕ (I ⊕ Fin k) :=
      Sum.elim (Sum.elim Sum.inl (Sum.inr ∘ Sum.inl)) (Sum.inr ∘ Sum.inr)
    refine ⟨msg,d,b,route ∘ feed,read,?_⟩
    intro w hw
    have eq : Sum.elim id (Sum.elim (X w) (msg w)) ∘ (route ∘ feed) =
        Complexity.joint (fun v => Sum.elim id (X v)) msg w ∘ feed := by
      funext i
      simp only [Function.comp_apply]
      rcases feed i with (a | a) | a <;> rfl
    rw [eq]
    exact ok w hw

theorem arrow_iff_K (eval : ∀ {a}, Op a → Bits a → Bool)
    (X : W → I → Bool) (Y : W → Bits n) :
    (X ⟶[eval, c, k] Y) ↔ Complexity.K eval (fun _ => True)
      (fun w => Sum.elim id (X w)) Y c ≤ k :=
  (reconstruct_iff eval X Y).trans (Complexity.K_le eval _).symm

theorem reconstruct.project {eval : ∀ {a}, Op a → Bits a → Bool}
    {free : W → I → Bool} {y : W → O → Bool}
    (small : free ⟶[eval, c, k] y) {J : Type} (read : J → O) :
    free ⟶[eval, c, k] (fun w => y w ∘ read) := by
  obtain ⟨advice,q,price,feed,out,h⟩ := small
  exact ⟨advice,q,price,feed,out ∘ read,fun w hw =>
    congrArg (fun f => f ∘ read) (h w hw)⟩

end Learning

namespace CircuitDescription
variable (D : CircuitDescription Op) (eval : ∀ {a}, Op a → Bits a → Bool)
  (reg : D.Gate → Bool) (group : D.Gate → Fin n)

/-- Every computed gate in the chosen blocks, with its original wires.
    Other positions become inputs. Gates spanning several uses occur once. -/
private def restrictGates (keep : List D.Gate) : CircuitDescription Op where
  size := D.size
  gate g := if g ∈ keep then D.gate g else .input
  outputCount := 0
  output := Fin.elim0
  locate _ := none

private theorem cost (keep : List D.Gate) :
    (PoUW.gates (D.restrictGates keep)).length ≤ keep.length := by
  apply List.Nodup.length_le_of_subset
  · exact (List.nodup_finRange _).filter _
  · intro g h
    have yes := (List.mem_filter.mp h).2
    change D.Gate at g
    by_cases inside : g ∈ keep
    · exact inside
    · simp [computed,restrictGates,inside] at yes

/-- A weight bit may be produced inside a block or enter it as an input. -/
def touches (j : Fin n) (g : D.Gate) : Prop :=
  g ∈ D.groupGates group j ∨ ∃ t ∈ D.groupGates group j, g ∈ D.sources t

private theorem sum_limit {A B : Type} (f : A → List B) (cap : Nat)
    (ok : ∀ i, (f i).length ≤ cap) (js : List A) :
    (js.flatMap f).length ≤ js.length * cap := by
  induction js with
  | nil => simp
  | cons i js ih =>
    rw [List.flatMap_cons,List.length_append,List.length_cons,Nat.succ_mul,Nat.add_comm _ cap]
    exact Nat.add_le_add (ok i) ih

/-- The policy lets us reconstruct everything read or produced by t blocks
    using at most t*c gates and t*k advice bits. Only equations inside
    those blocks must hold. Incoming values can be completely arbitrary. -/
theorem reconstruct_blocks {t : Nat} (free : W → I → Bool) (τ : W → D.Trace)
    (policy : D.policy reg group c k = true)
    (pinned : ∀ g, D.computed g = false → reg g = true → ∃ i, ∀ w, free w i = τ w g)
    (js : List (Fin n)) (count : js.length ≤ t)
    (correct : ∀ j ∈ js, ∀ g ∈ D.groupGates group j, ∀ w, D.correctAt eval (τ w) g)
    (read : O → D.Gate) (localBit : ∀ i, ∃ j ∈ js, D.touches group j (read i)) :
    Learning.reconstruct eval free (fun w => τ w ∘ read) (t*c) (t*k) := by
  let keep := js.flatMap (D.groupGates group)
  let cut := js.flatMap (D.chargedSources reg group)
  have bounds := (D.policy_iff ..).mp policy
  have space : cut.length ≤ t*k :=
    Nat.le_trans (sum_limit _ k (fun j => (bounds j).2) js) (Nat.mul_le_mul_right _ count)
  let advice (w : W) (i : Fin (t*k)) := if h : i.val < cut.length then τ w (cut.get ⟨_,h⟩) else false
  let inputs (w : W) : Bool ⊕ I ⊕ Fin (t*k) → Bool := Sum.elim id (Sum.elim (free w) (advice w))
  let visible := fun g => ∃ j ∈ js, D.touches group j g
  have sources (g : D.Gate) : ∃ i, visible g → g ∉ keep → ∀ w, inputs w i = τ w g := by
    by_cases use : visible g ∧ g ∉ keep
    · obtain ⟨⟨j,hj,found⟩,outside⟩ := use
      have absent : g ∉ D.groupGates group j :=
        fun h => outside (List.mem_flatMap.mpr ⟨j,hj,h⟩)
      obtain ⟨a,ha,src⟩ := found.resolve_left absent
      by_cases fixed : D.computed g = false ∧ reg g = true
      · obtain ⟨i,eq⟩ := pinned g fixed.1 fixed.2
        exact ⟨.inr (.inl i),fun _ _ => eq⟩
      have mem : g ∈ cut := by
        refine List.mem_flatMap.mpr ⟨j,hj,(D.mem_chargedSources ..).mpr ⟨⟨a,(D.mem_groupGates ..).mp ha,src⟩,?_⟩⟩
        rw [D.mem_groupGates] at absent
        split
        · exact fun eq => absent ⟨by assumption,eq⟩
        · rename_i input
          exact Bool.eq_false_iff.mpr fun eq => fixed ⟨Bool.eq_false_iff.mpr input,eq⟩
      obtain ⟨i,eq⟩ := List.mem_iff_get.mp mem
      refine ⟨.inr (.inr (i.castLE space)),fun _ _ w => ?_⟩
      change advice w _ = _
      simp [advice,i.isLt]
      exact congrArg (τ w) eq
    · exact ⟨.inl false,fun h hn => (use ⟨h,hn⟩).elim⟩
  let feed := fun g => (sources g).choose
  have valid := fun g => (sources g).choose_spec
  refine ⟨advice,D.restrictGates keep,Nat.le_trans (D.cost keep)
    (Nat.le_trans (sum_limit _ c (fun j => (bounds j).1) js) (Nat.mul_le_mul_right _ count)),
    feed,read,?_⟩
  intro w _
  let y := (D.restrictGates keep).evaluate eval (inputs w ∘ feed)
  have same (g : D.Gate) (seen : visible g) : y g = τ w g := by
    induction g using (measure (fun i : D.Gate => i.val)).wf.induction with
    | h g ih =>
      by_cases h : g ∈ keep
      · obtain ⟨j,hj,hg⟩ := List.mem_flatMap.mp h
        have left := (D.restrictGates keep).evaluate_correct eval (inputs w ∘ feed) g
        have right := correct j hj g hg w
        cases e : D.gate g with
        | input => exact absurd ((D.mem_groupGates ..).mp hg).1 (by simp [computed,e])
        | apply op src =>
          simp only [correctAt,restrictGates,h,ite_true,e] at left right
          refine left.trans (Eq.trans (congrArg (eval op) ?_) right.symm)
          funext i
          apply ih _ (src i).isLt
          exact ⟨j,hj,.inr ⟨g,hg,by simp only [CircuitDescription.sources,e,List.mem_ofFn]; exact ⟨i,rfl⟩⟩⟩
      · exact ((D.restrictGates keep).evaluate_input eval (inputs w ∘ feed) g
          (by simp [computed,restrictGates,h])).trans (valid g seen h w)
  exact funext fun i => same _ (localBit i)

end CircuitDescription
end Verity
