import Blocks

/- Conditional training cost, at one fixed reconstruction budget and zero error.
   Use the actual number of Boolean operations, including in partial blocks. -/
set_option autoImplicit false
namespace Verity.Learning.Training
open CircuitDescription PoUW

variable {Op : Nat → Type} {Run T : Type} {n : Nat}
  (eval : ∀ {n}, Op n → (Fin n → Bool) → Bool) (E : Run → Prop) (X : Run → T → Bool)
  (d : CircuitDescription Op) (x : Run → d.Trace) (group : d.Gate → Fin n)

abbrev Words := List (List d.Gate)

def bits (U : Words d) := U.flatten.eraseDups

/-- Each gate of a MAC carries that MAC's operand list. Other gates carry [].
    A gate contributes at most once even when several operands match. -/
def touches (ports : d.Gate → Words d) (U : Words d) (g : d.Gate) : Bool :=
  (ports g).any fun u => U.contains u

/-- E selects successful runs. X includes the prior and training data.
    A rate p/q is encoded by cross multiplication, with q positive. -/
def Joint (c p q : Nat) (U : Words d) : Prop :=
  ∀ S : Words d, S ⊆ U →
    p * (bits d S).length ≤
      q * K eval E X (fun w => d.evaluate eval (x w) ∘ (bits d S).get) c

/-- The task fixes pass and the successful family E. Only the one budget
    consumed by the application is needed from the joint hardness curve. -/
def Hardness (ports : d.Gate → Words d) (c p q G : Nat) (pass : Prop) : Prop :=
  pass → ∃ U : Words d, U ⊆ (gates d).flatMap ports ∧
    G ≤ ((gates d).filter (touches d ports U)).length ∧ Joint eval E X d x c p q U

/-- Geometry only. S contains whole selected operands visible together.
    Charge at most r MAC gates per distinct source, plus exceptions per block.
    If a split MAC has no locally visible selected operand, all its gates in
    this block must be exceptions. -/
def Packed (ports : d.Gate → Words d) (U : Words d) (r : Nat) (miss : Fin n → Nat) : Prop :=
  ∀ j, ∃ S : Words d, S ⊆ U ∧ (∀ g ∈ bits d S, Visible d group j g) ∧
    let work := (d.groupGates group j).filter (touches d ports U)
    (work.filter (touches d ports S)).length ≤ r * (bits d S).length ∧
    (work.filter fun g => !touches d ports S g).length ≤ miss j

/-- A block decoder can read all of S at once. Reuse never multiplies K. -/
theorem local_bound {c p q k : Nat} {U S : Words d} (j : Fin n)
    (hard : Joint eval E X d x c p q U) (sub : S ⊆ U)
    (seen : ∀ g ∈ bits d S, Visible d group j g)
    (decoder : ∀ (m : Nat) (read : Fin m → d.Gate), (∀ i, Visible d group j (read i)) →
      Possible eval E X (fun w => d.evaluate eval (x w) ∘ read) c k) :
    p * (bits d S).length ≤ q * k :=
  Nat.le_trans (hard S sub) (Nat.mul_le_mul_left q ((K_le eval E).mpr
    (decoder _ _ fun i => seen _ (List.get_mem _ i))))

private theorem partition (js : List (Fin n)) (distinct : js.Nodup) :
    (js.flatMap (d.groupGates group)).Nodup := by
  induction js with
  | nil => simp
  | cons i js ih =>
    obtain ⟨fresh,tail⟩ := List.nodup_cons.mp distinct
    rw [List.flatMap_cons,List.nodup_append]
    refine ⟨(List.nodup_finRange _).filter _,ih tail,?_⟩
    intro a ha b hb eq
    subst b
    obtain ⟨j,hj,mem⟩ := List.mem_flatMap.mp hb
    have h := (d.mem_groupGates group i a).mp ha
    have same := h.2.symm.trans ((d.mem_groupGates group j a).mp mem).2
    exact fresh (same.symm ▸ hj)

private theorem count (test : d.Gate → Bool) :
    ((gates d).filter test).length =
    ((List.finRange n).map fun j => ((d.groupGates group j).filter test).length).sum := by
  let all := (List.finRange n).flatMap (d.groupGates group)
  have same (g : d.Gate) : g ∈ all.filter test ↔ g ∈ (gates d).filter test := by
    simp [all,gates,d.mem_groupGates,and_comm]
  have one : (all.filter test).Nodup :=
    (partition d group _ (List.nodup_finRange n)).filter _
  have two : ((gates d).filter test).Nodup := ((List.nodup_finRange _).filter _).filter _
  have eq := Nat.le_antisymm
    (two.length_le_of_subset (fun {g} h => (same g).mpr h))
    (one.length_le_of_subset (fun {g} h => (same g).mp h))
  rw [eq]
  simp only [all,List.filter_flatMap,List.length_flatMap]

variable {ports : d.Gate → Words d} {pass : Prop} {c p q r G : Nat}
  {miss budget : Fin n → Nat}

/-- Sum over actual charged work. A different advice budget may apply to
    every block. No lower bound on occupancy or limit on fanout is implicit. -/
theorem cost
    (blue : Hardness eval E X d x ports c p q G pass)
    (success : pass)
    (geometry : ∀ U, Joint eval E X d x c p q U → Packed d group ports U r miss)
    (decodes : ∀ j (m : Nat) (read : Fin m → d.Gate), (∀ i, Visible d group j (read i)) →
      Possible eval E X (fun w => d.evaluate eval (x w) ∘ read) c (budget j)) :
    p * G ≤ p * ((List.finRange n).map miss).sum +
      r * q * ((List.finRange n).map budget).sum := by
  obtain ⟨U,_,coverage,hard⟩ := blue success
  rw [count d group] at coverage
  refine Nat.le_trans (Nat.mul_le_mul_left p coverage) ?_
  generalize List.finRange n = js
  induction js with
  | nil => simp
  | cons j js ih =>
    obtain ⟨S,sub,seen,used,rest⟩ := geometry U hard j
    have bitsBound := local_bound eval E X d x group j hard sub seen (decodes j)
    let work := (d.groupGates group j).filter (touches d ports U)
    have split := (List.filter_append_perm (touches d ports S) work).length_eq
    rw [List.length_append] at split
    have workBound : work.length ≤ miss j + r * (bits d S).length := by
      rw [Nat.add_comm,← split]
      exact Nat.add_le_add used rest
    have step := Nat.mul_le_mul_left p workBound
    rw [Nat.mul_add,Nat.mul_left_comm p r] at step
    have right := Nat.mul_le_mul_left r bitsBound
    rw [← Nat.mul_assoc r q] at right
    simp only [List.map_cons,List.sum_cons,Nat.mul_add]
    unfold work at step
    omega

/-- Uniform Core policy. This bounds the number of blocks. It does not
    identify the product of the number of blocks and c with circuit size. -/
theorem blocks {k : Nat} (reg : d.Gate → Bool) (name : d.Gate → T)
    (registered : ∀ w, E w → ∀ g, d.computed g = false → reg g = true → x w g = X w (name g))
    (ok : d.policy reg group c k = true)
    (blue : Hardness eval E X d x ports c p q G pass) (success : pass)
    (geometry : ∀ U, Joint eval E X d x c p q U → Packed d group ports U r miss) :
    p * G ≤ p * ((List.finRange n).map miss).sum + r * q * (n * k) := by
  have total (js : List (Fin n)) : (js.map (fun _ => k)).sum = js.length * k := by
    induction js with
    | nil => simp
    | cons _ _ ih => simp [ih,Nat.add_mul,Nat.add_comm]
  have h := cost eval E X d x group (budget := fun _ => k) blue success geometry
    (fun j _ read seen => local_cost eval E X d reg group j x name registered ok read seen)
  simpa only [total,List.length_finRange] using h

/-- If each block can read a/b bits per occupied gate, partial blocks pay
    proportionately. The result bounds the actual computed gate count. -/
theorem rate {a b : Nat}
    (blue : Hardness eval E X d x ports c p q G pass) (success : pass)
    (geometry : ∀ U, Joint eval E X d x c p q U → Packed d group ports U r miss)
    (decodes : ∀ j (m : Nat) (read : Fin m → d.Gate), (∀ i, Visible d group j (read i)) →
      Possible eval E X (fun w => d.evaluate eval (x w) ∘ read) c (budget j))
    (cap : ∀ j, b * budget j ≤ a * (d.groupGates group j).length) :
    b * (p * G) ≤ b * (p * ((List.finRange n).map miss).sum) +
      r * q * (a * (gates d).length) := by
  have add (js : List (Fin n)) :
      b * (js.map budget).sum ≤ a * (js.map fun j => (d.groupGates group j).length).sum := by
    induction js with
    | nil => simp
    | cons j js ih =>
      simp only [List.map_cons,List.sum_cons,Nat.mul_add]
      exact Nat.add_le_add (cap j) ih
  have size := count d group (fun _ => true)
  have all (l : List d.Gate) : l.filter (fun _ => true) = l := List.filter_eq_self.mpr (by simp)
  simp only [all] at size
  have h := Nat.mul_le_mul_left b (cost eval E X d x group blue success geometry decodes)
  rw [Nat.mul_add,Nat.mul_left_comm b (r*q)] at h
  rw [size]
  exact Nat.le_trans h (Nat.add_le_add_left (Nat.mul_le_mul_left _ (add _)) _)

end Verity.Learning.Training
