import security.Proofs.Transfer.Checkpoints

/-! A product of shape (m,2) × (2,m) over the binary field.
The prover may compute across the entire matrix and has n extra raw bits.
Check p, q, h, u and y per cell. Leave the second XOR arm v unobserved. -/
set_option autoImplicit false
namespace Verity.Transfer.DotCheckpoints
open Verity Program Parents
variable {m n : Nat}

abbrev Cell (m : Nat) := Fin m × Fin m
abbrev Port (m n : Nat) := Fin n ⊕ Fin m × Bool × Bool
abbrev W (m n : Nat) := Port m n → Bool
abbrev I (m n : Nat) := Port m n ⊕ Bool
abbrev R (m : Nat) := Cell m × Fin 4
def X (w : W m n) := Sum.elim w (id : Bool → Bool)
def term (w : W m n) (i : Cell m) (k : Bool) :=
  w (.inr (i.1,false,k)) && w (.inr (i.2,true,k))

def slot (a b : Bool) (r : Fin 4) : Bool :=
  let p := !a
  let q := !b
  let h := !(p && q)
  if r = 0 then p else if r = 1 then q else if r = 2 then h else !(p && h)

def inputs (w : W m n) (i : R m) :=
  slot (term w i.1 false) (term w i.1 true) i.2

def answer (w : W m n) (i : Cell m) := term w i false ^^ term w i true

/-- Four checked gates, then one unchecked and one checked NAND. -/
theorem honest : ∀ a b : Bool,
    (!(slot a b 3 && !(slot a b 1 && slot a b 2))) = (a ^^ b) := by decide

private def single (n : Nat) (i : Cell m) (a b : Bool) : W m n :=
  Sum.elim (fun _ => false) fun p =>
    decide (p.1 = if p.2.1 then i.2 else i.1) && (if p.2.2 then b else a)

private theorem hit (i j : Cell m) (a b k : Bool) :
    term (single n i a b) j k = (decide (j = i) && (if k then b else a)) := by
  obtain ⟨r,c⟩ := i
  obtain ⟨s,d⟩ := j
  by_cases e : s = r <;> by_cases f : d = c <;> simp [term,single,e,f]

private theorem active : ∀ r : Fin 4, ∃ a b, slot a b r ≠ slot false false r := by decide

theorem distinct (i j : R m) (ne : i ≠ j) :
    ∃ w : W m n, True ∧ inputs w i ≠ inputs w j := by
  obtain ⟨s,r⟩ := i
  obtain ⟨t,k⟩ := j
  by_cases e : t = s
  · subst t
    have dif : ∀ r k : Fin 4, r ≠ k → ∃ a b, slot a b r ≠ slot a b k := by decide
    obtain ⟨a,b,h⟩ := dif r k (fun eq => ne (by rw [eq]))
    exact ⟨single n s a b,trivial,by simpa [inputs,hit] using h⟩
  · obtain ⟨a,b,h⟩ := active r
    by_cases same : slot false false r = slot false false k
    · rw [same] at h
      exact ⟨single n s a b,trivial,by simpa [inputs,hit,e] using h⟩
    · exact ⟨(fun _ => false),trivial,same⟩

/-- Retain the side containing the specified port and zero the other
side. The selected input stays the same, both products vanish. -/
private def clear (w : W m n) (u : I m n) : W m n :=
  Sum.elim (fun i => w (.inl i)) (fun j =>
    let side := Sum.elim (Sum.elim (fun _ => false) (fun p => p.2.1)) (fun _ => false) u
    if j.2.1 = side then w (.inr j) else false)

theorem fresh (i : R m) (u : I m n) :
    ∃ w, True ∧ inputs w i ≠ X w u := by
  obtain ⟨s,r⟩ := i
  obtain ⟨a,b,h⟩ := active r
  let w := single n s a b
  have keep : X (clear w u) u = X w u := by
    rcases u with (j|p)|c <;> simp [X,clear]
  have off (k) : term (clear w u) s k = false := by
    rcases u with (j|⟨i,d,f⟩)|c
    · simp [term,clear]
    · cases d <;> simp [term,clear]
    · simp [term,clear]
  by_cases eq : inputs w (s,r) = X w u
  · refine ⟨clear w u,trivial,?_⟩
    rw [keep,← eq]
    simpa only [inputs,off,w,hit,decide_true,Bool.true_and,ite_true,
      Bool.false_eq_true,ite_false] using Ne.symm h
  · exact ⟨w,trivial,eq⟩

def slice (w : W m n) := ∀ i, term w i true = true → term w i false = true

theorem probes (m n : Nat) :
    Probes (Complexity.joint (@X m n) inputs) answer slice := by
  have diag (b : Bool) : slice (m := m) (n := n) (fun _ => b) ∧
      ∀ i, answer (m := m) (n := n) (fun _ => b) i = false := by
    cases b <;> simp [slice,answer,term]
  apply probes_of_pulses _ _ _ (diag false) (diag true)
  · intro w hw p
    rcases p with (u|v)|⟨i,r⟩
    · cases h : w u <;> simp [Complexity.joint,X,h]
    · simp [Complexity.joint,X]
    have ports : ∀ a b : Bool, (b = true → a = true) → ∀ r : Fin 4,
        slot a b r = slot false false r ∨ slot a b r = slot true true r := by decide
    change inputs w (i,r) = inputs (fun _ => false : W m n) (i,r) ∨
      inputs w (i,r) = inputs (fun _ => true : W m n) (i,r)
    exact ports _ _ (hw i) r
  · intro i
    exact ⟨single n i true false,by simp [slice,hit],by simp [answer,hit]⟩

theorem five {C : CircuitDescription BitOp} {c k g K s q : Nat}
    (feed : C.Gate → I m n) (first : R m → C.Gate) (last : Cell m → C.Gate)
    (read : Fin q → C.Gate)
    (agree : ∀ w, trace C feed X w ∘ first = inputs w)
    (out : ∀ w, trace C feed X w ∘ last = answer w)
    (cap : C.computedGates.length ≤ 6*(m*m)+s)
    (hc : 1 ≤ c) (hk : 2 ≤ k)
    (simple : Low c k (@X m n) (Complexity.joint (Complexity.joint X inputs) answer) g K) :
    6*(m*m) ≤ C.computedGates.length ∧
    ∃ r, r ≤ 4*s+q ∧ Low c k X (fun w => trace C feed X w ∘ read) (g+r) (K+2*r) := by
  let cells := pairs (List.finRange m) (List.finRange m)
  let slots := pairs cells (List.finRange 4)
  have nd : cells.Nodup := pairs_unique (List.nodup_finRange _) (List.nodup_finRange _)
  have full : ∀ i, i ∈ cells := by rintro ⟨i,j⟩; simp [cells]
  have sz : slots.length+2*cells.length = 6*(m*m) := by
    simp only [slots,cells,pairs_length,List.length_finRange]
    omega
  obtain ⟨lower,Y,r,bound,small,eq⟩ := checkpoints (E := fun _ => True)
    (s := s) (C := C) feed first last inputs (fun w _ => agree w) (fun w _ => out w)
    distinct fresh (fun _ _ => trivial) (probes m n)
    slots (pairs_unique nd (List.nodup_finRange _)) cells nd full (by rw [sz]; exact cap)
    hc hk read id _ (fun _ h => h) simple
  rw [sz] at lower
  have same : Y = fun w => trace C feed X w ∘ read := funext fun w => eq w trivial
  exact ⟨lower,r,bound,same ▸ small⟩

end Verity.Transfer.DotCheckpoints
