module

public import security.Proofs.Examples.Transfer.DotTests

/-! A product of shape (m,2) × (2,m) over the binary field.
The prover may compute across the entire matrix and has n extra raw bits.
Check p, q, h, u and y per cell. Leave the second XOR arm v unobserved. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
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

def inputs (w : W m n) := first term w
def answer (w : W m n) := last term w

private def single (n : Nat) (i : Cell m) (a b : Bool) : W m n :=
  Sum.elim (fun _ => false) fun p =>
    decide (p.1 = if p.2.1 then i.2 else i.1) && (if p.2.2 then b else a)

private theorem hit (i j : Cell m) (a b k : Bool) :
    term (single n i a b) j k = (decide (j = i) && (if k then b else a)) := by
  obtain ⟨r,c⟩ := i
  obtain ⟨s,d⟩ := j
  by_cases e : s = r <;> by_cases f : d = c <;> simp [term,single,e,f]

theorem isolate (m n : Nat) : Isolates (@term m n) (fun _ => True) := by
  intro i l _ a b
  refine ⟨single n i a b,trivial,by simp [hit],by simp [hit],?_⟩
  intro j _ ne k
  simp [hit,ne]

/-- Retain the side containing the specified port and zero the other
side. The selected input stays the same, both products vanish. -/
private def clear (w : W m n) (u : I m n) : W m n :=
  Sum.elim (fun i => w (.inl i)) (fun j =>
    let side := Sum.elim (Sum.elim (fun _ => false) (fun p => p.2.1)) (fun _ => false) u
    if j.2.1 = side then w (.inr j) else false)

theorem clears (m n : Nat) : Clears (@X m n) term (fun _ => True) := by
  intro i j u w _
  have off (i : Cell m) (k) : term (clear w u) i k = false := by
    rcases u with (j|⟨i,d,f⟩)|c
    · simp [term,clear]
    · cases d <;> simp [term,clear]
    · simp [term,clear]
  exact ⟨clear w u,trivial,by rcases u with (j|p)|c <;> simp [X,clear],off i,off j⟩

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
  have nd : cells.Nodup := pairs_unique (List.nodup_finRange _) (List.nodup_finRange _)
  have full : ∀ i, i ∈ cells := by rintro ⟨i,j⟩; simp [cells]
  have len : cells.length = m*m := by simp [cells]
  obtain ⟨lower,project⟩ := six_gates X term (isolate m n) (clears m n)
    (M := fun _ => True) (C := C) (fun _ _ => trivial) feed first last
    (fun w _ => agree w) (fun w _ => out w) cells nd full
  obtain ⟨Y,r,bound,small,eq⟩ := project (s := s) (by rw [len]; exact cap)
    hc hk read id _ (fun _ h => h) simple
  rw [len] at lower
  have same : Y = fun w => trace C feed X w ∘ read := funext fun w => eq w trivial
  exact ⟨lower,r,bound,same ▸ small⟩

end Verity.Transfer.DotCheckpoints
