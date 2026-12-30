module

/-! Wire bundles, finite enumeration and iteration over batches. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Dataflow
universe w

abbrev Batch (S : Type) (n : Nat) (X : Type) := S ⊕ (Fin n × X)

/-- A branch joins the arms wire by wire. Fixed circuits and fixed transcripts
    enumerate these wires. Their numbering can be supplied once per result type. -/
class Numbering (O : Type) where
  size : Nat
  index : O → Fin size
  name : Fin size → O
  name_index : ∀ o, name (index o) = o
  index_name : ∀ i, index (name i) = i

instance instNumberingFin {k : Nat} : Numbering (Fin k) := ⟨k, id, id, fun _ => rfl, fun _ => rfl⟩

instance instNumberingUnit : Numbering Unit := ⟨1, fun _ => 0, fun _ => (), fun _ => rfl, fun i => by omega⟩
instance instNumberingEmpty : Numbering Empty := ⟨0, Empty.elim, Fin.elim0, (fun e => nomatch e), (fun i => nomatch i)⟩
instance instNumberingBool : Numbering Bool :=
  ⟨2, fun b => if b then 1 else 0, fun i => i == 1, by intro b; cases b <;> rfl,
   by intro i; have : i = 0 ∨ i = 1 := by omega
      rcases this with h | h <;> subst i <;> rfl⟩

/-- Port order for a saved input followed by a result, as in 'withInput'. -/
instance instNumberingSum {A B : Type} [a : Numbering A] [b : Numbering B] : Numbering (A ⊕ B) where
  size := a.size + b.size
  index := Sum.elim (fun i => (a.index i).castAdd b.size) (fun i => (b.index i).natAdd a.size)
  name := Fin.addCases (fun j => .inl (a.name j)) (fun j => .inr (b.name j))
  name_index := by
    intro x
    cases x <;> simp [Fin.addCases_left, Fin.addCases_right, a.name_index, b.name_index]
  index_name := by
    intro i
    induction i using Fin.addCases <;>
      simp [Fin.addCases_left, Fin.addCases_right, a.index_name, b.index_name]

/-- Row-major order for maps and scans. The right coordinate varies first. -/
instance instNumberingProd {A B : Type} [a : Numbering A] [b : Numbering B] : Numbering (A × B) where
  size := a.size * b.size
  index x := ⟨b.size * (a.index x.1).val + (b.index x.2).val, by
    have h := Nat.mul_le_mul_left b.size (Nat.succ_le_of_lt (a.index x.1).isLt)
    rw [Nat.mul_succ, Nat.mul_comm b.size a.size] at h
    exact Nat.lt_of_lt_of_le (Nat.add_lt_add_left (b.index x.2).isLt _) h⟩
  name i :=
    have pos := Nat.pos_of_mul_pos_left (Nat.zero_lt_of_lt i.isLt)
    (a.name ⟨i.val / b.size, (Nat.div_lt_iff_lt_mul pos).mpr i.isLt⟩,
     b.name ⟨i.val % b.size, Nat.mod_lt _ pos⟩)
  name_index := by
    rintro ⟨x, y⟩
    have h := (b.index y).isLt
    simp [Nat.mul_add_div (Nat.zero_lt_of_lt h), Nat.div_eq_of_lt h,
      Nat.mod_eq_of_lt h, a.name_index, b.name_index]
  index_name := by
    intro i
    apply Fin.ext
    simp [a.index_name, b.index_name, Nat.div_add_mod]

variable {S X Y : Type}

/-- Thread the carry once. Item results remain in input order. -/
def iterateM {m : Type → Type w} [Monad m] {V : Type} :
    {n : Nat} → (Fin n → ((S ⊕ X) → V) → m ((S ⊕ Y) → V)) → (Batch S n X → V) → m (Batch S n Y → V)
  | 0, _, x => pure <| Sum.elim (fun s => x (.inl s)) fun z => Fin.elim0 z.1
  | _+1, f, x => do
    let first ← f 0 (Sum.elim (fun s => x (.inl s)) fun a => x (.inr (0,a)))
    let tail ← iterateM (fun i => f i.succ) (Sum.elim (fun s => first (.inl s)) fun (i,a) => x (.inr (i.succ,a)))
    return Sum.elim (fun s => tail (.inl s)) fun (i,y) =>
      -- Fin.cases uses induction and would evaluate every smaller index.
      match i with
      | ⟨0,_⟩ => first (.inr y)
      | ⟨j+1,h⟩ => tail (.inr (⟨j,Nat.lt_of_succ_lt_succ h⟩,y))

end Verity.Dataflow
