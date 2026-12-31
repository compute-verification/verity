module

/-! An ordered finite family. Keep a count and an index function so that
    composing two maps never visits the positions between them. -/

@[expose] public section
set_option autoImplicit false
namespace Verity

structure Family (α : Type) where
  count : Nat
  get : Fin count → α

namespace Family
variable {α β : Type}

def empty : Family α := ⟨0, Fin.elim0⟩
def one (x : α) : Family α := ⟨1, fun _ => x⟩
def ofArray (xs : Array α) : Family α := ⟨xs.size, fun i => xs[i]⟩

def get? (f : Family α) (i : Nat) : Option α :=
  if h : i < f.count then some (f.get ⟨i,h⟩) else none

def map (f : Family α) (g : α → β) : Family β := ⟨f.count, g ∘ f.get⟩
def append (a b : Family α) : Family α :=
  ⟨a.count + b.count, Fin.addCases a.get b.get⟩

/-- Enumerate only when the consumer asks for the complete sequence. -/
def toList (f : Family α) := List.ofFn f.get

theorem get?_eq (f : Family α) (i : Nat) : f.get? i = f.toList[i]? := by
  simp only [get?, toList, List.getElem?_ofFn]

theorem toList_map (a : Family α) (f : α → β) :
    (a.map f).toList = a.toList.map f := by
  simp only [toList, map, List.map_ofFn]

theorem toList_ofArray (a : Array α) : (ofArray a).toList = a.toList := by
  apply List.ext_getElem <;> simp [ofArray, toList]

theorem toList_append (a b : Family α) :
    (a.append b).toList = a.toList ++ b.toList := by
  simp only [toList, append, List.ofFn_add]
  congr 1
  · congr 1; funext i; exact Fin.addCases_left i
  · congr 1; funext i; exact Fin.addCases_right i

/-- Equality may visit every entry. It needs no materialized lists. -/
instance [DecidableEq α] : DecidableEq (Family α)
  | ⟨n, f⟩, ⟨m, g⟩ =>
    if h : n = m then by
      subst m
      exact decidable_of_iff (∀ i, f i = g i)
        ⟨fun e => congrArg (Family.mk n) (funext e), fun e => by cases e; exact fun _ => rfl⟩
    else isFalse fun e => h (congrArg count e)

-- A trace printer must be able to show a call with billions of ports.
instance : Repr (Family α) where
  reprPrec f _ := "⟨" ++ repr f.count ++ ", …⟩"

end Family
end Verity
