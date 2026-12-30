module

public import security.Proofs.InputComplexity

/-! Routing at the level of copy indices. The queue stores only active
    positions. An absent inbox and a present but empty one are distinct. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.InputComplexity
open Program

/-- Offset zero means the first position after the sender. -/
def inbox (i : Nat) : List Delivery → Option Word
  | [] => none
  | (gap,x) :: xs =>
    if i < gap then none else if i = gap then some x else inbox (i-gap-1) xs

theorem inbox_enqueue (i d : Nat) (x : Word) (xs : List Delivery) :
    inbox i (enqueue d x xs) =
      if i = d then some ((inbox i xs).getD [] ++ x) else inbox i xs := by
  induction xs generalizing i d with
  | nil =>
    by_cases h : i = d
    · simp [enqueue,inbox,h]
    · simp [enqueue,inbox,h]
  | cons a xs ih =>
    obtain ⟨g,y⟩ := a
    rw [enqueue]
    split
    · simp only [inbox]
      repeat' first | rfl | omega | split | (congr 1 <;> omega)
    · split
      · subst d
        by_cases h : i = g <;> simp [inbox,h]
      · simp only [inbox]
        rw [ih]
        repeat' first | rfl | omega | split

/-- One delivery affects exactly its destination. All contributions
    to that destination are appended in emission order. -/
theorem inbox_deliver (i : Nat) (xs msgs : List Delivery) :
    inbox i (deliver xs msgs) =
      msgs.foldl (fun prev m => if i = m.1 then some (prev.getD [] ++ m.2) else prev)
        (inbox i xs) := by
  induction msgs generalizing xs with
  | nil => rfl
  | cons m msgs ih =>
    change inbox i (deliver (enqueue m.1 m.2 xs) msgs) = _
    rw [ih,inbox_enqueue]
    rfl

/-- Split a run of consecutive ports at a destination. -/
theorem enqueue_at (before : List Word) (x msg : Word) (tail : List Word) :
    enqueue before.length msg (contiguous (before ++ x :: tail)) =
      contiguous (before ++ (x ++ msg) :: tail) := by
  induction before with
  | nil => simp [contiguous,enqueue]
  | cons a xs ih =>
    change (0,a) :: enqueue xs.length msg (contiguous (xs ++ x :: tail)) =
      (0,a) :: contiguous (xs ++ (x ++ msg) :: tail)
    rw [ih]

/-- The cost in emitted bits for a jump of distance d+1. -/
theorem address_length (d : Nat) : (number d).length = 2 * (d+1).log2 + 1 := by
  induction d using Nat.strongRecOn with
  | ind d ih =>
    cases d with
    | zero => simp [number,Nat.log2_def]
    | succ n =>
      have step := ih (n/2) (by omega)
      rw [number,List.length_cons,List.length_cons,Nat.log2_def (n+1+1),
        ite_eq_left (by omega),show (n+1+1)/2 = n/2+1 by omega]
      omega

theorem packet_length (d : Nat) (x : Word) :
    (packet (d,x)).length = 2 * (d+1).log2 + 1 + (frame x).length := by
  simp [packet,address_length]

/-- Every outgoing address fits in the sender's work budget. -/
theorem reach {c : Nat} {out x : Word} {d : Nat} {msgs : List Delivery}
    (mem : (d,x) ∈ msgs) (cap : (emission out msgs).length ≤ c) :
    2 * (d+1).log2 + 1 + (frame x).length + (frame out).length ≤ c := by
  obtain ⟨l,r,rfl⟩ := List.append_of_mem mem
  simp only [emission,List.flatMap_append,List.flatMap_cons,List.length_append,packet_length] at cap
  omega

end Verity.InputComplexity
