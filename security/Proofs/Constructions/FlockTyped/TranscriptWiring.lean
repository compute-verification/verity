module

public import constructions.FlockTyped.ReplyChecks

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Frame
open Verity Verity.Circuit Rounds

abbrev transcript (ns : List Nat) := (Shape.axis 1).sum (buffers ns)

def transcriptBits (ms : List Message) : (transcript (ms.map List.length)).Pos → Bool :=
  Sum.elim (fun _ => false) (deliveries ms)

def resize (k n : Nat) : (buffer n).Pos → (buffer k).Pos :=
  Sum.elim Sum.inl (Sum.elim (fun i => source flag i.val) (fun i => source raw i.val))

theorem resize_eq (n : Nat) (m : Message) :
    delivered m.length m ∘ resize m.length n = delivered n m := by
  funext i
  rcases i with _ | i | i
  · rfl
  · simp only [Function.comp_apply, resize, Sum.elim_inr, Sum.elim_inl, source]
    split
    · rfl
    · rename_i h
      simp [delivered, input, h]
  · simp only [Function.comp_apply, resize, Sum.elim_inr, source]
    split
    · rfl
    · rename_i h
      simp [delivered, input, padded, List.getElem?_eq_none (Nat.le_of_not_gt h)]

/-- Zero and out-of-range indices select an empty message. The root is at one. -/
def selectBuffer (n : Nat) : (ns : List Nat) → Nat → (buffer n).Pos → (transcript ns).Pos
  | [], _, _ => .inl 0
  | _ :: _, 0, _ => .inl 0
  | k :: _, 1, i => .inr (.inl (resize k n i))
  | _ :: ns, j+2, i => Sum.map id Sum.inr (selectBuffer n ns (j+1) i)

def messageAt (ms : List Message) (i : Nat) := (([] : Message) :: ms).getD i []

theorem selectBuffer_eq (n : Nat) (ms : List Message) (j : Nat) :
    transcriptBits ms ∘ selectBuffer n (ms.map List.length) j = delivered n (messageAt ms j) := by
  have empty : delivered n [] = fun _ => false := by
    funext i
    rcases i with _ | i | i <;> simp [delivered, input, padded]
  induction ms generalizing j with
  | nil =>
    have e : messageAt [] j = [] := by cases j <;> simp [messageAt, List.getD_eq_getElem?_getD]
    rw [e, empty]; rfl
  | cons m ms ih =>
    match j with
    | 0 => rw [show messageAt (m :: ms) 0 = [] from rfl, empty]; rfl
    | 1 => exact resize_eq n m
    | j+2 =>
      rw [show messageAt (m :: ms) (j+2) = messageAt ms (j+1) from rfl, ← ih]
      funext i
      change transcriptBits (m :: ms) (Sum.map id Sum.inr (selectBuffer n (ms.map List.length) (j+1) i)) =
        transcriptBits ms (selectBuffer n (ms.map List.length) (j+1) i)
      cases selectBuffer n (ms.map List.length) (j+1) i <;> rfl

theorem messageAt_slots (ms : List Message) :
    (List.range' 1 ms.length).map (messageAt ms) = ms := by
  refine List.ext_getElem (by simp) ?_
  intro i h hi
  simp [List.getElem_range', messageAt, List.getD_eq_getElem?_getD, Nat.add_comm,
    List.getElem?_eq_getElem hi]

end Constructions.FlockTyped.Frame
