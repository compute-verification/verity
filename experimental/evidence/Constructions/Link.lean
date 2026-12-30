module

public import evidence.Constructions.Traffic
public import verity.protocols.Encoding

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

namespace Verity.Link
variable {k n : Nat}

/-- Frames handed to a single directed link before each tick's cutoff. -/
abbrev Observation (k : Nat) := Fin 32 → List (Bits k)

structure Window (k n : Nat) where
  carry : Option (List (Bits k))
  grid : Fin n → Option (Bits k)

-- Fin.cases uses induction, which would re-read the earlier suffixes of a grid.
private def prepend {α : Type} (x : α) (xs : Fin n → α) : Fin (n+1) → α
  | ⟨0,_⟩ => x
  | ⟨i+1,h⟩ => xs ⟨i,Nat.lt_of_succ_lt_succ h⟩

/-- One slot per tick. Overflow drops the queue and latches failure until
    close. A successful window can pass its residual queue to the next. -/
def release (capacity : Nat) : {n : Nat} → Option (List (Bits k)) →
    (Fin n → List (Bits k)) → Window k n
  | 0, q, _ => ⟨q, Fin.elim0⟩
  | _+1, q, arrivals =>
    let full := q.bind fun xs =>
      if xs.length + (arrivals 0).length ≤ capacity then some (xs ++ arrivals 0) else none
    let rest := release capacity (full.map List.tail) (arrivals ∘ Fin.succ)
    ⟨rest.carry, prepend (full.bind List.head?) rest.grid⟩

/-- The fixed decoder names a gate on even ticks and none on odd ticks. -/
def label (t : Fin 32) : Option (Fin 16) :=
  if t.val % 2 = 0 then some ⟨t.val / 2, by omega⟩ else none

/-- The selected gate contributes its already published frame. -/
def scheduled (payload : Bits (16*k)) (t : Fin 32) : Option (Bits k) :=
  (label t).map (word payload)

def expected (payload : Bits (16*k)) : Observation k :=
  fun t => (scheduled payload t).toList

theorem onTime (grid : Fin n → Option (Bits k)) :
    release 2 (some []) (fun i => (grid i).toList) = ⟨some [], grid⟩ := by
  induction n with
  | zero =>
    have g : Fin.elim0 = grid := funext fun i => Fin.elim0 i
    rw [release,g]
  | succ n ih =>
    have g : prepend (grid 0) (grid ∘ Fin.succ) = grid := by
      funext i
      cases i using Fin.cases <;> rfl
    rw [release]
    specialize ih (grid ∘ Fin.succ)
    generalize grid 0 = first at g ⊢
    cases first <;> simp [Function.comp_def] at ih ⊢ <;> rw [ih] <;> exact ⟨rfl,g⟩

def late (payload : Bits (16*k)) : Observation k :=
  fun t => if t.val = 0 then [] else if t.val = 1 then expected payload 0 else expected payload t

def overflow (payload : Bits (16*k)) : Observation k :=
  fun t => if t.val = 0 then [word payload 0, word payload 1, word payload 2]
           else if t.val < 6 then [] else expected payload t

def slots : List Traffic.Slot := (List.range 32).map fun t => ⟨0,t,0⟩

private def frame (x : Option (Bits k)) : Bits (k+1) :=
  prepend x.isSome (x.getD (fun _ => false))

private def wire (grid : Fin 32 → Option (Bits k)) : Bits (slots.length * (k+1)) :=
  (pack fun i => Vector.ofFn (frame (grid i))).get

private theorem faithful (a b : Fin 32 → Option (Bits k)) : wire a = wire b ↔ a = b := by
  refine ⟨fun eq => ?_, congrArg wire⟩
  funext i
  have h := congrArg (fun bits => word (n := 32) (w := k+1) bits i) eq
  simp only [wire,word_pack,get_ofFn] at h
  generalize a i = u, b i = v at h ⊢
  have valid : u.isSome = v.isSome := congrFun h 0
  have data : u.getD (fun _ => false) = v.getD (fun _ => false) :=
    funext fun j : Fin k => congrFun h j.succ
  cases u <;> cases v <;> simp at valid data ⊢
  exact data

def report (obs : Observation k) : Packed (slots.length * (k+1) + 1) :=
  let w := release 2 (some []) obs
  .pure (prepend w.carry.isSome (wire w.grid))

/-- The verifier compares the released grid, including padding and time. -/
def check (payload : Bits (16*k)) (r : Bits (slots.length * (k+1) + 1)) : Bool :=
  r 0 && Traffic.check slots (k+1) (wire (scheduled payload)) (r ∘ Fin.succ)

theorem measured (payload : Bits (16*k)) (obs : Observation k) :
    let w := release 2 (some []) obs
    check payload (report obs).get = true ↔
      w.carry.isSome = true ∧ w.grid = scheduled payload := by
  intro w
  change (w.carry.isSome && Traffic.check slots (k+1)
    (wire (scheduled payload)) (wire w.grid)) = true ↔ _
  have unique : slots.Nodup := by decide
  rw [Bool.and_eq_true,Traffic.accounted,faithful]
  simp only [Nat.zero_lt_succ,unique,true_and,eq_comm (a := scheduled _)]

end Verity.Link
