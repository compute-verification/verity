module

public import security.Proofs.Examples.Transfer.Honest

/-! Binary matrix products of arbitrary inner dimension. Each cell starts
    at an independent bias bit. At each step one NAND forms a negated
    product and four NANDs xor it into the running sum. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.LongDot
open Verity Program FullHash Classical

abbrev Cell (t m : Nat) := Fin t × Fin m × Fin m
abbrev Slot (n : Nat) := Fin n × Fin 5
abbrev Operand (m n : Nat) := Bool × Fin m × Fin n
abbrev Coin (t m n : Nat) := Fin t × (Operand m n ⊕ (Fin m × Fin m))
abbrev Tape (t m n : Nat) := Coin t m n → Bool
variable {t m n : Nat}

def left (i : Cell t m) (k : Fin n) : Coin t m n := (i.1,.inl (false,i.2.1,k))
def right (i : Cell t m) (k : Fin n) : Coin t m n := (i.1,.inl (true,i.2.2,k))
def bias (i : Cell t m) : Coin t m n := (i.1,.inr i.2)
def prod (z : Tape t m n) (i : Cell t m) (k : Fin n) :=
  !(z (left i k) && z (right i k))

def sum (z : Tape t m n) (i : Cell t m) : Nat → Bool
  | 0 => false
  | k+1 => if h : k < n then sum z i k ^^ prod z i ⟨k,h⟩ else sum z i k

def state (z : Tape t m n) (i : Cell t m) (k : Nat) :=
  z (bias i) ^^ sum z i k

theorem next (z : Tape t m n) (i : Cell t m) (k : Fin n) :
    state z i (k.val+1) = (state z i k.val ^^ prod z i k) := by
  simp [state,sum,k.isLt]

def gate (x p : Bool) (a : Fin 5) :=
  if h : a.val = 0 then p else xorBits x p ⟨a.val-1,by omega⟩

def value (z : Tape t m n) (i : Cell t m) (a : Slot n) :=
  gate (state z i a.1.val) (prod z i a.1) a.2

def table (z : Tape t m n) (p : Cell t m × Slot n) := value z p.1 p.2

theorem last (z : Tape t m n) (i : Cell t m) (k : Fin n) :
    value z i (k,4) = state z i (k.val+1) := by
  rw [next]
  exact xor_last _ _

/-- Every slot changes with the negated product at some fixed state. -/
theorem varying : ∀ a : Fin 5, ∃ x, ∀ b, ∃ p, gate x p a = b := by decide

theorem separate : ∀ a b : Fin 5, a ≠ b → ∀ r : Bool,
    ∃ x p, gate x p a = (gate x p b ^^ r) := by decide

theorem sum_eq {z w : Tape t m n} {i : Cell t m} (l : Nat)
    (same : ∀ k : Fin n, k.val < l →
      z (left i k) = w (left i k) ∧ z (right i k) = w (right i k)) :
    sum z i l = sum w i l := by
  induction l with
  | zero => rfl
  | succ l ih =>
    have prev := ih (fun k hk => same k (by omega))
    rw [sum,sum,prev]
    split
    · next h =>
      obtain ⟨a,b⟩ := same ⟨l,h⟩ (Nat.lt_succ_self _)
      simp [prod,a,b]
    rfl

theorem inside {z w : Tape t m n} (i : Cell t m) (a : Slot n)
    (same : ∀ v : Coin t m n, v.1 = i.1 → z v = w v) :
    value z i a = value w i a := by
  have prior := sum_eq (i := i) a.1.val (z := z) (w := w) (fun _ _ => ⟨same _ rfl,same _ rfl⟩)
  unfold value state prod
  rw [prior,same (bias i) rfl,same (left i a.1) rfl,same (right i a.1) rfl]

def positions (i : Cell t m) (k : Fin n) : List (Coin t m n) :=
  [bias i,left i k,right i k]

/-- Choose the entering state by setting the bias. Leave the current
    product undecided. The two choices below agree on all earlier slots. -/
def atState (z : Tape t m n) (i : Cell t m) (k : Fin n) (x : Bool) : Tape t m n :=
  fun v => if v = bias i then x ^^ sum z i k.val else z v

def setPair (z : Tape t m n) (i : Cell t m) (k : Fin n) (a b : Bool) : Tape t m n :=
  fun v => if v = left i k then a else if v = right i k then b else z v

theorem preserve (z : Tape t m n) (i : Cell t m) (k : Fin n) (a b : Bool)
    (l : Nat) (le : l ≤ k.val) : state (setPair z i k a b) i l = state z i l := by
  unfold state
  rw [show (setPair z i k a b) (bias i) = z (bias i) by simp [setPair,bias,left,right]]
  apply congrArg _
  apply sum_eq
  intro r hr
  have ne : r ≠ k := by intro eq; subst r; omega
  simp [setPair,left,right,ne]

theorem previous (z : Tape t m n) (i : Cell t m) (k : Fin n) (a b : Bool)
    (r : Slot n) (lt : r.1.val < k.val) :
    value (setPair z i k a b) i r = value z i r := by
  unfold value prod
  rw [preserve _ _ _ _ _ _ (by omega)]
  have ne : r.1 ≠ k := by intro eq; rw [eq] at lt; omega
  simp [setPair,left,right,ne]

theorem realize (z : Tape t m n) (i : Cell t m) (a : Slot n) (x l r : Bool) :
    value (setPair (atState z i a.1 x) i a.1 l r) i a = gate x (!(l && r)) a.2 := by
  have prior : sum (atState z i a.1 x) i a.1.val = sum z i a.1.val :=
    sum_eq _ (fun k _ => by simp [atState,left,right,bias])
  unfold value
  rw [preserve _ _ _ _ _ _ (Nat.le_refl _)]
  simp [state,prior,prod,setPair,atState,bias,left,right]

end Verity.Transfer.LongDot
