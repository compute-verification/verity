module

/-! Tables of the prover: a table is the function it tabulates, computed once at the indices it holds, so a table changes
what a computation costs and never what it is. A table is built where it is passed as an argument or bound by a `let`
and read through `fn`, `entry` or `cell`, which are never inlined: a `fun` around the read could rebuild the table on
every call. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped

variable {α : Type}

/-- A function of the numbers, its first `size` values tabulated. Two fields: a structure of one function would be
compiled to that function, and the table rebuilt at each read. -/
structure Memo (α : Type) where (size : Nat) (get : Nat → α)

/-- **f, tabulated below n.** From n on it is still f. -/
@[noinline] def memo (n : Nat) (f : Nat → α) : Memo α :=
  let a := Array.ofFn (n := n) fun i => f i.val
  ⟨n, fun i => if h : i < a.size then a[i] else f i⟩

/-- A table as a function. -/
@[noinline] def Memo.fn (m : Memo α) (i : Nat) : α := m.get i

/-- A table of a·b entries as a function of two indices, the second the faster. -/
@[noinline] def Memo.fin2 {a b : Nat} (m : Memo α) (i : Fin a) (j : Fin b) : α := m.get (b * i.val + j.val)

theorem memo_eq (n : Nat) (f : Nat → α) : memo n f = ⟨n, f⟩ := by
  simp only [memo, Array.getElem_ofFn, dite_eq_ite, ite_self]

@[simp] theorem memo_fn (n : Nat) (f : Nat → α) : (memo n f).fn = f := by
  rw [memo_eq]; rfl

@[simp] theorem memo_fin2 {a b : Nat} (n : Nat) (f : Nat → α) :
    ((memo n f).fin2 : Fin a → Fin b → α) = fun i j => f (b * i.val + j.val) := by
  funext i j
  exact congrFun (memo_fn n f) _

/-- A vector as a function of its indices. -/
@[noinline] def entry {n : Nat} (v : Vector α n) (i : Fin n) : α := v[i]

/-- A table's cell at a row and a column. -/
@[noinline] def cell {a b : Nat} (v : Vector (Vector α b) a) (i : Fin a) (j : Fin b) : α := v[i][j]

/-- A vector as a function of the numbers, z past its end. -/
@[noinline] def entryOr (z : α) {n : Nat} (v : Vector α n) (i : Nat) : α := if h : i < n then v[i] else z

/-- A vector of 2^n entries as a function of the numbers' low n bits. -/
@[noinline] def entryMod {n : Nat} (v : Vector α (2 ^ n)) (i : Nat) : α := v[i % 2 ^ n]'(Nat.mod_lt _ (Nat.two_pow_pos n))

@[simp] theorem entry_ofFn {n : Nat} (f : Fin n → α) : entry (Vector.ofFn f) = f := by
  funext i
  simp [entry]

@[simp] theorem cell_ofFn {a b : Nat} (f : Fin a → Fin b → α) :
    cell (Vector.ofFn fun i => Vector.ofFn (f i)) = f := by
  funext i j
  simp [cell]

/-- Precompute the sum of the selected weights for each of the 256
possible values of each byte. The least significant bit comes first. -/
def byteTables [Add α] [OfNat α 0] (n : Nat) (w : Vector α (n * 8)) : Vector α (n * 256) :=
  Vector.ofFn fun i =>
    Fin.foldl 8 (fun acc k => if (i.val % 256).testBit k.val then acc + w[8 * (i.val / 256) + k.val] else acc) 0

/-- A weighted sum of bits with one table lookup per byte. -/
def byteSum [Add α] [OfNat α 0] (n : Nat) (tables : Vector α (n * 256)) (bytes : Fin n → Fin 256) : α :=
  Fin.foldl n (fun acc j => acc + tables[256 * j.val + (bytes j).val]) 0

end Constructions.FlockTyped
