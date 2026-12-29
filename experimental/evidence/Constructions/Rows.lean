module

public import evidence.Constructions.Opening

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

namespace Verity.Rows

structure Row (w r : Nat) where
  value : Bits w
  blind : Bits r

abbrev Commit (w r k : Nat) := Row w r → Vector Bool k

variable {w r k n q : Nat}

/-- Transparent reference format. It reveals both the value and the blind. -/
def encode : Commit w r (w+r) := fun x =>
  Vector.ofFn (Fin.addCases x.value x.blind)

def decode (bits : Bits (w+r)) : Row w r :=
  ⟨fun i => bits (Fin.castAdd r i), fun j => bits (Fin.natAdd w j)⟩

@[simp] theorem roundtrip (x : Row w r) : decode (encode x).get = x := by
  simp [decode,encode,get_ofFn]

/-- Pointwise specification of the public table. Use publish to store it. -/
def table (commit : Commit w r k) (rows : Fin n → Row w r) : Fin n → Bits k :=
  fun i => (commit (rows i)).get

theorem table_get (commit : Commit w r k) (rows : Fin n → Row w r) (i : Fin n) :
    table commit rows i = (commit (rows i)).get := rfl

/-- Store one commitment per address before any query. Reuse the resulting
    message through `word msg.get` for all batches against this table. -/
def publish (commit : Commit w r k) (rows : Fin n → Row w r) : Packed (n*k) :=
  pack (commit ∘ rows)

@[simp] theorem word_publish (commit : Commit w r k) (rows : Fin n → Row w r) (i : Fin n) :
    word (publish commit rows).get i = table commit rows i := by
  rw [publish,word_pack,table_get]
  rfl

/-- Keep the request order, including every repeated occurrence. -/
def batch (rows : Fin n → Row w r) (addr : Fin q → Fin n) : Fin q → Row w r :=
  rows ∘ addr

private def same (x y : Bits w) : Bool := (List.finRange w).all fun i => x i == y i

private theorem same_iff (x y : Bits w) : same x y = true ↔ x = y := by
  simp [same,List.all_eq_true,funext_iff]

/-- Each occurrence opens its specified root. Aliases must disclose the
    same word even when the commitment primitive gives no such guarantee. -/
def check (commit : Commit w r k) (roots : Fin n → Bits k)
    (addr : Fin q → Fin n) (answers : Fin q → Row w r) : Bool :=
  let indices := List.finRange q
  (indices.all fun i => same (commit (answers i)).get (roots (addr i))) &&
    indices.all fun i => indices.all fun j =>
      addr i != addr j || same (answers i).value (answers j).value

variable {commit : Commit w r k} {roots : Fin n → Bits k}
  {addr : Fin q → Fin n} {answers : Fin q → Row w r}

theorem check_iff : check commit roots addr answers = true ↔
    (∀ i, (commit (answers i)).get = roots (addr i)) ∧
    ∀ i j, addr i = addr j → (answers i).value = (answers j).value := by
  simp [check,List.all_eq_true,same_iff,← Decidable.imp_iff_not_or]

theorem checked (ok : check commit roots addr answers = true) :
    (∀ i, (commit (answers i)).get = roots (addr i)) ∧
    ∀ i j, addr i = addr j → (answers i).value = (answers j).value :=
  check_iff.mp ok

/-- One word assignment explains all reads in this batch. Nothing is
    asserted about unseen addresses or a different batch. -/
theorem trace (ok : check commit roots addr answers = true) :
    ∃ τ : Fin n → Bits w, ∀ i, τ (addr i) = (answers i).value := by
  let gate (i : Fin q) (b : Fin w) := (addr i,b)
  have consistent : ∃ t : Fin n × Fin w → Bool, ∀ i, t ∘ gate i = (answers i).value := by
    apply (Opening.trace_iff gate (Row.value ∘ answers)).mpr
    intro i a j b eq
    obtain ⟨h,rfl⟩ := Prod.mk.inj eq
    exact congrFun ((checked ok).2 i j h) a
  obtain ⟨t,h⟩ := consistent
  exact ⟨fun g b => t (g,b),h⟩

@[simp] theorem complete (commit : Commit w r k) (rows : Fin n → Row w r)
    (addr : Fin q → Fin n) :
    check commit (table commit rows) addr (batch rows addr) = true := by
  rw [check_iff]
  exact ⟨fun i => (table_get commit rows (addr i)).symm,
    fun _ _ eq => congrArg (Row.value ∘ rows) eq⟩

end Verity.Rows
