module
public import verity.Program

/-! A layout interprets a family of Boolean wires. The graph itself is unchanged. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Dataflow
class Layout (A : Type) where
  Port : Type
  order : Numbering Port
  encode : A → Port → Bool
  decode : (Port → Bool) → A
  decode_encode : ∀ x, decode (encode x) = x

open Layout
attribute [simp] Layout.decode_encode
abbrev Wires (A : Type) [Layout A] := Layout.Port A
instance wireOrder (A : Type) [Layout A] : Numbering (Wires A) := Layout.order (A := A)

universe u
abbrev Typed (G : Type → Type → Type u) (Tag A B : Type) [Layout A] [Layout B] :=
  Program G Tag (Wires A) (Wires B)

namespace Layout
variable {A B : Type} [Layout A] [Layout B] {n : Nat}

instance : Layout Bool := ⟨Unit, inferInstance, fun b _ => b, fun x => x (), fun _ => rfl⟩

instance : Layout (A × B) where
  Port := Wires A ⊕ Wires B
  order := inferInstanceAs (Numbering (Wires A ⊕ Wires B))
  encode ab := Sum.elim (encode ab.1) (encode ab.2)
  decode x := (decode (x ∘ Sum.inl), decode (x ∘ Sum.inr))
  decode_encode := by
    intro x
    exact Prod.ext (decode_encode x.1) (decode_encode x.2)

instance : Layout (Fin n → A) where
  Port := Fin n × Wires A
  order := inferInstanceAs (Numbering (Fin n × Wires A))
  encode x i := encode (x i.1) i.2
  decode x i := decode (fun j => x (i,j))
  decode_encode x := funext fun i => decode_encode (x i)

/-- Preserve the value type even when two values have the same width.
    This changes the type of an address. It adds no wire to the bundle. -/
structure Index (T I : Type) where
  val : I

instance {T I : Type} [o : Numbering I] : Numbering (Index T I) :=
  ⟨o.size, fun i => o.index i.val, fun k => ⟨o.name k⟩,
    fun ⟨i⟩ => congrArg Index.mk (o.name_index i), o.index_name⟩

-- Failure has an explicit flag and canonical zero payload. The spare
-- encodings of none make correctness on arbitrary incoming bits stronger.
instance : Layout (Option A) where
  Port := Index (Option A) Unit ⊕ Wires A
  order := inferInstanceAs (Numbering (Index (Option A) Unit ⊕ Wires A))
  encode x := Sum.elim (fun _ => x.isSome) (x.elim (fun _ => false) encode)
  decode x := if x (.inl ⟨()⟩) then some (decode (x ∘ Sum.inr)) else none
  decode_encode x := by
    cases x with
    | none => rfl
    | some a => exact congrArg some (decode_encode a)

def ofBits (x : Fin n → Bool) : BitVec n :=
  (BitVec.ofBoolListLE (List.ofFn x)).cast (by simp)

theorem read_ofBits (x : Fin n → Bool) (i : Fin n) :
    (ofBits x).getLsbD i.val = x i := by
  rw [ofBits, BitVec.getLsbD_cast, BitVec.getLsbD_ofBoolListLE,
      List.getD_eq_getElem?_getD, List.getElem?_ofFn, dite_eq_left i.isLt]
  rfl

instance : Layout (BitVec n) where
  Port := Fin n
  order := inferInstanceAs (Numbering (Fin n))
  encode x i := x.getLsbD i.val
  decode := ofBits
  decode_encode x := by
    apply BitVec.eq_of_getElem_eq
    intro i hi
    rw [← BitVec.getLsbD_eq_getElem, ← BitVec.getLsbD_eq_getElem]
    exact read_ofBits _ ⟨i,hi⟩

abbrev via {T : Type} (f : T → A) (g : A → T) (ok : ∀ t, g (f t) = t) : Layout T :=
  { Port := Index T (Wires A)
    order := inferInstanceAs (Numbering (Index T (Wires A)))
    encode := fun t i => encode (f t) i.val
    decode := fun x => g (decode (fun i => x ⟨i⟩))
    decode_encode := fun t => (congrArg g (decode_encode (f t))).trans (ok t) }

instance : Layout UInt16 := via UInt16.toBitVec UInt16.ofBitVec UInt16.ofBitVec_toBitVec
instance : Layout UInt64 := via UInt64.toBitVec UInt64.ofBitVec UInt64.ofBitVec_toBitVec

/-- An arithmetic specification only. Its implementation is a separate gate choice. -/
def lift (f : A → B) (x : Wires A → Bool) : Wires B → Bool := encode (f (decode x))

theorem lift_encode (f : A → B) (a : A) : lift f (encode a) = encode (f a) := by
  simp [lift]

end Layout
end Verity.Dataflow
