import security.Definitions.Computation

/- Closed Boolean programs use the same instructions and gate histories as interactive programs. -/
set_option autoImplicit false
namespace Verity.Program

inductive BitOp : Nat → Type where
  | nand : BitOp 2
  | select : BitOp 3
  | copy : BitOp 1

def BitOp.eval : ∀ {n}, BitOp n → Bits n → Bool
  | _, .nand, v => !(v 0 && v 1)
  | _, .select, v => if v 0 then v 1 else v 2
  | _, .copy, v => v 0

/-- The two initial wires are the constants false and true. -/
abbrev Boolean := Program BitOp 2

namespace Boolean

/-- Wires in the program point into the growing circuit. Each branch and
    output adds a copy gate without exposing a new wire to the program. -/
def unroll : {n m : Nat} → Program BitOp n → (Fin n → Fin m) → History BitOp m →
    List Bool → Option (Σ j, History BitOp j)
  | _, _, .halt, _, h, [] => some ⟨_,h⟩
  | _, _, .receive .external next, wire, h, b :: x =>
    unroll next (snoc (Fin.last _) (Fin.castSucc ∘ wire)) (h.input .external b) x
  | _, _, .compute op args next, wire, h, x =>
    let src := wire ∘ args
    unroll next (snoc (Fin.last _) (Fin.castSucc ∘ wire))
      (h.apply op src (op.eval (h.value ∘ src))) x
  | _, _, .branch i yes no, wire, h, x =>
    let b := h.value (wire i)
    let h' := h.apply .copy (fun _ => wire i) b
    if b then unroll yes (Fin.castSucc ∘ wire) h' x
    else unroll no (Fin.castSucc ∘ wire) h' x
  | _, _, .send i next, wire, h, x =>
    let h' := h.apply .copy (fun _ => wire i) (h.value (wire i))
    unroll next (Fin.castSucc ∘ wire) (h'.emit (Fin.last _)) x
  | _, _, _, _, _, _ => none

/-- Each external receive consumes one bit of x. No other inputs are
    available. Too many or too few bits makes the call undefined. -/
def run (f : Boolean) (x : List Bool) :=
  unroll f id (.start fun i => (.publicInput, i == 1)) x

end Boolean
end Verity.Program
