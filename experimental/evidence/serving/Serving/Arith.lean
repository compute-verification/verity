module

public import Serving.Gates

/-! Scalar float32 gates for the model's arithmetic, beside the scheduler's gates. A wire holds the bits of a number.
    `from_torch.py` holds the same table. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Serving

inductive Arith : Nat → Type where
  | control {n : Nat} (op : Op n) : Arith n
  | const (bits : Nat) : Arith 0
  | add : Arith 2 | sub : Arith 2 | mul : Arith 2 | div : Arith 2
  | sqrt : Arith 1 | exp : Arith 1 | neg : Arith 1 | max : Arith 2
  | lt : Arith 2 | select : Arith 3
  | tanh : Arith 1 | log : Arith 1

def Arith.code : ∀ {n}, Arith n → Nat
  | _, .control op => 2 * op.code
  | _, .const b => 2 * (16 * b) + 1
  | _, .add => 3 | _, .sub => 5 | _, .mul => 7 | _, .div => 9 | _, .sqrt => 11 | _, .exp => 13 | _, .neg => 15 | _, .max => 17
  | _, .lt => 19 | _, .select => 21 | _, .tanh => 23 | _, .log => 25

def Arith.ofCode (n c : Nat) : Option (Arith n) :=
  if c % 2 = 0 then (Op.ofCode n (c / 2)).map .control else
    match n, c with
    | 2, 3 => some .add | 2, 5 => some .sub | 2, 7 => some .mul | 2, 9 => some .div
    | 1, 11 => some .sqrt | 1, 13 => some .exp | 1, 15 => some .neg | 2, 17 => some .max
    | 2, 19 => some .lt | 3, 21 => some .select | 1, 23 => some .tanh | 1, 25 => some .log
    | 0, c => if c / 2 % 16 = 0 then some (.const (c / 32)) else none
    | _, _ => none

instance : Circuit.GateCodec Arith where
  id := 1002
  encode := Arith.code
  decode := Arith.ofCode
  decode_encode g := by
    cases g with
    | control op =>
      have h := Circuit.GateCodec.decode_encode op
      simp only [Arith.ofCode, Arith.code, Nat.mul_mod_right, ↓reduceIte, Nat.mul_div_cancel_left _ (show 0 < 2 by decide)]
      exact congrArg (Option.map Arith.control) h
    | const b =>
      have h2 : (2 * (16 * b) + 1) / 2 % 16 = 0 := by omega
      have h3 : (2 * (16 * b) + 1) / 32 = b := by omega
      simp [Arith.ofCode, Arith.code, h2, h3]
    | _ => rfl

/-- IEEE single precision, rounding to nearest. `exp`, `tanh` and `log` are the C library's, so their last bits depend
    on the machine. -/
def Arith.eval : ∀ {n}, Arith n → (Fin n → Val) → Val :=
  let f (v : Val) : Float32 := .ofBits v.n.toUInt32
  let r (x : Float32) : Val := .data x.toBits.toNat
  fun
  | .control op, x => op.eval (fun _ => 0) x
  | .const b, _ => .data b
  | .add, x => r (f (x 0) + f (x 1))
  | .sub, x => r (f (x 0) - f (x 1))
  | .mul, x => r (f (x 0) * f (x 1))
  | .div, x => r (f (x 0) / f (x 1))
  | .sqrt, x => r (f (x 0)).sqrt
  | .exp, x => r (f (x 0)).exp
  | .tanh, x => r (f (x 0)).tanh
  | .log, x => r (f (x 0)).log
  | .neg, x => r (-f (x 0))
  | .max, x => if f (x 0) < f (x 1) then x 1 else x 0
  | .lt, x => .flag (f (x 0) < f (x 1))
  | .select, x => if x 0 = .flag true then x 1 else x 2

/-- Scheduling follows from known counts and tokens. The model's numbers stay unknown. -/
def Arith.known {n : Nat} (op : Arith n) (x : Fin n → Option Val) : Option Val :=
  match op with
  | .control g => g.known (fun _ => 0) Op.control x
  | _ => none

end Verity.Serving
