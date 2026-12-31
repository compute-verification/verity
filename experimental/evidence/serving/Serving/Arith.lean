module

public import Serving.Gates

/-! Scalar float32 gates for the model's arithmetic, beside the scheduler's gates. A wire holds the bits of a number.
    `integrations/program/verity_program/gates.py` holds the same table. -/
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
  /-- `x * y + z`, rounded once. -/
  | fma : Arith 3
  /-- At most, for counts. -/
  | le : Arith 2
  /-- To and from bfloat16. -/
  | to16 : Arith 1 | to32 : Arith 1
  /-- On 16-bit words, wrapping. -/
  | add16 : Arith 2 | sub16 : Arith 2 | mul16 : Arith 2

def Arith.code : ∀ {n}, Arith n → Nat
  | _, .control op => 2 * op.code
  | _, .const b => 2 * (32 * b) + 1
  | _, .add => 3 | _, .sub => 5 | _, .mul => 7 | _, .div => 9 | _, .sqrt => 11 | _, .exp => 13 | _, .neg => 15 | _, .max => 17
  | _, .lt => 19 | _, .select => 21 | _, .tanh => 23 | _, .log => 25
  | _, .fma => 27 | _, .le => 29 | _, .to16 => 31 | _, .to32 => 33
  | _, .add16 => 35 | _, .sub16 => 37 | _, .mul16 => 39

def Arith.ofCode (n c : Nat) : Option (Arith n) :=
  if c % 2 = 0 then (Op.ofCode n (c / 2)).map .control else
    match n, c with
    | 2, 3 => some .add | 2, 5 => some .sub | 2, 7 => some .mul | 2, 9 => some .div
    | 1, 11 => some .sqrt | 1, 13 => some .exp | 1, 15 => some .neg | 2, 17 => some .max
    | 2, 19 => some .lt | 3, 21 => some .select | 1, 23 => some .tanh | 1, 25 => some .log
    | 3, 27 => some .fma | 2, 29 => some .le | 1, 31 => some .to16 | 1, 33 => some .to32
    | 2, 35 => some .add16 | 2, 37 => some .sub16 | 2, 39 => some .mul16
    | 0, c => if c / 2 % 32 = 0 then some (.const (c / 64)) else none
    | _, _ => none

instance : Circuit.GateCodec Arith where
  id := 1003
  encode := Arith.code
  decode := Arith.ofCode
  decode_encode g := by
    cases g with
    | control op =>
      have h := Circuit.GateCodec.decode_encode op
      simp only [Arith.ofCode, Arith.code, Nat.mul_mod_right, ↓reduceIte, Nat.mul_div_cancel_left _ (show 0 < 2 by decide)]
      exact congrArg (Option.map Arith.control) h
    | const b =>
      have h2 : (2 * (32 * b) + 1) / 2 % 32 = 0 := by omega
      have h3 : (2 * (32 * b) + 1) / 64 = b := by omega
      simp [Arith.ofCode, Arith.code, h2, h3]
    | _ => rfl

/-- `x * y + z` in single precision, rounded once. The product is exact in double precision. The sum is rounded to odd
    there, so rounding it again gives the nearest single. -/
def fused (x y z : Float32) : Float32 :=
  let p := x.toFloat * y.toFloat
  let c := z.toFloat
  let s := p + c
  let b := s - p
  let lost := (p - (s - b)) + (c - b)
  if s.isFinite && lost != 0 && s.toBits % 2 == 0 then
    (Float.ofBits (if (0 < lost) == (0 < s) then s.toBits + 1 else s.toBits - 1)).toFloat32
  else s.toFloat32

/-- To the nearest bfloat16, ties to even. -/
def toBf16 (n : Nat) : Nat := if (Float32.ofBits n.toUInt32).isNaN then 0x7FC0 else (n + 0x7FFF + n / 65536 % 2) / 65536

/-- IEEE single precision, rounding to nearest. `exp`, `tanh` and `log` are the C library's, so their last bits depend
    on the machine. -/
def Arith.eval : ∀ {n}, Arith n → (Fin n → Val) → Val :=
  let f (v : Val) : Float32 := .ofBits v.n.toUInt32
  let r (x : Float32) : Val := .data x.toBits.toNat
  let w (v : Val) : UInt16 := v.n.toUInt16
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
  | .fma, x => r (fused (f (x 0)) (f (x 1)) (f (x 2)))
  | .le, x => .flag ((x 0).n ≤ (x 1).n)
  | .to16, x => .data (toBf16 (x 0).n)
  | .to32, x => .data ((x 0).n * 65536)
  | .add16, x => .data (w (x 0) + w (x 1)).toNat
  | .sub16, x => .data (w (x 0) - w (x 1)).toNat
  | .mul16, x => .data (w (x 0) * w (x 1)).toNat
  | .select, x => if x 0 = .flag true then x 1 else x 2

/-- Scheduling follows from known counts and tokens, and a number from known numbers, such as a temperature. What
    the weights reach stays unknown. -/
def Arith.known {n : Nat} (op : Arith n) (x : Fin n → Option Val) : Option Val :=
  match op with
  | .control g => g.known (fun _ => 0) Op.control x
  | op => if h : ∀ i, (x i).isSome then some (op.eval fun i => (x i).get (h i)) else none

end Verity.Serving
