module

public import verity.circuits.Serialization

/-! The gates a serving program may use, and what each one computes. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Serving

/-- Word-level gates. The model's kernels are opaque. Expanding them is a separate question.
    A stop is an ordinary comparison of the sampled token with the request's stop token. -/
inductive Op : Nat → Type where
  | flag (b : Bool) : Op 0
  | const (k : Nat) : Op 0
  | and : Op 2
  | add : Op 2 | sub : Op 2 | min : Op 2 | lt : Op 2 | eq : Op 2
  | ceilDiv (k : Nat) : Op 1
  | bit (j : Nat) : Op 1
  | embed : Op 1 | kv : Op 2 | attn0 : Op 1 | attn : Op 3 | mlp : Op 2 | sample : Op 1
  deriving DecidableEq, Repr

def Op.control {n : Nat} : Op n → Bool
  | .embed | .kv | .attn0 | .attn | .mlp | .sample => false
  | _ => true

/-- The number a saved program gives each gate: its kind plus 16 times its parameter.
    `scheduler.py` holds the same table. Changing a meaning needs a new family id. -/
def Op.code : ∀ {n}, Op n → Nat
  | _, .flag b => 16 * b.toNat
  | _, .const k => 1 + 16 * k
  | _, .ceilDiv k => 2 + 16 * k
  | _, .bit j => 3 + 16 * j
  | _, .and => 4 | _, .add => 5 | _, .sub => 6 | _, .min => 7 | _, .lt => 8 | _, .eq => 9
  | _, .embed => 10 | _, .kv => 11 | _, .attn0 => 12 | _, .attn => 13 | _, .mlp => 14 | _, .sample => 15

def Op.ofCode (n c : Nat) : Option (Op n) :=
  let k := c / 16
  match n, c % 16 with
  | 0, 0 => match k with | 0 => some (.flag false) | 1 => some (.flag true) | _ => none
  | 0, 1 => some (.const k)
  | 1, 2 => some (.ceilDiv k)
  | 1, 3 => some (.bit k)
  | 2, 4 => if k = 0 then some .and else none
  | 2, 5 => if k = 0 then some .add else none
  | 2, 6 => if k = 0 then some .sub else none
  | 2, 7 => if k = 0 then some .min else none
  | 2, 8 => if k = 0 then some .lt else none
  | 2, 9 => if k = 0 then some .eq else none
  | 1, 10 => if k = 0 then some .embed else none
  | 2, 11 => if k = 0 then some .kv else none
  | 1, 12 => if k = 0 then some .attn0 else none
  | 3, 13 => if k = 0 then some .attn else none
  | 2, 14 => if k = 0 then some .mlp else none
  | 1, 15 => if k = 0 then some .sample else none
  | _, _ => none

instance : Circuit.GateCodec Op where
  id := 1001
  encode := Op.code
  decode := Op.ofCode
  decode_encode g := by
    cases g with
    | flag b => cases b <;> rfl
    | const k | ceilDiv k | bit k =>
      simp [Op.code, Op.ofCode, Nat.add_mul_mod_self_left, Nat.add_mul_div_left]
    | _ => rfl

/-- The names behind a saved program's annotation numbers. -/
def tags : List String := ["step", "arrivals", "running", "waiting", "place", "preempt", "row", "token", "layer", "attention", "sample"]

/-! An exact stand-in for the model. An opaque value carries the tokens it was computed from,
    so a sample is a function of its request's prefix, as greedy decoding requires. -/
inductive Val where
  | flag (b : Bool)
  | data (n : Nat) (tok : Nat := 0) (prior : List Nat := [])
  deriving DecidableEq, Repr

instance : BooleanValue Val where
  flag := .flag
  read? | .flag b => some b | .data .. => none
  read_iff v b := by cases v <;> simp

/-- Arithmetic reads a flag as zero or one. A branch never reads a number. -/
def Val.n : Val → Nat | .flag b => b.toNat | .data n .. => n
def Val.tok : Val → Nat | .flag _ => 0 | .data _ t _ => t
def Val.prior : Val → List Nat | .flag _ => [] | .data _ _ p => p

variable (oracle : List Nat → Nat)
def Op.eval : {n : Nat} → Op n → (Fin n → Val) → Val
  | _, .flag b, _ => .flag b
  | _, .const k, _ => .data k
  | _, .and, x => .flag (x 0 == .flag true && x 1 == .flag true)
  | _, .add, x => .data ((x 0).n + (x 1).n)
  | _, .sub, x => .data ((x 0).n - (x 1).n)
  | _, .min, x => .data (Nat.min (x 0).n (x 1).n)
  | _, .lt, x => .flag ((x 0).n < (x 1).n)
  | _, .eq, x => .flag ((x 0).n = (x 1).n)
  | _, .ceilDiv k, x => .data (((x 0).n + k - 1) / k)
  | _, .bit j, x => .flag ((x 0).n.testBit j)
  | _, .embed, x => .data 0 (x 0).n
  | _, .kv, x => .data 0 (x 0).tok
  | _, .attn0, x => .data 0 (x 0).tok
  | _, .attn, x => .data 0 (x 1).tok ((x 2).tok :: (x 0).prior)
  | _, .mlp, x => x 0
  | _, .sample, x => .data (oracle (x 0).prior)

/-- Evaluate a permitted gate once every operand is known. -/
def Op.known (allow : ∀ {n}, Op n → Bool) {n : Nat} (op : Op n) (x : Fin n → Option Val) : Option Val :=
  if h : allow op ∧ ∀ i, (x i).isSome then some (op.eval oracle fun i => (x i).get (h.2 i)) else none

end Verity.Serving
