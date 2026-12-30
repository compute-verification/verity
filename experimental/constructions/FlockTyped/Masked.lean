import constructions.FlockTyped.Loop

/-! The loop behind pads. The verifier holds each number it received as an expression affine in the k pads; the prover
sends each number of its honest reply with its pad added. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds Rounds.Execution

/-- c + Σ_j a_j·h_j in the pads h. -/
structure Affine (E : Type) (k : Nat) where
  const : E
  coeff : Fin k → E

variable {E : Type} {k n : Nat}

instance [Add E] : Add (Affine E k) := ⟨fun a b => ⟨a.const + b.const, fun j => a.coeff j + b.coeff j⟩⟩
instance [Mul E] : HMul (Affine E k) E (Affine E k) := ⟨fun a e => ⟨a.const * e, fun j => a.coeff j * e⟩⟩
instance [Zero E] : Zero (Affine E k) := ⟨⟨0, fun _ => 0⟩⟩
instance [Add E] : HAdd (Affine E k) E (Affine E k) := ⟨fun a e => ⟨a.const + e, a.coeff⟩⟩

/-- Masked, a phase's check holds each sent number as its form in the pads. -/
instance [Add E] [Mul E] [Zero E] : Sent E (Affine E k) :=
  { toAdd := inferInstance, toHAdd := inferInstance, toHMul := inferInstance, zero := 0 }

/-- The expression's value at the pads h. -/
def Affine.eval [Add E] [Mul E] [Zero E] (a : Affine E k) (h : Fin k → E) : E :=
  a.const + (List.finRange k).foldr (fun j s => a.coeff j * h j + s) 0

/-- A number y received at pad j, held as y + h_j: in characteristic 2, y less its pad. -/
def Affine.received [Zero E] [OfNat E 1] (y : E) (j : Fin k) : Affine E k := ⟨y, fun i => if i = j then 1 else 0⟩

/-- k + 1 numbers: the constant, then the coefficients. -/
def Codec.affine (c : Codec E) (width : Nat) : Codec (Affine E k) where
  encode a := (a.const :: List.ofFn a.coeff).flatMap c.encode
  decode m := (decodeAll c.decode width (k + 1) m).bind fun
    | x :: xs => if h : xs.length = k then some ⟨x, fun j => xs[j.val]'(by omega)⟩ else none
    | [] => none

theorem Codec.affine_back (c : Codec E) (width : Nat) (long : ∀ x, (c.encode x).length = width)
    (back : ∀ x, c.decode (c.encode x) = some x) (a : Affine E k) :
    (Codec.affine c width).decode ((Codec.affine c width).encode a) = some a := by
  have all := decodeAll_flatMap c width long back (a.const :: List.ofFn a.coeff)
  simp only [List.length_cons, List.length_ofFn] at all
  simp only [Codec.affine, all, Option.bind_some, List.length_ofFn, ↓reduceDIte, List.getElem_ofFn]

section masked
variable {I : Inputs} {p v : Party} [Add E] [Mul E] [Zero E] [OfNat E 1]

/-- The two numbers of round i's reply with their pads added. -/
def padded (slot : Fin n → Fin 2 → Fin k) (h : Fin k → E) (i : Fin n) (m : E × E) : E × E :=
  (m.1 + h (slot i 0), m.2 + h (slot i 1))

/-- Round i's two numbers as the verifier holds them. -/
def held (slot : Fin n → Fin 2 → Fin k) (i : Fin n) (m : E × E) : Affine E k × Affine E k :=
  (.received m.1 (slot i 0), .received m.2 (slot i 1))

/-- The lincheck's loop behind the pads: the prover's private input is its tables and its pads. -/
def maskedLincheckLoop (coin : Codec E) (width : Nat) (pair : Codec (E × E)) (claim : Codec (Affine E k))
    (request : Fin n → I p (((Nat → E) × (Nat → E)) × (Fin k → E))) (coins : Fin n → I v Message)
    (slot : Fin n → Fin 2 → Fin k) :=
  loop coin width pair claim request coins
    (fun i t rs => (lincheckReply n rs t.1.1 t.1.2).map (padded slot t.2 i))
    fun i c m r => update c (held slot i m) r

/-- The zerocheck's loop behind the pads. -/
def maskedZerocheckLoop [Inv E] (x : Fin n → E) (coin : Codec E) (width : Nat) (pair : Codec (E × E))
    (claim : Codec (Affine E k)) (request : Fin n → I p (((Nat → E) × (Nat → E)) × (Fin k → E)))
    (coins : Fin n → I v Message) (slot : Fin n → Fin 2 → Fin k) :=
  loop coin width pair claim request coins
    (fun i t rs => (zerocheckReply n x rs t.1.1 t.1.2).map (padded slot t.2 i))
    fun i c m r => zerocheckRound (x i) c (held slot i m) r

end masked

/-! ## Forms the masked checks add -/
section forms
variable [Add E] [Mul E] [Zero E] [OfNat E 1]

/-- A number sent in the clear, as a form in the pads: its constant alone. -/
def Affine.clear (y : E) : Affine E k := ⟨y, fun _ => 0⟩

/-- **The product row**: the equation that a product's claim is a·b, where a and b are numbers each received at one pad,
    a = a' + h_a and b = b' + h_b, written as the form a'b' + a'·h_b + b'·h_a + h_ab with h_ab the pad at `jab`. -/
def Product.row (jab : Fin k) (p : Product (Affine E k)) : Equation (Affine E k) :=
  (p.claim, ⟨p.a.const * p.b.const, fun i => p.a.const * p.b.coeff i + p.b.const * p.a.coeff i + if i = jab then 1 else 0⟩)

end forms

/-- **One equation routed through a number y sent in between**: its right side is y, and y is its left side. -/
def through {A : Type} (y : A) (e : Equation A) : Equation A × Equation A := ((e.2, y), (e.1, y))

end Constructions.FlockTyped
