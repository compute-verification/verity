module

public import constructions.Common.Matmul
public import verity.Layout
public import security.Proofs.Dataflow
public import evidence.Constructions.Accounting.Matmul
import Proofs.Pouw.PearlC.TileCheck8Words
meta import evidence.Constructions.Accounting.Matmul
meta import verity.Layout
meta import security.Proofs.Dataflow

@[expose] public section

/- Numerical reference tests for signed and floating-point arithmetic. Here a
   whole reference dot product acts on bit layouts. This fixture gives neither
   a finite gate implementation nor a cost for the reduction. -/
set_option autoImplicit false
namespace Constructions.Matmul.Programs
open Verity.Dataflow Verity.Dataflow.Layout
open Constructions.Common (Matrix)
open Constructions.Matmul Pouw
variable {m k n : Nat}

abbrev Dot (I O : Type) := (I → Bool) → O → Bool
abbrev eval {I O : Type} (f : Dot I O) := f
local infixr:25 " ⟶ " => Typed Dot String

variable {A B C : Type} [Layout A] [Layout B] [Layout C]

def referenceDot (f : (Fin k → A) → (Fin k → B) → C) : ((Fin k → A) × (Fin k → B)) ⟶ C :=
  .annotate "dot" (.prim (lift (Function.uncurry f)))

def product (f : (Fin k → A) → (Fin k → B) → C) :
    (Matrix A m k × Matrix B k n) ⟶ Matrix C m n :=
  (((referenceDot f).map n).map m).rewire fun (i,j,a) =>
    match a with
    | .inl (l,b) => .inl (i,l,b)
    | .inr (l,b) => .inr (l,j,b)

theorem product_correct (f : (Fin k → A) → (Fin k → B) → C)
    (x : Matrix A m k) (y : Matrix B k n) :
    (product f).run (m := Id) eval id (encode (x,y)) =
      encode (Constructions.Common.matmul f x y) := by
  funext ⟨i,j,b⟩
  have eq : (referenceDot f).run (m := Id) eval id (encode (x i,fun l => y l j)) =
      encode (f (x i) (fun l => y l j)) :=
    lift_encode (Function.uncurry f) (x i,fun l => y l j)
  rw [product, Program.run_rewire, Program.run_map, Program.run_map]
  refine Eq.trans ?_ (congrFun eq b)
  apply congrArg (fun z => (referenceDot f).run (m := Id) eval id z b)
  funext a
  cases a <;> rfl

-- Signed input words. D1 wraps the accumulator after each term.
def intDot (a b : Fin k → BitVec 8) : BitVec 32 :=
  BitVec.ofInt 32 (INT.dot k (BitVec.toInt ∘ a) (BitVec.toInt ∘ b))

def intMatmul : (Matrix (BitVec 8) m k × Matrix (BitVec 8) k n) ⟶ Matrix (BitVec 32) m n :=
  product intDot

private theorem bounded (f : Nat → Int) (d : Nat) :
    -2147483648 ≤ accW f d ∧ accW f d < 2147483648 := by
  cases d with
  | zero => simp [accW]
  | succ d =>
    rw [accW,wrap32]
    norm_num
    omega

private theorem signed (f : Nat → Int) (k : Nat) :
    (BitVec.ofInt 32 (accW f k)).toInt = accW f k := by
  have h := bounded f k
  rw [BitVec.toInt_ofInt, Int.bmod_eq_emod]
  norm_num
  split <;> omega

theorem int_reference (x : Matrix (BitVec 8) m k) (y : Matrix (BitVec 8) k n)
    (i : Fin m) (j : Fin n) :
    let out : Matrix (BitVec 32) m n :=
      decode (intMatmul.run (m := Id) eval id (encode (x,y)))
    (out i j).toInt = INT.mul (fun a b => (x a b).toInt) (fun a b => (y a b).toInt) i j := by
  dsimp only [intMatmul]
  rw [product_correct, decode_encode]
  unfold INT.mul Constructions.Common.matmul intDot INT.dot
  exact signed _ k

-- Pearl inputs are raw E4M3 codes. The result is a possibly absent FP32 word.
scoped instance fp8Layout : Layout Fp8Atom.Code :=
  via (fun x => BitVec.ofFin (w:=8) x) BitVec.toFin (fun _ => rfl)

-- The underlying type of an E4M3 code is Fin 256. An 8-bit signed word
-- can only cross this boundary through an explicit reinterpretation.
example (a : BitVec 8) : decode (encode a) = a := by
  fail_if_success have mixed : Wires Fp8Atom.Code = Wires (BitVec 8) := rfl
  exact decode_encode a

def fp8Dot (p : FP8.GroupSum) (a b : Fin k → Fp8Atom.Code) : Option (BitVec 32) :=
  (FP8.dot p a b).map (BitVec.ofNat 32)

def fp8Matmul (p : FP8.GroupSum) :
    (Matrix Fp8Atom.Code m k × Matrix Fp8Atom.Code k n) ⟶ Matrix (Option (BitVec 32)) m n :=
  product (fp8Dot p)

theorem fp8_reference (p : FP8.GroupSum)
    (x : Matrix Fp8Atom.Code m k) (y : Matrix Fp8Atom.Code k n) (i : Fin m) (j : Fin n) :
    let out : Matrix (Option (BitVec 32)) m n :=
      decode ((fp8Matmul p).run (m := Id) eval id (encode (x,y)))
    (out i j).map BitVec.toNat = Constructions.Common.matmul (FP8.dot p) x y i j := by
  dsimp only [fp8Matmul]
  rw [product_correct, decode_encode]
  unfold Constructions.Common.matmul fp8Dot FP8.dot
  split
  · generalize h : PearlC.PeelExactP.chainWordP? _ _ _ = v
    cases v with
    | none => rfl
    | some w =>
      have lt := PearlC.WholeCircuit.chainWordP?_lt h
      simpa using lt
  · rfl

def hopper : FP8.GroupSum := ⟨Fp8Atom.hopperE4m3K32, by decide⟩
def blackwell : FP8.GroupSum := ⟨PearlC.sm120E4m3, by decide⟩

-- Unsupported depths return an absent word on every output port.
example (a b : Fin 31 → Fp8Atom.Code) : fp8Dot hopper a b = none := by
  simp [fp8Dot, FP8.dot]

private def checkInt : Int :=
  let a : Matrix (BitVec 8) 1 2 := fun _ j => if j = 0 then 128 else 3
  let b : Matrix (BitVec 8) 2 1 := fun i _ => if i = 0 then 128 else 254
  let c : Matrix (BitVec 32) 1 1 :=
    decode (intMatmul.run (m := Id) eval id (encode (a,b)))
  (c 0 0).toInt

private def checkFP (p : FP8.GroupSum) (d : Nat) : Option Nat :=
  let a : Matrix Fp8Atom.Code 1 d := fun _ _ => 0x38
  let b : Matrix Fp8Atom.Code d 1 := fun _ _ => 0x40
  let c : Matrix (Option (BitVec 32)) 1 1 :=
    decode ((fp8Matmul p).run (m := Id) eval id (encode (a,b)))
  (c 0 0).map BitVec.toNat

#guard checkInt == 16378
#guard checkFP hopper 32 == some 0x42800000
#guard checkFP blackwell 32 == some 0x42800000
#guard checkFP hopper 31 == none
end Constructions.Matmul.Programs
