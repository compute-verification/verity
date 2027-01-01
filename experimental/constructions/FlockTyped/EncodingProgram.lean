module

public import constructions.Common.MatrixProgram
public import constructions.FlockTyped.LincheckRound
public import constructions.FlockTyped.IOP

/-! Encoding is matrix multiplication. Rows of the left matrix are the
public evaluation points in the chosen basis. Columns of the right matrix
are lanes. Accumulate in the same order as the executable specification. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Encoding
open Verity.Circuit Arithmetic
open Shape (axis prod)
open scoped Program

/-- Matrix multiplication supplies the weights first. The code evaluates
the table entry times its weight, without assuming commutativity. -/
def inner (n : Nat) : Circuit ((vector n).sum (vector n)) Scalar :=
  .ret (.ofFn (fun j => Sum.elim (fun i => .inr (i,0)) (fun i => .inl (i,0)) j)) ≫
    Linear.innerProduct n

abbrev Basis (lv : Level) := matrix (2^lv.d) (2^lv.cols)
abbrev Table (lv : Level) := matrix (2^lv.cols) (2^lv.lanes)
abbrev Code (lv : Level) := matrix (2^lv.d) (2^lv.lanes)

def encode (lv : Level) : Circuit ((Basis lv).sum (Table lv)) (Code lv) :=
  Program.matmul (inner (2^lv.cols))

variable {E : Type} [Zero E] [Add E] [Mul E]

def dot {n : Nat} (w x : Fin n → E) :=
  (List.finRange n).foldl (fun s i => s + x i * w i) 0

theorem inner_eq (n : Nat) (w x : Fin n → E) :
    run (inner n) (Sum.elim (row w) (row x)) = fun _ => dot w x := by
  unfold inner run
  rw [Program.run_seq,Program.run_ret]
  refine Eq.trans ?_ (Linear.innerProduct_eq n x w)
  apply congrArg (fun v => (Linear.innerProduct n).run eval (fun _ => false) v)
  funext j
  simp only [Program.feed,Function.comp_apply,Wiring.get_ofFn]
  cases j <;> rfl

variable [OfNat E 1] [Inv E] (ω : Nat → E)

def weights (lv : Level) : Common.Matrix E (2^lv.d) (2^lv.cols) :=
  let sv := svTable ω (lv.cols+1)
  fun i => let w := xhatTable ω sv lv.cols i.val
           fun j => w.fn j.val

def lanes (lv : Level) (g : Nat → E) : Common.Matrix E (2^lv.cols) (2^lv.lanes) :=
  fun i j => g (i.val * 2^lv.lanes + j.val)

def inputs (lv : Level) (g : Nat → E) : ((Basis lv).sum (Table lv)).Pos → E :=
  Sum.elim (Verity.Circuit.entries (weights ω lv)) (Verity.Circuit.entries (lanes lv g))

def readRow {A : Type} (unpack : E → A) (lv : Level) (out : (Code lv).Pos → E)
    (i : Fin (2^lv.d)) : List A :=
  List.ofFn fun j => unpack (out (i,j,0))

theorem encode_eq {A : Type} (unpack : E → A) (lv : Level) (g : Nat → E) (i : Fin (2^lv.d)) :
    readRow unpack lv (run (encode lv) (inputs ω lv g)) i = codeRow ω unpack lv g i.val := by
  unfold encode run inputs
  rw [Program.matmul_correct dot (inner_eq (2^lv.cols))]
  have idx (n : Nat) : List.range n = (List.finRange n).map Fin.val := by
    apply List.ext_getElem <;> simp
  apply List.ext_getElem
  · simp [readRow,codeRow]
  intro j hj hj'
  simp [readRow,codeRow,Verity.Circuit.entries,Common.matmul,dot,idx,List.foldl_map,weights,lanes]

def codeword (packing : Packing E) (lv : Level) (g : Nat → E) : IOP.Codeword :=
  let y := run (encode lv) (inputs ω lv g)
  List.ofFn (readRow packing.bit lv y)

theorem codeword_eq (packing : Packing E) :
    codeword ω packing = IOP.encode packing ω := by
  funext lv g
  apply List.ext_getElem
  · simp [codeword,IOP.encode]
  intro i hi hj
  simp only [codeword,List.length_ofFn] at hi
  simpa [codeword,IOP.encode] using encode_eq ω packing.bit lv g ⟨i,hi⟩

variable [Extension E]

/-- Substitution preserves the whole IOP transcript, before any choice
of hash or salt. This includes every level of both repetitions. -/
theorem prove_eq (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E)
    (packing : Packing E) (low : E → Nat) (S : Constraints) (z : FlockTyped.Table S)
    (c : SessionCoins E S) (sch : List Level) :
    IOP.prove lagrange skip pinned packing ω low S z c sch (codeword ω packing) =
    IOP.prove lagrange skip pinned packing ω low S z c sch := by
  rw [codeword_eq]

end Constructions.FlockTyped.Encoding
