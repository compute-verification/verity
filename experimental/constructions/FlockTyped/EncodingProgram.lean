module

public import constructions.Common.MatrixProgram
public import constructions.FlockTyped.Arithmetic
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

def step : Circuit (Scalar.sum Pair) Pair :=
  program (s,w,x) do
    let t ← mul (x,w)
    let y ← add (s,t)
    return (y,y)

def inner (n : Nat) : Circuit ((vector n).sum (vector n)) Scalar :=
  program inputs do
    let start ← zero _ inputs
    let pairs ← (.ret (.ofFn fun (i,q) => Sum.map (i,·) (i,·) q) :
      Circuit ((vector n).sum (vector n)) (prod (axis n) Pair)) inputs
    let (s,unused) ← Program.scan n step (start,pairs)
    return s

abbrev Basis (lv : Level) := matrix (2^lv.d) (2^lv.cols)
abbrev Table (lv : Level) := matrix (2^lv.cols) (2^lv.lanes)
abbrev Code (lv : Level) := matrix (2^lv.d) (2^lv.lanes)

def encode (lv : Level) : Circuit ((Basis lv).sum (Table lv)) (Code lv) :=
  Program.matmul (inner (2^lv.cols))

variable {E : Type} [Zero E] [Add E] [Mul E]

def dot {n : Nat} (w x : Fin n → E) :=
  (List.finRange n).foldl (fun s i => s + x i * w i) 0

theorem step_eq (s w x : E) :
    run step (Sum.elim (fun _ => s) (Sum.elim (fun _ => w) (fun _ => x))) ∘ Sum.inl =
      fun _ => s + x*w := by
  funext i
  simp only [step,run,Program.run_let,Program.run_ret,Program.feed,Function.comp_apply]
  simp -index [← run.eq_def,runAdd,runMul]

theorem inner_eq (n : Nat) (w x : Fin n → E) :
    run (inner n) (Sum.elim (row w) (row x)) = fun _ => dot w x := by
  let pair := fun i => Sum.elim (fun _ : Fin 1 => w i) (fun _ : Fin 1 => x i)
  have h := Program.run_scan_foldl (eval := @eval E _ _ _) (test := fun _ => false)
    step (fun s _ => s) pair (fun s i => s + x i * w i)
    (fun s i => step_eq s (w i) (x i)) (List.finRange n) 0
  simp only [List.get_eq_getElem,List.getElem_finRange] at h
  have cast (k : Nat) (e : k = (List.finRange n).length) :
      (Program.scan k step).run (@eval E _ _ _) (fun _ => false)
        (Sum.elim (fun _ => 0) fun (i,j) => pair (Fin.cast (e.trans List.length_finRange) i) j) ∘ Sum.inl =
      fun _ => dot w x := by
    subst k
    exact h
  unfold inner run
  erw [Program.run_let,Program.run_let,Program.run_let,Program.run_ret,Program.inputs_right,Program.inputs_left,Program.inputs_id,Program.inputs_pair]
  simp only [Program.inputs_left,Program.inputs_right,Program.inputs_id,Sum.elim_inl,Sum.elim_inr]
  refine Eq.trans ?_ (cast n List.length_finRange.symm)
  apply congrArg (fun y => (Program.scan n step).run eval (fun _ => false) y ∘ Sum.inl)
  funext q
  rcases q with j | ⟨i,j⟩
  · exact runZero _ j
  · cases j <;> simp [Program.run_ret,Program.feed,pair,row]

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
