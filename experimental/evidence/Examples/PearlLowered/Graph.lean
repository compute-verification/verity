import evidence.Examples.TwoProducts.ArithmeticProofs
import constructions.PearlPlus.Correct

/-! The toy Pearl+ tile as a graph over two operations, and its salted form by `Dataflow.lower`. -/
set_option autoImplicit false
namespace PearlLowered
open Verity Verity.Dataflow Constructions.PearlPlus Constructions.PearlPlus.Toy

/-! `evalPure` on each combinator. -/
section Eval
variable {L : Nat → Type → Type} {V I J O X Y : Type}
  (c : ∀ {n K}, L n K → (Fin n → V) → K → V) (t : V → Bool)

theorem eval_rewire (p : PureGraph L I O) (f : I → J) (x : J → V) :
    evalPure c t (p.rewire f) x = evalPure c t p (x ∘ f) := foldM_rewire _ _ _ p f x

theorem eval_pipe (p : PureGraph L I J) (q : PureGraph L J O) (x : I → V) :
    evalPure c t (p.pipe q) x = evalPure c t q (evalPure c t p x) := foldM_pipe _ _ _ p q x

theorem eval_plug (p : PureGraph L I J) (q : PureGraph L (I ⊕ J) O) (x : I → V) :
    evalPure c t (p.plug q) x = evalPure c t q (Sum.elim x (evalPure c t p x)) := foldM_plug _ _ _ p q x

theorem eval_map (p : PureGraph L X Y) (n : Nat) (x : Fin n × X → V) (i : Fin n) (y : Y) :
    evalPure c t (p.map n) x (i, y) = evalPure c t p (fun a => x (i, a)) y :=
  foldM_map (Op := fun _ => Empty) (fun e => nomatch e) (fun f a => Thunk.pure (c f a))
    (fun _ b yes no => if t b then yes () else no ()) p n x i y
end Eval

/-- The source operations of a tile of depth k. The two row operations are the identity on the entries: each drops
    the blind, reduces modulo 2^16 and ignores its other arguments, which only the noise reads.
    `rowA`: the operand's root, the row. `rowB`: the root, the row's position, the row. `dot`: one cell. -/
inductive Op : Nat → Type → Type where
  | rowA (k : Nat) : Op (k+1+1) (Fin k)
  | rowB (k : Nat) : Op (k+1+1+1) (Fin k)
  | dot (k : Nat) : Op (k+k) Unit

abbrev Program := PureGraph Op
abbrev Word := BitVec 16

/-- A source wire: a word as it arrives, not reduced, or a word of the ring. -/
abbrev Val := Nat ⊕ Word
def Val.word : Val → Word := Sum.elim (BitVec.ofNat 16) id

def sum {k : Nat} (g : Fin k → Word) : Word := (List.ofFn g).sum

def plain : ∀ {n K}, Op n K → (Fin n → Val) → K → Val
  | _, _, .rowA _, x, l => .inr (x l.castSucc.succ).word
  | _, _, .rowB _, x, l => .inr (x l.castSucc.succ.succ).word
  | _, _, .dot k, x, _ => .inr (sum fun l : Fin k => (x (l.castAdd k)).word * (x (l.natAdd k)).word)

/-- One operation as a graph. -/
def one {L : Nat → Type → Type} {n : Nat} {K : Type} (op : L n K) : PureGraph L (Fin n) K :=
  .letMany op id (.ret Sum.inr)

/-- The wires of a tile's operands: the root, the rows of A, the positions in B and the rows there. -/
inductive Input (m n k : Nat) where
  | root
  | a (i : Fin m) (l : Fin (k+1))
  | col (j : Fin n)
  | b (j : Fin n) (l : Fin (k+1))

variable (m n k : Nat)
abbrev Rows := (Fin m × Fin k) ⊕ (Fin n × Fin k)

def argsA (i : Fin m) : Fin (k+1+1) → Input m n k := Fin.cases .root (.a i)
def argsB (j : Fin n) : Fin (k+1+1+1) → Input m n k := Fin.cases .root (Fin.cases (.col j) (.b j))

/-- Each row once. -/
def load : Program (Input m n k) (Rows m n k) :=
  (((one (.rowA k)).map m).rewire fun (i, t) => argsA m n k i t).plug
    ((((one (.rowB k)).map n).rewire fun (j, t) => .inl (argsB m n k j t)).plug
      (.ret (Sum.elim (.inl ∘ .inr) .inr)))

def argsDot (i : Fin m) (j : Fin n) : Fin (k+k) → Rows m n k :=
  Fin.addCases (fun l => .inl (i, l)) fun l => .inr (j, l)

/-- Every pair of a row of A and a row of B. -/
def cellsGraph : Program (Rows m n k) (Fin m × Fin n) :=
  ((((one (.dot k)).map n).map m).rewire fun (i, j, t) => argsDot m n k i j t).pipe
    (.ret fun (i, j) => (i, j, ()))

/-- **f as a graph.** -/
def tile : Program (Input m n k) (Fin m × Fin n) := (load m n k).pipe (cellsGraph m n k)

/-- A salted wire: the noised word, and what `denoise` takes off it. -/
structure Wire where
  shifted : Word
  correction : Word

def Wire.value (w : Wire) : Word := w.shifted - w.correction

abbrev Salted := Nat ⊕ Wire
def Salted.wire : Salted → Wire := Sum.elim (fun x => ⟨.ofNat 16 x, 0⟩) id
def Salted.raw : Salted → Nat := Sum.elim id fun w => w.value.toNat
def proj : Salted → Val := Sum.map id Wire.value

def noised (x : Salted) (noise : Nat) : Salted :=
  .inr ⟨x.wire.value + .ofNat 16 noise, .ofNat 16 noise⟩

abbrev Local (n : Nat) (K : Type) := (Fin n → Salted) → K → Salted

/-- **The salted operations.** The noise of a row of A is computed from the row on the operation's own arguments. -/
def salted (salt : Nat) : ∀ {n K}, Op n K → Local n K
  | _, _, .rowA _ => fun x l =>
      noised (x l.castSucc.succ) (noiseA salt (x 0).raw (List.ofFn fun i => (x i.succ).raw) l)
  | _, _, .rowB _ => fun x l =>
      noised (x l.castSucc.succ.succ) (noiseB salt (x 0).raw (x (0 : Fin _).succ).raw l)
  | _, _, .dot k => fun x _ =>
      let a := fun l : Fin k => (x (l.castAdd k)).wire
      let b := fun l : Fin k => (x (l.natAdd k)).wire
      .inr ⟨sum fun l => (a l).shifted * (b l).shifted,
        sum fun l => (a l).value * (b l).correction + (a l).correction * (b l).shifted⟩

def rule (salt : Nat) {n : Nat} {K : Type} (op : Op n K) : PureGraph Local (Fin n) K :=
  one (L := Local) (salted salt op)

variable {m n k} {I O : Type}
def evalF (p : Program I O) (x : I → Nat) : O → Val := evalPure plain (fun _ => false) p (.inl ∘ x)

/-- **g is f lowered**, on the same input wires. The salt is the rule's parameter. -/
def evalG (p : Program I O) (salt : Nat) (x : I → Nat) : O → Salted :=
  evalPure (fun f => f) (fun _ => false) (lower (rule salt) p) (.inl ∘ x)

/-- Every operation keeps the plain value: `denoise`, one operation at a time. -/
theorem sum_value (k : Nat) (a b : Fin k → Wire) :
    sum (fun l => (a l).shifted * (b l).shifted) -
        sum (fun l => (a l).value * (b l).correction + (a l).correction * (b l).shifted) =
      sum fun l => (a l).value * (b l).value := by
  unfold sum
  induction k with
  | zero => simp
  | succ k ih =>
    simp only [List.ofFn_succ, List.sum_cons]
    rw [← ih (fun l => a l.succ) fun l => b l.succ]
    have step (p q r s u v : Word) : p * q + u - ((p - r) * s + r * q + v) = (p - r) * (q - s) + (u - v) := by grind
    exact step ..

theorem word_proj (v : Salted) : (proj v).word = v.wire.value := by
  cases v <;> simp [proj, Val.word, Salted.wire, Wire.value]

theorem local_ok (salt : Nat) {n : Nat} {K : Type} (op : Op n K) (x : Fin n → Salted) :
    proj ∘ salted salt op x = plain op (proj ∘ x) := by
  cases op <;> funext l <;>
    simp only [Function.comp_apply, plain, salted, noised, word_proj, ← sum_value] <;>
    simp [proj, Wire.value, BitVec.add_sub_cancel]

/-- **y = f(x)** for every program over these operations, by `lower_project`. -/
theorem lowered_correct (p : Program I O) (salt : Nat) (x : I → Nat) :
    proj ∘ evalG p salt x = evalF p x :=
  lower_project (rule salt) plain (fun f => f) (fun _ => false) proj (fun op y => local_ok salt op y) p (.inl ∘ x)

/-- Lowering replaces what each operation computes: `lower_project` at the identity. -/
theorem evalG_eq (p : Program I O) (salt : Nat) (x : I → Nat) :
    evalG p salt x = evalPure (salted salt) (fun _ => false) p (.inl ∘ x) :=
  lower_project (V := Salted) (rule salt) (salted salt) (fun f => f) (fun _ => false) id (fun _ _ => rfl) p (.inl ∘ x)

section
variable {V : Type} (c : ∀ {n K}, Op n K → (Fin n → V) → K → V) (t : V → Bool)

theorem eval_load (x : Input m n k → V) :
    evalPure c t (load m n k) x =
      Sum.elim (fun (i, l) => c (.rowA k) (x ∘ argsA m n k i) l) fun (j, l) => c (.rowB k) (x ∘ argsB m n k j) l := by
  funext r
  rcases r with ⟨i, l⟩ | ⟨j, l⟩
  · simp only [load, eval_plug, eval_rewire]
    exact eval_map c t _ _ _ i l
  · simp only [load, eval_plug, eval_rewire]
    exact eval_map c t _ _ _ j l

theorem eval_cells (x : Rows m n k → V) (i : Fin m) (j : Fin n) :
    evalPure c t (cellsGraph m n k) x (i, j) = c (.dot k) (x ∘ argsDot m n k i j) () := by
  simp only [cellsGraph, eval_pipe, eval_rewire]
  exact (eval_map c t _ _ _ i (j, ())).trans (eval_map c t _ _ _ j ())
end

end PearlLowered
