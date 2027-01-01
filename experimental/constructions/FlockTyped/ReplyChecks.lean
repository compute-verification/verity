module

public import constructions.FlockTyped.Nested

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Frame
open Verity Verity.Circuit Rounds
open Shape (axis)
open scoped Program

local notation "Bit" => (axis 1)

abbrev Check := (n : Nat) → Program BoolGate (buffer n) Bit

/-- For an isolated field it suffices to read the last required delivery
flag and the first forbidden one. The empty field has no required flag. -/
def checkWidth (w : Nat) : Check := fun n =>
  let stop : Program BoolGate (buffer n) Bit :=
    .ret (.ofFn fun _ => source flag w) ≫ .prim .not
  match w with
  | 0 => stop
  | k+1 => .branch (source flag k) stop (.ret (.left _ (.id _)))

theorem checkWidth_eq (w n : Nat) (m : Message) (fit : m.length ≤ n) :
    (checkWidth w n).run @BoolGate.eval id (delivered n m) 0 = decide (m.length = w) := by
  have atFlag (i : Nat) : delivered n m (source flag i) = decide (i < m.length) := by
    unfold source
    split
    · rfl
    · simp [delivered, input, show ¬ i < m.length by omega]
  have stop (i : Nat) :
      ((Program.ret (.ofFn fun _ => source flag i) ≫ Program.prim BoolGate.not) :
        Program BoolGate (buffer n) Bit).run @BoolGate.eval id (delivered n m) 0 =
        decide (m.length ≤ i) := by
    rw [Program.run_seq, Program.run_ret, Program.run_prim]
    simp only [BoolGate.eval, Program.feed, Function.comp_apply]
    erw [Wiring.get_ofFn, atFlag]
    apply Bool.eq_iff_iff.mpr
    simp
  cases w with
  | zero => simpa [checkWidth] using stop 0
  | succ k =>
    simp only [checkWidth, Program.run_branch, atFlag, id_eq, decide_eq_true_eq]
    by_cases h : k < m.length
    · rw [ite_eq_left h, stop]
      exact decide_eq_decide.mpr (by omega)
    · rw [ite_eq_right h, Program.run_ret, Program.inputs_left, Program.inputs_id,
        decide_eq_false (by omega : m.length ≠ k + 1)]
      rfl

def consume : List Check → List Message → Option (List Message)
  | [], ms => some ms
  | _ :: _, [] => none
  | p :: ps, m :: ms =>
    if (p m.length).run @BoolGate.eval id (delivered m.length m) 0 then consume ps ms else none

theorem consume_append (a b : List Check) (ms : List Message) :
    consume (a ++ b) ms = (consume a ms).bind (consume b) := by
  induction a generalizing ms with
  | nil => rfl
  | cons p ps ih =>
    cases ms with
    | nil => rfl
    | cons m ms =>
      simp only [List.cons_append, consume]
      split <;> simp [ih]

def buffers : List Nat → Shape
  | [] => axis 0
  | n :: ns => (buffer n).sum (buffers ns)

def deliveries : (ms : List Message) → (buffers (ms.map List.length)).Pos → Bool
  | [] => Fin.elim0
  | m :: ms => Sum.elim (delivered m.length m) (deliveries ms)

def verdict (I : Shape) (b : Bool) : Program BoolGate I Bit :=
  .ret (.ofFn Fin.elim0) ≫ .prim (.const b)

theorem verdict_eq (I : Shape) (b : Bool) (x : I.Pos → Bool) :
    (verdict I b).run @BoolGate.eval id x 0 = b := by
  rw [verdict, Program.run_seq, Program.run_prim]
  rfl

def fieldCount (n : Nat) (O : Shape) (out : (fieldsOutput n O).Pos → Bool) : Option Nat :=
  if out (.inr (.inl 0)) then none
  else some (unpack (buffer n) (n.log2+1) (out ∘ Sum.inl)).1

def checkCount (O : Shape) : (k c : Nat) → Program BoolGate (result O k) Bit
  | 0, c => verdict _ (decide (c = 0))
  | k+1, c =>
    if c < 2^k then
      .branch (.inl 0) (verdict _ false) (.ret (.right _ (.id _)) ≫ checkCount O k c)
    else
      .branch (.inl 0) (.ret (.right _ (.id _)) ≫ checkCount O k (c - 2^k)) (verdict _ false)

theorem unpack_lt (O : Shape) (k : Nat) (x : (result O k).Pos → Bool) :
    (unpack O k x).1 < 2^k := by
  induction k with
  | zero => exact Nat.zero_lt_one
  | succ k ih =>
    have h := ih (x ∘ Sum.inr)
    rw [unpack, Nat.pow_succ]
    dsimp only
    split <;> omega

theorem checkCount_eq (O : Shape) (k c : Nat) (x : (result O k).Pos → Bool) :
    (checkCount O k c).run @BoolGate.eval id x 0 = decide ((unpack O k x).1 = c) := by
  induction k generalizing c with
  | zero => simp [checkCount, verdict_eq, unpack, eq_comm]
  | succ k ih =>
    have h := unpack_lt O k (fun i => x (.inr i))
    apply Bool.eq_iff_iff.mpr
    rw [checkCount, unpack]
    change ((Bit).sum (result O k)).Pos → Bool at x
    split <;> simp only [result, Program.run_branch, id_eq, decide_eq_true_eq] <;>
      split <;> simp [Program.run_seq, Program.run_ret, Program.inputs_right,
        Program.inputs_id, verdict_eq, ih, Function.comp_def] <;> omega

def checkFields (n : Nat) (O : Shape) (c : Nat) : Program BoolGate (fieldsOutput n O) Bit :=
  .branch (.inr (.inl 0)) (verdict _ false)
    (.ret (.left _ (.id _)) ≫ checkCount (buffer n) (n.log2+1) c)

theorem checkFields_eq (n : Nat) (O : Shape) (c : Nat) (x : (fieldsOutput n O).Pos → Bool) :
    (checkFields n O c).run @BoolGate.eval id x 0 = decide (fieldCount n O x = some c) := by
  simp only [checkFields, fieldCount, Program.run_branch, id_eq]
  split <;> simp [verdict_eq, Program.run_seq, Program.run_ret, Program.inputs_left,
    Program.inputs_id, checkCount_eq, Function.comp_def]

def both {I J : Shape} (p : Program BoolGate I Bit) (q : Program BoolGate J Bit) :
    Program BoolGate (I.sum J) Bit :=
  .let p (.left _ (.id _))
    (.branch (.inr 0) (.ret (.left _ (.right _ (.id _))) ≫ q) (.ret (.right _ (.id _))))

theorem both_eq {I J : Shape} (p : Program BoolGate I Bit) (q : Program BoolGate J Bit)
    (x : I.Pos → Bool) (y : J.Pos → Bool) :
    (both p q).run @BoolGate.eval id (Sum.elim x y) 0 =
      (p.run @BoolGate.eval id x 0 && q.run @BoolGate.eval id y 0) := by
  simp only [both, Program.run_let, Program.inputs_left, Program.inputs_id, Program.run_branch,
    Sum.elim_inr, id_eq, Sum.elim_inl]
  by_cases h : p.run @BoolGate.eval id x 0 = true <;> simp [h, Program.run_seq, Program.run_ret, Program.inputs_left, Program.inputs_right,
    Program.inputs_id]

def checkAll : List Check → (ns : List Nat) → Program BoolGate (buffers ns) Bit
  | [], [] => verdict _ true
  | [], _ :: _ => verdict _ false
  | _ :: _, [] => verdict _ false
  | p :: ps, n :: ns => both (p n) (checkAll ps ns)

theorem checkAll_eq (ps : List Check) (ms : List Message) :
    (checkAll ps (ms.map List.length)).run @BoolGate.eval id (deliveries ms) 0 =
      decide (consume ps ms = some []) := by
  induction ps generalizing ms with
  | nil =>
    cases ms with
    | nil => exact verdict_eq _ true _
    | cons m ms => exact verdict_eq _ false _
  | cons p ps ih =>
    cases ms with
    | nil => exact verdict_eq _ false _
    | cons m ms =>
      change (both (p m.length) (checkAll ps (ms.map List.length))).run @BoolGate.eval id
        (Sum.elim (delivered m.length m) (deliveries ms)) 0 = _
      rw [both_eq, ih, consume]
      split <;> simp_all

def runCheck {I : Shape} (p : Program BoolGate I Bit) (x : I.Pos → Bool) : Bool :=
  match Program.deserialize (Op := BoolGate) (I := I) (O := Bit) p.serialize with
  | none => false
  | some q => q.run @BoolGate.eval id x 0

theorem runCheck_eq {I : Shape} (p : Program BoolGate I Bit) (x : I.Pos → Bool) :
    runCheck p x = p.run @BoolGate.eval id x 0 := by
  simp only [runCheck, Program.deserialize_serialize]

theorem runCheck_both {I J : Shape} (p : Program BoolGate I Bit) (q : Program BoolGate J Bit)
    (x : I.Pos → Bool) (y : J.Pos → Bool) :
    runCheck (both p q) (Sum.elim x y) = (runCheck p x && runCheck q y) := by
  rw [runCheck_eq, both_eq, runCheck_eq, runCheck_eq]

def validate (ps : List Check) (ms : List Message) : Bool :=
  runCheck (checkAll ps (ms.map List.length)) (deliveries ms)

theorem validate_eq (ps : List Check) (ms : List Message) :
    validate ps ms = decide (consume ps ms = some []) := by
  rw [validate, runCheck_eq, checkAll_eq]

def validateWith {I : Shape} (p : Program BoolGate I Bit) (x : I.Pos → Bool)
    (ps : List Check) (ms : List Message) : Bool :=
  runCheck (both p (checkAll ps (ms.map List.length))) (Sum.elim x (deliveries ms))

theorem validateWith_eq {I : Shape} (p : Program BoolGate I Bit) (x : I.Pos → Bool)
    (ps : List Check) (ms : List Message) :
    validateWith p x ps ms = (runCheck p x && validate ps ms) :=
  runCheck_both p (checkAll ps (ms.map List.length)) x (deliveries ms)

theorem validate_cons (p : Check) (ps : List Check) (m : Message) (ms : List Message) :
    validate (p :: ps) (m :: ms) =
      ((p m.length).run @BoolGate.eval id (delivered m.length m) 0 && validate ps ms) := by
  rw [validate_eq, consume, validate_eq]
  split <;> simp_all

/-- Run the continuation on the very same input wires, only on successful parsing. -/
def guardInput {I : Shape} (p q : Program BoolGate I Bit) : Program BoolGate I Bit :=
  .let p (.id _) (.branch (.inr 0) (.ret (.left _ (.id _)) ≫ q) (.ret (.right _ (.id _))))

theorem guardInput_eq {I : Shape} (p q : Program BoolGate I Bit) (x : I.Pos → Bool) :
    runCheck (guardInput p q) x = (runCheck p x && runCheck q x) := by
  simp only [runCheck_eq, guardInput, Program.run_let, Program.inputs_id,
    Program.run_branch, Sum.elim_inr, id_eq]
  by_cases h : p.run @BoolGate.eval id x 0 = true <;>
    simp [h, Program.run_seq, Program.run_ret, Program.inputs_left, Program.inputs_right, Program.inputs_id]

def listSize (n : Nat) (x : (buffer n).Pos → Bool) : Option Nat :=
  let p := withLength (n := n) (O := buffer n) (.ret (.id _))
  (decode n (buffer n) (p.run @BoolGate.eval id x)).map Prod.fst

def checkSize (n c : Nat) : Program BoolGate (buffer n) Bit :=
  withLength (n := n) (O := buffer n) (.ret (.id _)) ≫
    guardInput (.ret (strip (cursor n) (n.log2+1)) ≫ .ret (.left _ (.id _)) ≫ .prim .not)
      (checkCount (cursor n) (n.log2+1) c)

theorem checkSize_eq (n c : Nat) (x : (buffer n).Pos → Bool) :
    (checkSize n c).run @BoolGate.eval id x 0 = decide (listSize n x = some c) := by
  have bothChecks := @guardInput_eq
  simp only [runCheck_eq] at bothChecks
  simp only [checkSize, Program.run_seq, bothChecks, Program.run_ret, strip_eq,
    Program.inputs_left, Program.inputs_id, Program.run_prim, BoolGate.eval, checkCount_eq,
    listSize, decode]
  split <;> simp_all

def batchShape (n roots queries : Nat) :
    Program BoolGate ((fieldsOutput n (buffer n)).sum ((buffer n).sum
      ((buffer n).sum (buffer n)))) (Shape.axis 1) :=
  let size := checkSize n queries
  both (checkFields n (buffer n) roots) (both size (both size size))

def batchFits {n : Nat} (roots queries : Nat) (cap : (fieldsOutput n (buffer n)).Pos → Bool)
    (rows salts paths : (buffer n).Pos → Bool) : Bool :=
  runCheck (batchShape n roots queries) (Sum.elim cap (Sum.elim rows (Sum.elim salts paths)))

theorem batchFits_eq {n : Nat} (roots queries : Nat) (cap : (fieldsOutput n (buffer n)).Pos → Bool)
    (rows salts paths : (buffer n).Pos → Bool) :
    batchFits (n := n) roots queries cap rows salts paths = true ↔
      fieldCount n (buffer n) cap = some roots ∧ listSize n rows = some queries ∧
      listSize n salts = some queries ∧ listSize n paths = some queries := by
  simp -index only [batchFits, batchShape, runCheck_eq, both_eq, checkFields_eq, checkSize_eq,
    Bool.and_eq_true, decide_eq_true_eq]

end Constructions.FlockTyped.Frame
