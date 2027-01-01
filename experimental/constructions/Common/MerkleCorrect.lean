module

public import constructions.Common.MerkleLookup
public import verity.protocols.Exact
public import verity.runtime.Circuit

/-! A single tree suffices for any subsequent choice of address. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.Common.Merkle
open Verity.Circuit
open Shape (axis)

variable {Op : Nat → Type} [GateCodec Op] {D R : Shape} {V : Type}
  (eval : ∀ {n}, Op n → (Fin n → V) → V) (test : V → Bool)
  (flag : Bool → V) (ok : ∀ b, test (flag b) = b)
  (leaf : Program Op R D) (hash : Program Op (D.sum D) D)

theorem flatten_eq (c k : Nat) (f : Nat → R.Pos → V) :
    (flatten (Op := Op) R c k).run eval test (layer (count (count 1 c) k) f) =
      layer (count 1 (c+k)) f := by
  have changeSize (n m : Nat) (e : n = m) (w : (Layer R n).width = (Layer R m).width) :
      (Program.ret (Op := Op) (Wiring.reshape (Layer R n) (Layer R m) w)).run
        eval test (layer n f) = layer m f := by
    subst m
    erw [Program.run_ret,Program.inputs_id]
  apply changeSize
  simp [count_eq,Nat.pow_add]

def pairUp (f : Nat → D.Pos → V) (i : Nat) :=
  combine hash eval test (f (2*i)) (f (2*i+1))

theorem parents_layer (n : Nat) (f : Nat → D.Pos → V) :
    (parents hash n).run eval test (layer (n*2) f) = layer n (pairUp eval test hash f) := by
  funext ⟨i,j⟩
  exact parents_eq hash eval test n _ i j

def rootAt : Nat → (Nat → D.Pos → V) → Nat → D.Pos → V
  | 0,f => f
  | k+1,f => rootAt k (pairUp eval test hash f)

def build (c k : Nat) (f : Nat → D.Pos → V) :=
  (buildLayers hash c k).run eval test (layer (count (count 1 c) k) f)

theorem build_step (c k : Nat) (f : Nat → D.Pos → V) :
    build eval test hash c (k+1) f =
      let next := build eval test hash c k (pairUp eval test hash f)
      Sum.elim (Sum.elim (layer (count (count 1 c) (k+1)) f) (next ∘ Sum.inl)) (next ∘ Sum.inr) := by
  unfold build
  rw [buildLayers]
  erw [Program.run_let,Program.run_let,Program.run_ret]
  erw [Program.inputs_pair,Program.inputs_pair,Program.inputs_id]
  simp only [Program.inputs_left,Program.inputs_right,Program.inputs_id,Sum.elim_inl,Sum.elim_inr]
  erw [parents_layer eval test hash (count (count 1 c) k) f]
  rfl

theorem build_cap (c k : Nat) (f : Nat → D.Pos → V) :
    build eval test hash c k f ∘ Sum.inr = layer (count 1 c) (rootAt eval test hash k f) := by
  induction k generalizing f with
  | zero =>
    unfold build
    erw [buildLayers,Program.run_ret,Program.inputs_pair,Program.inputs_id]
    rfl
  | succ k ih =>
    rw [build_step]
    exact ih _

def branchAt : (k : Nat) → (Nat → D.Pos → V) → Nat → Fin k → D.Pos → V
  | 0,_,_ => Fin.elim0
  | k+1,f,i => Fin.cases (f (2*(i/2) + (!(decide (i%2 ≠ 0))).toNat))
      (branchAt k (pairUp eval test hash f) (i/2))

include ok in
theorem path_eq (c k i : Nat) (hi : i < 2^(c+k)) (f : Nat → D.Pos → V) :
    (path (Op := Op) D c k).run eval test
      (Sum.elim (build eval test hash c k f ∘ Sum.inl) (address flag (c+k) i)) =
    fun (j,t) => branchAt eval test hash k f i j t := by
  induction k generalizing f i with
  | zero => funext ⟨j,_⟩; exact Fin.elim0 j
  | succ k ih =>
    have lt : i/2 < 2^(c+k) := by rw [← Nat.add_assoc,Nat.pow_succ] at hi; omega
    rw [path,build_step]
    erw [Program.run_let,Program.run_let,Program.run_let,Program.run_let,
      Program.run_let,Program.run_let,Program.run_let,Program.run_ret]
    simp only [Layers,Program.run_ret,Program.inputs_pair,Program.inputs_left,
      Program.inputs_right,Program.inputs_id,Sum.elim_inl,Sum.elim_inr,Function.comp_apply]
    erw [Program.inputs_left,Program.inputs_id]
    simp only [Sum.elim_inl]
    erw [split_eq eval test flag (c+k) i]
    simp only [Sum.elim_inl,Sum.elim_inr]
    erw [halve_eq eval test flag ok (count (count 1 c) k) f (decide (i%2 ≠ 0)) true]
    rw [flatten_eq eval test]
    erw [lookup_eq eval test flag ok (c+k) (i/2) lt,ih (i/2) lt (pairUp eval test hash f)]
    funext ⟨j,t⟩
    cases j using Fin.cases <;> simp [Program.feed,branchAt]


theorem climb_branch (k i : Nat) (f : Nat → D.Pos → V) :
    climb (combine hash eval test) (f i) i (List.ofFn (branchAt eval test hash k f i)) =
      rootAt eval test hash k f (i >>> k) := by
  induction k generalizing i f with
  | zero => simp [climb,rootAt]
  | succ k ih =>
    rw [List.ofFn_succ,climb,rootAt,Nat.shiftRight_succ_inside]
    simp only [branchAt,Fin.cases_zero,Fin.cases_succ]
    have first : (if i%2 = 0 then
        combine hash eval test (f i) (f (2*(i/2) + (!(decide (i%2 ≠ 0))).toNat))
      else combine hash eval test (f (2*(i/2) + (!(decide (i%2 ≠ 0))).toNat)) (f i)) =
        pairUp eval test hash f (i/2) := by
      by_cases h : i%2 = 0
      · simp [h,pairUp,show 2*(i/2) = i by omega]
      · simp [h,pairUp,show 2*(i/2)+1 = i by omega]
    rw [first]
    exact ih (i/2) _

include ok in
theorem answerProgram_eq (c k i : Nat) (hi : i < 2^(c+k)) (r : Nat → R.Pos → V)
    (f : Nat → D.Pos → V) :
    (answerProgram (Op := Op) R D c k).run eval test
      (Sum.elim (layer (count (count 1 c) k) r) (Sum.elim
        (build eval test hash c k f ∘ Sum.inl) (address flag (c+k) i))) =
      Sum.elim (r i) (fun (j,t) => branchAt eval test hash k f i j t) := by
  simp only [answerProgram,Program.run_let,Program.run_ret,Program.inputs_pair,
    Program.inputs_left,Program.inputs_right,Program.inputs_id,Sum.elim_inl,Sum.elim_inr]
  erw [flatten_eq eval test c k r,lookup_eq eval test flag ok (c+k) i hi r,
    path_eq eval test flag ok hash c k i hi f]

theorem prepare_eq (c k : Nat) (r : Nat → R.Pos → V) :
    (prepare leaf hash c k).run eval test (layer (count (count 1 c) k) r) =
      build eval test hash c k (fun i => leaf.run eval test (r i)) := by
  unfold prepare build
  rw [Program.run_seq]
  apply congrArg (fun x => (buildLayers hash c k).run eval test x)
  funext ⟨i,j⟩
  erw [Program.run_map leaf _ _ i j]
  rfl

include ok in
/-- With a tree fixed before the address, the prover returns precisely
that row, and the verifier compares its reconstructed digest with itself. -/
theorem read_after_commit (equal : Program Op (D.sum D) (axis 1))
    (refl : ∀ d, equal.run eval test (Sum.elim d d) = fun _ => flag true)
    (c k : Nat) (r : Nat → R.Pos → V) (i : Nat) (hi : i < 2^(c+k)) :
    let rows := layer (count (count 1 c) k) r
    let tree := (prepare leaf hash c k).run eval test rows
    let bits := address flag (c+k) i
    let answer := (answerProgram (Op := Op) R D c k).run eval test
      (Sum.elim rows (Sum.elim (tree ∘ Sum.inl) bits))
    answer ∘ Sum.inl = r i ∧
      (checkProgram leaf hash equal c k).run eval test
        (Sum.elim (tree ∘ Sum.inr) (Sum.elim bits answer)) = fun _ => flag true := by
  have lt : i >>> k < 2^c := by
    rw [Nat.shiftRight_eq_div_pow]
    rw [Nat.pow_add] at hi
    exact (Nat.div_lt_iff_lt_mul (Nat.pow_pos (by decide))).mpr hi
  dsimp only
  rw [prepare_eq,answerProgram_eq eval test flag ok hash c k i hi,build_cap]
  refine ⟨rfl,?_⟩
  rw [checkProgram_eq eval test flag ok hash leaf equal c k i lt]
  let f := fun i => leaf.run eval test (r i)
  erw [climb_branch eval test hash k i f,refl]

include ok in
/-- For a supplied row and path of the prescribed widths, a positive
decision means exactly that hashing them gives the addressed digest. -/
theorem check_iff (equal : Program Op (D.sum D) (axis 1))
    (exactEq : ∀ x y, test (equal.run eval test (Sum.elim x y) 0) = true ↔ x = y)
    (c k i : Nat) (hi : i >>> k < 2^c)
    (cap : Nat → D.Pos → V) (row : R.Pos → V) (s : Fin k → D.Pos → V) :
    test ((checkProgram leaf hash equal c k).run eval test
      (Sum.elim (layer (count 1 c) cap) (Sum.elim (address flag (c+k) i)
        (Sum.elim row (fun (j,t) => s j t)))) 0) = true ↔
    climb (combine hash eval test) (leaf.run eval test row) i (List.ofFn s) = cap (i >>> k) := by
  rw [checkProgram_eq eval test flag ok hash leaf equal c k i hi cap row s]
  exact exactEq _ _

variable {A : Type} (encode : A → D.Pos → V)

/-- Check the full address before truncating it to the circuit's input width.
A failed conversion of either digest vector rejects the proof. -/
def checkInputs {c k : Nat}
    (check : Program Op ((Cap D c).sum ((axis (c+k)).sum (Proof R D k))) (axis 1)) (i : Nat)
    (cap : Option (Fin (count 1 c) → D.Pos → V)) (row : R.Pos → V)
    (path : Option (Fin k → D.Pos → V)) : Bool :=
  i >>> k < 2^c &&
    match cap, path with
    | some roots, some siblings =>
      test (check.run eval test (Sum.elim (fun (j,t) => roots j t)
        (Sum.elim (address flag (c+k) i) (Sum.elim row (fun (j,t) => siblings j t)))) 0)
    | _, _ => false

/-- Reuse one verifier for any number of answers. Check the address
before converting it to bits, and require both lists to fit exactly. -/
def checkListWith {c k : Nat}
    (check : Program Op ((Cap D c).sum ((axis (c+k)).sum (Proof R D k))) (axis 1)) (i : Nat)
    (cap : List A) (row : R.Pos → V) (path : List A) : Bool :=
  checkInputs eval test flag check i
    ((Verity.decodeExact (count 1 c) cap).map (encode ∘ ·)) row
    ((Verity.decodeExact k path).map (encode ∘ ·))

/-- Specialize the list reader to the verifier for a particular tree. -/
def checkList (equal : Program Op (D.sum D) (axis 1)) (c k i : Nat)
    (cap : List A) (row : R.Pos → V) (path : List A) : Bool :=
  checkListWith eval test flag encode (checkProgram leaf hash equal c k) i cap row path

include ok in
/-- The list verifier and the circuit agree even on dishonest answers.
Only the encoding and local operations need proofs. No tree or honestly
generated path is required. -/
theorem checkList_iff [DecidableEq A] (equal : Program Op (D.sum D) (axis 1))
    (exactEq : ∀ x y, test (equal.run eval test (Sum.elim x y) 0) = true ↔ x = y)
    (faithful : ∀ x y, encode x = encode y → x = y)
    (node : A → A → A)
    (parent : ∀ x y, combine hash eval test (encode x) (encode y) = encode (node x y))
    (c k i : Nat) (cap : List A) (row : R.Pos → V) (x : A) (path : List A)
    (digest : leaf.run eval test row = encode x) :
    checkList eval test flag leaf hash encode equal c k i cap row path = true ↔
      cap.length = 2^c ∧ opensAt node cap k i x path = true := by
  have climb_map (a : A) (j : Nat) (p : List A) :
      climb (combine hash eval test) (encode a) j (p.map encode) = encode (climb node a j p) := by
    induction p generalizing j a with
    | nil => rfl
    | cons b p ih =>
      rw [List.map_cons,climb,climb]
      split <;> rw [parent,ih]
  unfold checkList checkListWith checkInputs opensAt
  cases hc : Verity.decodeExact (count 1 c) cap with
  | none =>
    have wrong := Verity.decodeExact_eq_none_iff.mp hc
    simp [count_eq] at wrong
    simp [wrong]
  | some roots =>
    rw [Verity.decodeExact_eq_some_iff] at hc
    subst cap
    cases hp : Verity.decodeExact k path with
    | none => simp [Verity.decodeExact_eq_none_iff.mp hp]
    | some siblings =>
      rw [Verity.decodeExact_eq_some_iff] at hp
      subst path
      have size : count 1 c = 2^c := by simp [count_eq]
      by_cases hi : i >>> k < 2^c
      · have bound : i >>> k < count 1 c := by omega
        let atRoot := fun j => if h : j < count 1 c then encode (roots ⟨j,h⟩) else encode x
        have inputs : (fun (j,t) => encode (roots j) t) = layer (count 1 c) atRoot := by
          funext ⟨j,t⟩
          simp [layer,atRoot]
        simp only [Option.map_some,Function.comp_apply,hi,decide_true,Bool.true_and,inputs,List.length_ofFn,beq_self_eq_true,
          beq_iff_eq,List.getElem?_ofFn,bound,dite_eq_left,Option.some.injEq]
        erw [check_iff eval test flag ok leaf hash equal exactEq c k i hi atRoot row (encode ∘ siblings),
          digest,← List.map_ofFn,climb_map]
        simp only [atRoot,hi,dite_eq_left,size,true_and]
        exact ⟨fun h => (faithful _ _ h).symm, fun h => congrArg encode h.symm⟩
      · have outside : ¬ i >>> k < count 1 c := by omega
        simp [hi,outside]

end Constructions.Common.Merkle
