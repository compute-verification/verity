module

public import constructions.Common.Merkle
public import verity.circuits.Combinators

/-! Finite programs for binary trees. The hash, digest shape and gate set
are parameters. Addresses arrive low bit first, one flag per edge. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.Common.Merkle
open Verity.Circuit
open Shape (axis prod batch)
open scoped Program

abbrev Layer (D : Shape) (n : Nat) := prod (axis n) D
abbrev Edge (D : Shape) := (axis 1).sum D

variable {Op : Nat → Type} [GateCodec Op] {D : Shape} (hash : Program Op (D.sum D) D)

def parents (n : Nat) : Program Op (Layer D (n*2)) (Layer D n) :=
  let pairs : Wiring (Layer D (n*2)) (Layer (D.sum D) n) :=
    .ofFn fun (i,t) => match t with
      | .inl j => (⟨2*i.val,by omega⟩,j)
      | .inr j => (⟨2*i.val+1,by omega⟩,j)
  .ret pairs ≫ hash.map n

def count (n : Nat) : Nat → Nat
  | 0 => n
  | k+1 => count n k * 2

theorem count_eq (n k : Nat) : count n k = n*2^k := by
  induction k <;> simp [count, *, Nat.pow_succ,Nat.mul_assoc]

/-- Stop after k levels, leaving n digests. -/
def capProgram (n : Nat) : (k : Nat) → Program Op (Layer D (count n k)) (Layer D n)
  | 0 => .ret (.id _)
  | k+1 => parents hash (count n k) ≫ capProgram n k

def orient (D : Shape) : Program Op (D.sum (Edge D)) (D.sum D) :=
  .branch (.inr (.inl 0))
    (.ret (.ofFn (Sum.elim (fun i => .inr (.inr i)) Sum.inl)))
    (.ret (.ofFn (Sum.elim Sum.inl (fun i => .inr (.inr i)))))

def ascent : Program Op (D.sum (Edge D)) (D.sum (axis 0)) :=
  orient D ≫ hash ≫ .ret (.append (.id _) (.ofFn Fin.elim0))

def climbProgram (k : Nat) : Program Op (batch k D (Edge D)) D :=
  .scan k (ascent hash) ≫ .ret (.left _ (.id D))

variable {V : Type} (eval : ∀ {n}, Op n → (Fin n → V) → V) (test : V → Bool)

def combine (a b : D.Pos → V) := hash.run eval test (Sum.elim a b)

theorem parents_eq (n : Nat) (x : (Layer D (n*2)).Pos → V) (i : Fin n) (j : D.Pos) :
    (parents hash n).run eval test x (i,j) =
      combine hash eval test (fun t => x (⟨2*i.val,by omega⟩,t))
        (fun t => x (⟨2*i.val+1,by omega⟩,t)) j := by
  simp only [parents, Program.run_seq, Program.run_ret, Program.feed]
  erw [Program.run_map hash n _ i j]
  apply congrArg (fun a => hash.run eval test a j)
  funext t
  cases t <;> simp

theorem ascent_eq (x : D.Pos → V) (flag : V) (s : D.Pos → V) :
    (ascent hash).run eval test (Sum.elim x (Sum.elim (fun _ => flag) s)) ∘ Sum.inl =
      if test flag then combine hash eval test s x else combine hash eval test x s := by
  simp only [ascent,Program.run_seq,orient,Program.run_branch,Program.run_ret,Program.feed,
    Sum.elim_inr, Sum.elim_inl]
  split <;> funext t <;> simp only [Function.comp_apply]
  all_goals
    erw [Wiring.get_append_left, Wiring.get_id]
    apply congrArg (fun a => hash.run eval test a t)
    funext i
    cases i <;> simp

def directions {A : Type} (bit : Bool → V) : Nat → List A → List (V × A)
  | _,[] => []
  | i,x::xs => (bit (decide (i%2 ≠ 0)),x) :: directions bit (i/2) xs

def edge (e : V × (D.Pos → V)) : (Edge D).Pos → V := Sum.elim (fun _ => e.1) e.2

def pathInput (x : D.Pos → V) (path : List (V × (D.Pos → V))) :
    (batch path.length D (Edge D)).Pos → V := Sum.elim x fun (i,j) => edge (path.get i) j

/-- The same climb as the list verifier, for arbitrary hashes, addresses
and paths, including an empty path and a cap with multiple digests. -/
theorem climbProgram_eq (bit : Bool → V) (ok : ∀ b, test (bit b) = b)
    (x : D.Pos → V) (i : Nat) (path : List (D.Pos → V)) :
    let es := directions bit i path
    (climbProgram hash es.length).run eval test (pathInput x es) =
      climb (combine hash eval test) x i path := by
  let step := fun a (e : V × (D.Pos → V)) =>
    if test e.1 then combine hash eval test e.2 a else combine hash eval test a e.2
  have fold (es : List (V × (D.Pos → V))) (a : D.Pos → V) :
      (climbProgram hash es.length).run eval test (pathInput a es) = es.foldl step a := by
    unfold climbProgram
    erw [Program.run_seq, Program.run_ret,Program.inputs_left,Program.inputs_id]
    have h := Program.run_scan_foldl (eval := @eval) (test := test) (ascent hash) id edge step
      (fun s e => ascent_eq hash eval test s e.1 e.2) es a
    exact h
  dsimp only
  rw [fold]
  induction path generalizing x i with
  | nil => rfl
  | cons a path ih =>
    rw [directions,List.foldl_cons, ih,climb]
    simp only [step,ok,decide_eq_true_eq]
    split <;> simp_all


/-- Read a layer as a list in its natural order. -/
def entries {n : Nat} (x : (Layer D n).Pos → V) : List (D.Pos → V) :=
  List.ofFn fun i j => x (i,j)

variable [Inhabited V]

theorem entries_parents (n : Nat) (x : (Layer D (n*2)).Pos → V) :
    entries ((parents hash n).run eval test x) = above (combine hash eval test) (entries x) := by
  apply List.ext_getElem
  · simp [entries,above]
  intro i hi hj
  simp only [entries,List.length_ofFn] at hi
  simp [entries,above,Array.getD_eq_getD_getElem?,show 2*i < n*2 by omega,
    show 2*i+1 < n*2 by omega]
  funext j
  exact parents_eq hash eval test n x ⟨i,hi⟩ j

theorem capProgram_eq (n k : Nat) (x : (Layer D (count n k)).Pos → V) :
    entries ((capProgram hash n k).run eval test x) =
      (layersUp (combine hash eval test) k (entries x)).getLastD [] := by
  induction k with
  | zero =>
    erw [capProgram, Program.run_ret, Program.inputs_id]
    rfl
  | succ k ih =>
    erw [capProgram,Program.run_seq,ih,entries_parents]
    cases k <;> rfl
end Constructions.Common.Merkle
