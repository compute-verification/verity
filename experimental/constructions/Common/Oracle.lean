module

public import constructions.Common.Merkle

/-! Compile a finite read-only table. The verifier specifies the addresses.
A table and its salts are fixed before any address is supplied. The only
public result of publication is the cap. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.Common

variable {A B X Y : Type}

/-- A computation producing one message per challenge can be fused with a
second computation consuming those messages, in order. Neither computation
needs to store the intermediate transcript. -/
theorem fuse_rounds (produce : A → X → A × Y) (consume : B → X → Y → B)
    (a : A) (b : B) (xs : List X) :
    let pureRun := xs.foldl (fun (s, ys) x =>
      let (t,y) := produce s x
      (t,ys ++ [y])) (a, ([] : List Y))
    (pureRun.1, (xs.zip pureRun.2).foldl (fun u (x,y) => consume u x y) b) =
      xs.foldl (fun (s,u) x =>
        let (t,y) := produce s x
        (t,consume u x y)) (a,b) := by
  let emit := fun (p : A × List Y) (x : X) =>
    let r := produce p.1 x
    (r.1, p.2 ++ [r.2])
  have prepend (xs : List X) (a : A) (y : Y) :
      xs.foldl emit (a,[y]) = ((xs.foldl emit (a,[])).1,y :: (xs.foldl emit (a,[])).2) :=
    List.foldl_hom (init := (a,[])) (g₁ := emit) (g₂ := emit) (l := xs)
      (fun p => (p.1,y :: p.2)) (by intros; rfl)
  induction xs generalizing a b with
  | nil => rfl
  | cons x xs ih =>
    dsimp only [List.foldl_cons,List.nil_append]
    rw [prepend xs (produce a x).1 (produce a x).2]
    exact ih _ _

private theorem fold_option (f : B → X → Option B) (xs : List X) (b : B) :
    xs.foldlM f b = xs.foldl (fun u x => u.bind (f · x)) (some b) := by
  induction xs generalizing b with
  | nil => rfl
  | cons x xs ih =>
    rw [List.foldlM_cons,List.foldl_cons,Option.bind_some]
    cases f b x with
    | some u => exact ih u
    | none =>
      change none = xs.foldl _ none
      clear ih
      induction xs with
      | nil => rfl
      | cons x xs ih => exact ih

/-- A consumer that can take each message at its index can consume the whole
transcript. Its invariant can depend on the number of completed rounds. -/
theorem consume_rounds (produce : A → Nat × X → A × Y)
    (consume : B → Nat × X → Y → Option B) (ready : Nat → B → Prop)
    (a : A) (b : B) (xs : List X) (n : Nat) (size : xs.length = n)
    (init : ready 0 b)
    (step : ∀ i, i < n → ∀ s u, ready i u → ∀ x,
      ∃ v, consume u (i,x) (produce s (i,x)).2 = some v ∧ ready (i+1) v) :
    let calls := (List.range n).zip xs
    let output := calls.foldl (fun (s,ys) x =>
      let (t,y) := produce s x
      (t,ys ++ [y])) (a,([] : List Y))
    ∃ v, (calls.zip output.2).foldlM (fun u (x,y) => consume u x y) b = some v ∧ ready n v := by
  let run := fun (p : A × Option B) (x : Nat × X) =>
    let r := produce p.1 x
    (r.1,p.2.bind fun u => consume u x r.2)
  have complete (ys : List X) (i : Nat) (len : i + ys.length = n)
      (s : A) (u : B) (h : ready i u) :
      ∃ v, (((List.range' i ys.length).zip ys).foldl run (s,some u)).2 = some v ∧ ready n v := by
    induction ys generalizing i s u with
    | nil => simp only [List.length_nil,Nat.add_zero] at len; exact ⟨u,rfl,len ▸ h⟩
    | cons x ys ih =>
      simp only [List.length_cons] at len
      obtain ⟨v,eq,next⟩ := step i (by omega) s u h x
      rw [List.length_cons,List.range'_succ,List.zip_cons_cons,List.foldl_cons]
      change ∃ z, (List.foldl run ((produce s (i,x)).1, consume u (i,x) (produce s (i,x)).2)
        ((List.range' (i+1) ys.length).zip ys)).2 = some z ∧ _
      rw [eq]
      exact ih _ (by omega) _ _ next
  have h := complete xs 0 (by omega) a b init
  rw [size,← List.range_eq_range'] at h
  have eq := congrArg Prod.snd (fuse_rounds produce
    (fun (u : Option B) x y => u.bind fun z => consume z x y) a (some b) ((List.range n).zip xs))
  dsimp only at eq ⊢
  simp only [fold_option]
  rw [eq]
  exact h

namespace Oracle

/-- Preserve order and multiplicity, including when a location is requested twice. -/
def read [Inhabited A] (table : List A) (is : List Nat) : List A := is.map (table.getD · default)

/-- Only well-sized publications and in-range requests yield values. -/
def query [Inhabited A] (d : Nat) (rows : List A) (is : List Nat) : Option (List A) :=
  if rows.length = 2^d ∧ ∀ i ∈ is, i < 2^d then some (read rows is) else none

/-- Gather a batch with one evaluation at each distinct address. -/
def gather [Inhabited A] (f : Nat → A) (is : List Nat) : List A :=
  let keys := is.eraseDups
  let values := (keys.map f).toArray
  is.map fun i => values.getD (keys.idxOf i) default

theorem gather_eq [Inhabited A] (f : Nat → A) (is : List Nat) : gather f is = is.map f := by
  apply List.map_congr_left
  intro i hi
  have h := List.idxOf_lt_length_iff.mpr (List.mem_eraseDups.mpr hi)
  simp [Array.getD_eq_getD_getElem?, h, List.getElem_idxOf h]

end Oracle
namespace Merkle
variable {R S D : Type} [Inhabited R] [Inhabited S] [Inhabited D]
  (node : D → D → D) (leaf : R → S → D)

/-- Private material for one publication. Depth k counts edges from a leaf to the cap. -/
structure Tree (R S D : Type) where
  rows : List R
  salts : List S
  layers : List (List D)

def Tree.cap (t : Tree R S D) := t.layers.getLastD []

def publish (k : Nat) (rows : List R) (salts : List S) : Tree R S D :=
  let bottom := (List.range rows.length).map fun i => leaf (rows.getD i default) (salts.getD i default)
  ⟨rows, salts, layersUp node k bottom⟩

/-- Index both columns once. Even an undersized salt column has the
same semantics as the list specification. -/
def indexed (k : Nat) (rows : List R) (salts : List S) : Tree R S D :=
  let rs := rows.toArray
  let ss := salts.toArray
  let bottom := (List.range rows.length).map fun i => leaf (rs.getD i default) (ss.getD i default)
  ⟨rows, salts, layersUp node k bottom⟩

@[csimp] theorem publish_eq : @publish = @indexed := by
  funext R S D ir is id n h k rows salts
  simp [publish, indexed, Array.getD_eq_getD_getElem?, List.getD_eq_getElem?_getD]

abbrev Answer (R S D : Type) := R × S × List D

def Tree.answer (t : Tree R S D) (k i : Nat) : Answer R S D :=
  (t.rows.getD i default, t.salts.getD i default, siblings t.layers k i)

def Tree.batch (t : Tree R S D) (k : Nat) : List Nat → List (Answer R S D) :=
  Oracle.gather (t.answer k)

/-- Rebuilding a tree for each queried address and retaining one tree
give the same public cap and the same ordered answers for every batch. -/
def compile (k : Nat) (rows : List R) (salts : List S) :
    List D × (List Nat → List (Answer R S D)) :=
  let t := publish node leaf k rows salts
  (t.cap, t.batch k)

theorem compile_eq (k : Nat) (rows : List R) (salts : List S) :
    compile node leaf k rows salts =
      ((publish node leaf k rows salts).cap,
        fun is => is.map fun i => (publish node leaf k rows salts).answer k i) := by
  exact Prod.ext rfl (funext (Oracle.gather_eq _))

/-- Compiling a table given by its entries agrees with hashing the entries
directly and evaluating just the requested rows when answering. -/
theorem compile_range (k n : Nat) (row : Nat → R) (salt : Nat → S)
    (is : List Nat) (valid : ∀ i ∈ is, i < n) :
    let t := compile node leaf k ((List.range n).map row) ((List.range n).map salt)
    let layers := layersUp node k ((List.range n).map fun i => leaf (row i) (salt i))
    (t.1,t.2 is) =
      (layers.getLastD [],is.map fun i => (row i,salt i,siblings layers k i)) := by
  have bottom : ((List.range n).map fun i =>
      leaf (((List.range n).map row).getD i default) (((List.range n).map salt).getD i default)) =
      (List.range n).map fun i => leaf (row i) (salt i) := by
    apply List.map_congr_left
    intro i hi
    simp [List.getD_eq_getElem?_getD, List.mem_range.mp hi]
  rw [compile_eq]
  simp only [Tree.cap,Tree.answer,publish,List.length_map,List.length_range,bottom]
  refine Prod.ext rfl (List.map_congr_left ?_)
  intro i hi
  simp [List.getD_eq_getElem?_getD,valid i hi]

/-- Check a whole batch before releasing the row values to the verifier.
The caller supplies bounds, the public cap and the request, never the sender. -/
def authenticate [DecidableEq D] (d k : Nat) (cap : List D) (is : List Nat)
    (answers : List (Answer R S D)) : Option (List R) :=
  if k ≤ d ∧ cap.length = 2^(d-k) ∧ answers.length = is.length ∧
    (∀ i ∈ is, i < 2^d) ∧ (is.zip answers).all (fun (i,r,s,p) => opensAt node cap k i (leaf r s) p)
  then some (answers.map Prod.fst) else none

theorem authenticate_compile [DecidableEq D] {d k : Nat} (hk : k ≤ d)
    (rows : List R) (salts : List S) (size : rows.length = 2^d)
    (is : List Nat) (valid : ∀ i ∈ is, i < 2^d) :
    let (cap,send) := compile node leaf k rows salts
    authenticate node leaf d k cap is (send is) = some (Oracle.read rows is) := by
  let bottom := (List.range rows.length).map fun i => leaf (rows.getD i default) (salts.getD i default)
  have hb : bottom.length = 2^d := by simp [bottom,size]
  let t := publish node leaf k rows salts
  have auth : ∀ i ∈ is, opensAt node t.cap k i
      (leaf (t.answer k i).1 (t.answer k i).2.1) (t.answer k i).2.2 = true := by
    intro i hi
    have lt := valid i hi
    have e : bottom.getD i default = leaf (rows.getD i default) (salts.getD i default) := by
      simp [bottom, List.getD_eq_getElem?_getD, show i < rows.length by omega]
    have a := opensAt_siblings node hk hb lt
    rw [e] at a
    exact a
  rw [compile_eq]
  dsimp only
  have sizeCap : t.cap.length = 2^(d-k) := cap_length node hk hb
  change authenticate node leaf d k t.cap is (is.map (t.answer k)) = _
  unfold authenticate
  rw [ite_eq_left]
  · simp [Oracle.read,List.map_map,Function.comp_def,t,Tree.answer,publish]
  refine ⟨hk,sizeCap,List.length_map _,valid,?_⟩
  clear valid
  induction is with
  | nil => rfl
  | cons i is ih =>
    have h := ih (fun j hj => auth j (by simp [hj]))
    simp only [List.map_cons,List.zip_cons_cons,List.all_cons,
      auth i (by simp),h,Bool.and_self]

/-- Run both sides of an honest publication. Publication checks the
table size. Verification checks each address, including on invalid input. -/
def query [DecidableEq D] (d k : Nat) (salts : List S) (rows : List R) (is : List Nat) :
    Option (List R) :=
  if rows.length = 2^d then
    let (cap,send) := compile node leaf k rows salts
    authenticate node leaf d k cap is (send is)
  else none

/-- Equality of the read operations allows replacement inside any verifier.
There is no converse here about an arbitrary sender of digests and proofs. -/
theorem query_eq [DecidableEq D] {d k : Nat} (hk : k ≤ d) (salts : List S) :
    query node leaf d k salts = Oracle.query d := by
  funext rows is
  by_cases size : rows.length = 2^d
  · by_cases valid : ∀ i ∈ is, i < 2^d
    · unfold query Oracle.query
      simp only [size, ite_true, true_and]
      split
      · exact authenticate_compile node leaf hk rows salts size is valid
      · contradiction
    · simp [query, Oracle.query, authenticate, size, valid]
  · simp [query, Oracle.query, size]

end Merkle
end Constructions.Common
