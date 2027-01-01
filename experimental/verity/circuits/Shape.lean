module

public import verity.Wires

/-! A finite interface retains its coordinates. Wiring names sources in the
    order given by the interface, without allocating any gates. -/
@[expose] public section
set_option autoImplicit false
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
namespace Verity.Circuit
open Dataflow (Numbering)

inductive Shape where
  | axis (n : Nat)
  | sum (a b : Shape)
  | prod (a b : Shape)
  deriving DecidableEq, Repr, Hashable

namespace Shape
@[reducible] def Pos : Shape → Type
  | .axis n => Fin n
  | .sum a b => Pos a ⊕ Pos b
  | .prod a b => Pos a × Pos b

@[instance_reducible] def order : (s : Shape) → Numbering s.Pos
  | .axis n => Verity.Dataflow.instNumberingFin (k := n)
  | .sum a b => @Verity.Dataflow.instNumberingSum _ _ a.order b.order
  | .prod a b => @Verity.Dataflow.instNumberingProd _ _ a.order b.order

def width (s : Shape) := s.order.size

/-- The same number, without building the order of every part. -/
def count : Shape → Nat
  | .axis n => n
  | .sum a b => a.count + b.count
  | .prod a b => a.count * b.count

@[csimp] theorem width_eq_count : @width = @count := by
  funext s
  induction s with
  | axis => rfl
  | sum a b ha hb => exact show a.width + b.width = a.count + b.count by rw [ha,hb]
  | prod a b ha hb => exact show a.width * b.width = a.count * b.count by rw [ha,hb]

def batch (n : Nat) (s x : Shape) := s.sum ((axis n).prod x)

@[simp] theorem axis_width (n : Nat) : (axis n).width = n := rfl
@[simp] theorem sum_width (a b : Shape) : (sum a b).width = a.width + b.width := rfl
@[simp] theorem prod_width (a b : Shape) : (prod a b).width = a.width * b.width := rfl

end Shape

/-- A row of equally spaced sources, optionally repeated at a fixed stride.
    A zero stride broadcasts the same element or row. -/
structure Slice where
  first : Nat
  count : Nat
  stride : Nat
  rows : Nat
  rowStride : Nat
  deriving DecidableEq, Hashable, Repr

namespace Slice

def run (first count stride : Nat) : Slice := ⟨first,count,stride,1,0⟩

def size (s : Slice) := s.rows * s.count

private def offset (s : Slice) (i : Nat) :=
  if s.rows = 1 then i * s.stride
  else i / s.count * s.rowStride + i % s.count * s.stride

def fits (limit : Nat) (s : Slice) : Prop :=
  0 < s.count ∧ 0 < s.rows ∧
    s.first + ((s.rows - 1) * s.rowStride + (s.count - 1) * s.stride) < limit

instance (n : Nat) (s : Slice) : Decidable (fits n s) := by unfold fits; infer_instance

def width (xs : List Slice) := (xs.map size).sum

def source : List Slice → Nat → Nat
  | [], _ => 0
  | s::xs, j => if j < s.size then s.first + s.offset j else source xs (j-s.size)

private theorem within {s : Slice} {j n : Nat} (ok : s.fits n) (h : j < s.size) :
    s.first + s.offset j < n := by
  refine Nat.lt_of_le_of_lt (Nat.add_le_add_left ?_ _) ok.2.2
  unfold offset
  split
  · rename_i one
    simp [size,one] at h
    exact Nat.le_trans (Nat.mul_le_mul_right _ (show j ≤ s.count-1 by omega)) (Nat.le_add_left ..)
  · have r := (Nat.div_lt_iff_lt_mul ok.1).mpr h
    have c := Nat.mod_lt j ok.1
    exact Nat.add_le_add (Nat.mul_le_mul_right _ (by omega)) (Nat.mul_le_mul_right _ (by omega))

theorem bound {xs : List Slice} {n j : Nat}
    (ok : ∀ s ∈ xs, fits n s) (h : j < width xs) : source xs j < n := by
  induction xs generalizing j with
  | nil => simp [width] at h
  | cons s xs ih =>
    simp only [List.forall_mem_cons] at ok
    simp only [source]
    split
    · exact within ok.1 (by assumption)
    · apply ih ok.2
      simp [width] at h ⊢
      omega

theorem source_left (a b : List Slice) {j : Nat} (h : j < width a) :
    source (a ++ b) j = source a j := by
  induction a generalizing j with
  | nil => simp [width] at h
  | cons s xs ih =>
    simp only [List.cons_append,source]
    split
    · rfl
    · apply ih; simp [width] at h ⊢; omega

theorem source_right (a b : List Slice) (j : Nat) :
    source (a ++ b) (width a + j) = source b j := by
  induction a with
  | nil => simp [width]
  | cons s xs ih =>
    rw [show width (s::xs) = s.size + width xs by simp [width], Nat.add_assoc]
    simp [source,ih]; omega

end Slice

structure Wiring (I O : Shape) where
  slices : List Slice
  fits : ∀ s ∈ slices, s.fits I.width
  size : Slice.width slices = O.width

namespace Wiring
universe u
open Slice
variable {I O A B : Shape}

def read (I O : Shape) (xs : List Slice) : Option (Wiring I O) :=
  if h : (∀ s ∈ xs, s.fits I.width) ∧ width xs = O.width then some ⟨xs,h.1,h.2⟩ else none

@[simp] theorem read_slices (w : Wiring I O) : read I O w.slices = some w := by
  exact dite_eq_left ⟨w.fits,w.size⟩

-- A closure for lookups, which numbers the two interfaces once, at the first lookup. A long body has an interface for
-- each step, so numbering them all on loading would take memory in the square of its length. The compiler lifts a
-- numbering out of a closure, so what waits is a plain function.
@[noinline] private def names (s : Shape) (_ : Unit) : Fin s.width → s.Pos := s.order.name
@[noinline] private def indices (s : Shape) (_ : Unit) : s.Pos → Fin s.width := s.order.index

@[noinline, nospecialize] private def lookup {X Y : Type} {R : Type u} {m n : Nat} (src : Thunk (Fin m → X)) (dst : Thunk (Y → Fin n))
    (xs : List Slice) (ok : ∀ s ∈ xs, s.fits m) (size : width xs = n) (k : (Y → X) → R) : R :=
  k fun j => src.get ⟨source xs (dst.get j).val, bound ok (by rw [size]; exact (dst.get j).isLt)⟩

@[inline] private def withLookup {R : Type u} (w : Wiring I O) (k : (O.Pos → I.Pos) → R) : R :=
  lookup ⟨names I⟩ ⟨indices O⟩ w.slices w.fits w.size k

def get (w : Wiring I O) : O.Pos → I.Pos := w.withLookup _root_.id

private theorem get_at (w : Wiring I O) (j : O.Pos) :
    w.get j = I.order.name ⟨source w.slices (O.order.index j).val, bound w.fits (by rw [w.size]; exact Fin.isLt _)⟩ := rfl

private theorem withLookup_eq {R : Type u} (w : Wiring I O) (k : (O.Pos → I.Pos) → R) :
    w.withLookup k = k w.get := rfl

/-- Explicit fallback. This enumerates every output position. -/
def ofFn (f : O.Pos → I.Pos) : Wiring I O :=
  ⟨List.ofFn fun j : Fin O.width => .run (I.order.index (f (O.order.name j))).val 1 1, by
    intro s hs
    obtain ⟨j,rfl⟩ := List.mem_ofFn.mp hs
    simp [Slice.fits,Slice.run]; exact Fin.isLt _, by
    simp only [width,List.map_ofFn,Function.comp_def,Slice.size,Slice.run,Nat.one_mul]
    suffices ∀ n, (List.ofFn fun _ : Fin n => 1).sum = n from this _
    intro n; induction n <;> simp [List.ofFn_succ, *, Nat.add_comm]⟩

private theorem source_ofFn {n : Nat} (f : Fin n → Nat) (i : Fin n) :
    source (List.ofFn fun j => .run (f j) 1 1) i.val = f i := by
  induction n with
  | zero => exact Fin.elim0 i
  | succ n ih =>
    rw [List.ofFn_succ]
    cases i using Fin.cases with
    | zero => simp [source,Slice.size,Slice.offset,Slice.run]
    | succ i => simpa [source,Slice.size,Slice.offset,Slice.run] using ih (f ∘ Fin.succ) i

private theorem get_eq {w : Wiring I O} {j : O.Pos} {i : I.Pos}
    (h : source w.slices (O.order.index j).val = (I.order.index i).val) : w.get j = i := by
  unfold get withLookup lookup _root_.id
  exact (congrArg I.order.name (Fin.ext h)).trans (I.order.name_index i)

@[simp] theorem get_ofFn (f : O.Pos → I.Pos) (j : O.Pos) :
    (ofFn (I := I) (O := O) f).get j = f j := by
  apply get_eq
  refine (source_ofFn (fun k => (I.order.index (f (O.order.name k))).val) (O.order.index j)).trans ?_
  rw [O.order.name_index]

private def span (n k : Nat) : List Slice := if k = 0 then [] else [.run n k 1]

@[simp] private theorem width_span (n k : Nat) : width (span n k) = k := by
  unfold span; split <;> simp_all [width,Slice.size,Slice.run]

private theorem fits_span {n k m : Nat} (h : n+k ≤ m) :
    ∀ s ∈ span n k, Slice.fits m s := by
  unfold span; split <;> simp [Slice.fits,Slice.run] <;> omega

def id (s : Shape) : Wiring s s := ⟨span 0 s.width, fits_span (by simp), width_span ..⟩

def append (a : Wiring I A) (b : Wiring I B) : Wiring I (.sum A B) :=
  ⟨a.slices ++ b.slices, List.forall_mem_append.mpr ⟨a.fits,b.fits⟩, by
    rw [Shape.sum_width,← a.size,← b.size]; simp [width]⟩

def left (b : Shape) (w : Wiring I O) : Wiring (.sum I b) O :=
  ⟨w.slices, fun s h => ⟨(w.fits s h).1, (w.fits s h).2.1,
    Nat.lt_of_lt_of_le (w.fits s h).2.2 (Nat.le_add_right ..)⟩,w.size⟩
def right (a : Shape) (w : Wiring I O) : Wiring (.sum a I) O :=
  ⟨w.slices.map fun s => {s with first := a.width + s.first}, by
    simpa [Slice.fits,Nat.add_assoc] using w.fits, by
    simp only [width,List.map_map]; exact w.size⟩

def rotate (n : Nat) (x : Shape) :
    Wiring (.prod (.axis (n+1)) x) (.prod (.axis (n+1)) x) :=
  ⟨span x.width (n*x.width) ++ span 0 x.width, by
    rw [List.forall_mem_append]
    constructor <;> apply fits_span <;> simp [Nat.succ_mul,Nat.add_comm], by
    rw [show ∀ a b, width (a ++ b) = width a + width b by intros; simp [width]]
    simp [Nat.succ_mul]⟩


private theorem source_span {n k j : Nat} (h : j < k) : source (span n k) j = n+j := by
  simp [span,show k ≠ 0 by omega,source,h,Slice.size,Slice.offset,Slice.run]

@[simp] theorem get_id (s : Shape) (j : s.Pos) : (id s).get j = j := by
  apply get_eq
  exact (source_span (n := 0) (s.order.index j).isLt).trans (Nat.zero_add _)

/-- A change of coordinates preserves flat wire numbers. -/
def reshape (I O : Shape) (h : I.width = O.width) : Wiring I O :=
  ⟨(id I).slices,(id I).fits,(id I).size.trans h⟩

theorem index_reshape (I O : Shape) (h : I.width = O.width) (j : O.Pos) :
    (I.order.index ((reshape I O h).get j)).val = (O.order.index j).val := by
  have hj : (O.order.index j).val < I.width := by rw [h]; exact (O.order.index j).isLt
  simp only [get_at,I.order.index_name,reshape,id]
  exact (source_span (n := 0) hj).trans (Nat.zero_add _)

/-- Transpose a pair of axes in a single slice, however wide either axis is. -/
def transpose (A B : Shape) : Wiring (A.prod B) (B.prod A) :=
  if h : 0 < A.width ∧ 0 < B.width then
    ⟨[⟨0,A.width,B.width,B.width,1⟩], by
      simp only [List.mem_singleton]
      rintro _ rfl
      have e := Nat.succ_mul (A.width-1) B.width
      rw [show (A.width-1).succ = A.width by omega] at e
      refine ⟨h.1,h.2,?_⟩
      simp only [Shape.prod_width,Nat.zero_add,Nat.mul_one]
      omega, by simp [width,Slice.size]⟩
  else ⟨[],by simp,by
    by_cases a : A.width = 0
    · simp [width,a]
    · have b : B.width = 0 := by omega
      simp [width,b]⟩

theorem transpose_size (A B : Shape) : (transpose A B).slices.length ≤ 1 := by
  unfold transpose
  split <;> simp

private theorem transposed {a b i j : Nat} (hi : i < a) (hj : j < b) :
    source [⟨0,a,b,b,1⟩] (a*j + i) = b*i + j := by
  have h : a*j + i < b*a := by
    have e := Nat.mul_le_mul_left a hj
    rw [Nat.mul_succ,Nat.mul_comm a b] at e
    omega
  have ha := Nat.zero_lt_of_lt hi
  simp only [source,Slice.size,ite_eq_left h,Nat.zero_add,Slice.offset]
  split
  · subst b; have : j = 0 := by omega
    simp [this]
  · rw [Nat.mul_add_div ha, Nat.div_eq_of_lt hi, Nat.mul_add_mod, Nat.mod_eq_of_lt hi]
    simp [Nat.mul_comm,Nat.add_comm]

@[simp] theorem get_transpose (A B : Shape) (j : B.Pos) (i : A.Pos) :
    (transpose A B).get (j,i) = (i,j) := by
  have hi : (A.order.index i).val < A.width := Fin.isLt _
  have hj : (B.order.index j).val < B.width := Fin.isLt _
  apply get_eq
  rw [transpose,dite_eq_left ⟨Nat.zero_lt_of_lt hi,Nat.zero_lt_of_lt hj⟩]
  exact transposed hi hj

@[simp] theorem get_left (b : Shape) (w : Wiring I O) (j : O.Pos) :
    (left b w).get j = Sum.inl (w.get j) := by
  apply get_eq
  change _ = (I.order.index (w.get j)).val
  simp [left,get_at,I.order.index_name]

private theorem shift (a : Nat) (xs : List Slice) (j : Nat) (h : j < width xs) :
    source (xs.map fun s => {s with first := a+s.first}) j = a + source xs j := by
  induction xs generalizing j with
  | nil => simp [width] at h
  | cons x xs ih =>
    simp only [List.map_cons,source]
    change (if j < x.size then a + x.first + x.offset j else source _ (j-x.size)) = _
    split
    · exact Nat.add_assoc ..
    · apply ih; simp [width] at h ⊢; omega

@[simp] theorem get_right (a : Shape) (w : Wiring I O) (j : O.Pos) :
    (right a w).get j = Sum.inr (w.get j) := by
  apply get_eq
  change _ = a.width + (I.order.index (w.get j)).val
  simp only [get_at,I.order.index_name]
  apply shift; rw [w.size]; exact Fin.isLt _

@[simp] theorem get_append_left (a : Wiring I A) (b : Wiring I B) (j : A.Pos) :
    (append a b).get (.inl j) = a.get j := by
  apply get_eq
  simp only [get_at,I.order.index_name]
  exact source_left a.slices b.slices (j := (A.order.index j).val) (by rw [a.size]; exact Fin.isLt _)

@[simp] theorem get_append_right (a : Wiring I A) (b : Wiring I B) (j : B.Pos) :
    (append a b).get (.inr j) = b.get j := by
  apply get_eq
  simp only [get_at,I.order.index_name]
  have e := source_right a.slices b.slices (B.order.index j).val
  rw [a.size] at e
  exact e

theorem get_rotate (n : Nat) (x : Shape) (i : Fin (n+1)) (j : x.Pos) :
    (rotate n x).get (i,j) = (⟨(i.val+1)%(n+1),Nat.mod_lt _ (by omega)⟩,j) := by
  apply get_eq
  change source (span x.width (n*x.width) ++ span 0 x.width)
    (x.width*i.val + (x.order.index j).val) = x.width*((i.val+1)%(n+1)) + (x.order.index j).val
  have hj : (x.order.index j).val < x.width := Fin.isLt _
  by_cases h : i.val < n
  · have e := Nat.mul_le_mul_left x.width h
    rw [Nat.mul_succ,Nat.mul_comm x.width n] at e
    have lt : x.width*i.val + (x.order.index j).val < n*x.width := by omega
    rw [source_left _ _ (by simpa),source_span lt,Nat.mod_eq_of_lt (by omega),Nat.mul_succ]
    omega
  · rw [show i.val = n by omega,Nat.mod_self,Nat.mul_zero,Nat.zero_add,Nat.mul_comm x.width n]
    have e := source_right (span x.width (n*x.width)) (span 0 x.width) (x.order.index j).val
    simpa [source_span hj] using e

/-- Replace one position with the extra input wire. The two unchanged ranges
    stay contiguous, including when the position is at either end. -/
def update (i : I.Pos) : Wiring (I.sum (.axis 1)) I :=
  let j := (I.order.index i).val
  have h : j < I.width := (I.order.index i).isLt
  ⟨span 0 j ++ span I.width 1 ++ span (j+1) (I.width-(j+1)), by
    simp only [List.forall_mem_append, Shape.sum_width, Shape.axis_width]
    exact ⟨⟨fits_span (by omega), fits_span (by omega)⟩, fits_span (by omega)⟩, by
    have add (a b : List Slice) : width (a ++ b) = width a + width b := by simp [width]
    simp only [add, width_span]
    omega⟩

theorem update_size (i : I.Pos) : (update (I := I) i).slices.length ≤ 3 := by
  simp only [update, List.length_append, span]
  simp only [show ¬ 1 = (0 : Nat) by decide, ite_false]
  split <;> split <;> simp

@[simp] theorem get_update [DecidableEq I.Pos] (i j : I.Pos) :
    (update (I := I) i).get j = if i = j then .inr 0 else .inl j := by
  have hi : (I.order.index i).val < I.width := (I.order.index i).isLt
  have hj : (I.order.index j).val < I.width := (I.order.index j).isLt
  split
  · subst j
    apply get_eq
    change source (span 0 _ ++ span I.width 1 ++ span _ _) (I.order.index i).val = I.width + 0
    have r := source_right (span 0 (I.order.index i).val)
      (span I.width 1 ++ span ((I.order.index i).val+1) (I.width-((I.order.index i).val+1))) 0
    simp only [width_span, Nat.add_zero] at r
    rw [List.append_assoc, r, source_left _ _ (by simp), source_span (by decide)]
  · rename_i ne
    have diff : (I.order.index i).val ≠ (I.order.index j).val := by
      intro e
      exact ne (by simpa [I.order.name_index] using congrArg I.order.name (Fin.ext e : I.order.index i = I.order.index j))
    apply get_eq
    change source (span 0 _ ++ span I.width 1 ++ span _ _) (I.order.index j).val = (I.order.index j).val
    by_cases h : (I.order.index j).val < (I.order.index i).val
    · rw [List.append_assoc, source_left _ _ (by simpa using h), source_span h, Nat.zero_add]
    · let k := (I.order.index i).val
      let t := (I.order.index j).val - (k + 1)
      have r := source_right (span 0 k ++ span I.width 1) (span (k+1) (I.width-(k+1))) t
      rw [show width (span 0 k ++ span I.width 1) = k+1 by
            rw [show ∀ a b, width (a ++ b) = width a + width b by intros; simp [width]]
            simp, show k+1+t = (I.order.index j).val by unfold t k; omega] at r
      rw [r, source_span (by unfold t k; omega)]
      unfold t k
      omega

/-- Function equalities for simplifying a whole composition before selecting an index. -/
theorem get_append (a : Wiring I A) (b : Wiring I B) :
    (a.append b).get = Sum.elim a.get b.get := by funext j; cases j <;> simp

theorem get_left_eq (b : Shape) (a : Wiring I A) :
    (left b a).get = Sum.inl ∘ a.get := by funext; simp

theorem get_right_eq (b : Shape) (a : Wiring I A) :
    (right b a).get = Sum.inr ∘ a.get := by funext; simp

theorem get_id_eq (s : Shape) : (id s).get = _root_.id := by funext; simp

end Wiring
end Verity.Circuit
