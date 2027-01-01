module

public import verity.circuits.Structured
import all verity.circuits.Shape
import all verity.circuits.Structured

/-! Evaluate a program on arrays. Each stored definition becomes one function on arrays, so a run costs about as much
    as its gates and the wires it moves. It is proved to give what Core's `run` does. -/
public section
set_option autoImplicit false
namespace Verity.Circuit
open Dataflow (Numbering)

/-- The values of an interface, in order. -/
@[expose] def Shape.table {V : Type} (I : Shape) (x : I.Pos → V) : Array V := Array.ofFn (x ∘ I.order.name)

namespace Arrays
variable {V : Type} (none : V)

/-- The source of each output wire. -/
def sources (xs : List Slice) : Array Nat :=
  (xs.flatMap fun s => (List.range s.size).map fun i => if s.rows = 1 then s.first + i * s.stride
    else s.first + (i / s.count * s.rowStride + i % s.count * s.stride)).toArray

def gather (at_ : Array Nat) (x : Array V) : Array V := at_.map (x.getD · none)

def loop (f : Array V → Array V) (kept item : Nat) (x : Array V) : Nat → Nat → Array V → Array V → Array V
  | 0, _, state, out => state ++ out
  | n+1, start, state, out =>
    let y := f (state ++ x.extract start (start + item))
    loop f kept item x n (start + item) (y.extract 0 kept) (out ++ y.extract kept)

end Arrays

namespace Program
variable {Op : Nat → Type} [GateCodec Op] {V : Type}
  (eval : ∀ {n}, Op n → (Fin n → V) → V) (test : V → Bool) (none : V)

private def arrays : Build Op (fun _ _ => ULift.{1} (Array V → Array V)) where
  prim g := ⟨fun x => #[eval g fun i => x.getD i.val none]⟩
  ret w := let at_ := Arrays.sources w.slices; ⟨fun x => Arrays.gather none at_ x⟩
  bind f w g := let at_ := Arrays.sources w.slices; ⟨fun x => let y := f.down (Arrays.gather none at_ x); g.down (x ++ y)⟩
  branch {I _} i yes no := let j := (I.order.index i).val; ⟨fun x => if test (x.getD j none) then yes.down x else no.down x⟩
  scan {S X _} n f := let s := S.width; let w := X.width; ⟨fun x => Arrays.loop f.down s w x n s (x.extract 0 s) #[]⟩
  annotate _ f := f

/-- The outputs of a run, from its inputs in order. -/
def onArrays {I O : Shape} (p : Program Op I O) : Array V → Array V := (foldRows (arrays eval test none) p).down

end Program

section
variable {V : Type} {I O A B : Shape}

@[simp] theorem Shape.size_table (x : I.Pos → V) : (I.table x).size = I.width := Array.size_ofFn

theorem Shape.getD_table (none : V) (x : I.Pos → V) (i : Fin I.width) : (I.table x).getD i.val none = x (I.order.name i) := by
  have h : i.val < (I.table x).size := by simp
  rw [Array.getD_eq_getD_getElem?, Array.getElem?_eq_getElem h]
  simp only [Shape.table,Option.getD_some,Array.getElem_ofFn,Function.comp_apply]
  rfl

theorem Shape.table_sum (x : A.Pos → V) (y : B.Pos → V) : (A.sum B).table (Sum.elim x y) = A.table x ++ B.table y := by
  apply Array.ext
  · simp
  · intro i h _
    have hi : i < A.width + B.width := by simpa using h
    rw [Array.getElem_append]
    simp only [Shape.table,Array.getElem_ofFn,Function.comp_apply,Array.size_ofFn]
    split
    · rename_i lt
      change Sum.elim x y (Fin.addCases (fun j => .inl (A.order.name j)) (fun j => .inr (B.order.name j)) ⟨i,hi⟩) = _
      exact congrArg (Sum.elim x y) (Fin.addCases_left (m := A.width) (n := B.width) (motive := fun _ => A.Pos ⊕ B.Pos) ⟨i,lt⟩)
    · rename_i ge
      change Sum.elim x y (Fin.addCases (fun j => .inl (A.order.name j)) (fun j => .inr (B.order.name j)) ⟨i,hi⟩) = _
      have ge' : ¬ i < A.width := ge
      have e : (⟨i,hi⟩ : Fin (A.width + B.width)) = Fin.natAdd A.width ⟨i - A.width,by omega⟩ := Fin.ext (by simp; omega)
      rw [e]
      exact congrArg (Sum.elim x y) (Fin.addCases_right (m := A.width) (n := B.width) (motive := fun _ => A.Pos ⊕ B.Pos) ⟨i - A.width,by omega⟩)

theorem Arrays.sources_get (xs : List Slice) {j : Nat} (h : j < Slice.width xs) :
    (Arrays.sources xs)[j]? = some (Slice.source xs j) := by
  unfold Arrays.sources
  simp only [List.getElem?_toArray]
  induction xs generalizing j with
  | nil => simp [Slice.width] at h
  | cons s xs ih =>
    simp only [List.flatMap_cons,Slice.source]
    by_cases lt : j < s.size
    · rw [ite_eq_left lt,List.getElem?_append_left (by simpa using lt)]
      simp only [List.getElem?_map,List.getElem?_range lt,Option.map_some,Slice.offset]
      split <;> rfl
    · have ge := lt
      rw [ite_eq_right lt,List.getElem?_append_right (by simpa using ge)]
      simp only [List.length_map,List.length_range]
      exact ih (by simp [Slice.width] at h ⊢; omega)

theorem Arrays.size_sources (xs : List Slice) : (Arrays.sources xs).size = Slice.width xs := by
  simp [Arrays.sources,Slice.width,List.length_flatMap]

theorem Arrays.gather_table (none : V) (w : Wiring I O) (x : I.Pos → V) :
    Arrays.gather none (Arrays.sources w.slices) (I.table x) = O.table (x ∘ w.get) := by
  apply Array.ext
  · simp [Arrays.gather,Arrays.size_sources,w.size]
  · intro j h _
    have hj : j < Slice.width w.slices := by simpa [Arrays.gather,Arrays.size_sources] using h
    have ho : j < O.width := w.size ▸ hj
    have e := Arrays.sources_get w.slices hj
    obtain ⟨_,e⟩ := Array.getElem?_eq_some_iff.mp e
    simp only [Arrays.gather,Array.getElem_map,e,Shape.table,Array.getElem_ofFn,Function.comp_apply]
    have b := Slice.bound w.fits hj
    refine (Shape.getD_table none x ⟨_,b⟩).trans (congrArg x ?_)
    rw [Wiring.get_at]
    congr 1
    apply Fin.ext
    simp [O.order.index_name]

/-- The first row, then the rest. -/
theorem Shape.table_rows (n : Nat) (f : Fin (n+1) → B.Pos → V) :
    ((Shape.axis (n+1)).prod B).table (fun p => f p.1 p.2) =
      B.table (f 0) ++ ((Shape.axis n).prod B).table (fun p => f p.1.succ p.2) := by
  apply Array.ext
  · simp [Nat.succ_mul,Nat.add_comm]
  · intro i h _
    have hi : i < (n+1) * B.width := by simpa using h
    have pos : 0 < B.width := Nat.pos_of_mul_pos_left (Nat.zero_lt_of_lt hi)
    rw [Array.getElem_append]
    simp only [Shape.table,Array.getElem_ofFn,Function.comp_apply,Array.size_ofFn]
    change f ⟨i / B.width,_⟩ (B.order.name ⟨i % B.width,_⟩) = _
    split
    · rename_i lt
      have lt' : i < B.width := lt
      congr 1
      · exact Fin.ext (show i / B.width = 0 from Nat.div_eq_of_lt lt')
      · congr 1; exact Fin.ext (Nat.mod_eq_of_lt lt')
    · rename_i ge
      have ge' : B.width ≤ i := Nat.le_of_not_lt ge
      change _ = f (Fin.succ ⟨(i - B.width) / B.width,_⟩) (B.order.name ⟨(i - B.width) % B.width,_⟩)
      congr 1
      · exact Fin.ext (show i / B.width = (i - B.width) / B.width + 1 from Nat.div_eq_sub_div pos ge')
      · congr 1; apply Fin.ext
        exact (Nat.mod_eq_sub_mod ge')
end

namespace Program
variable {Op : Nat → Type} [GateCodec Op] {V : Type}
  (eval : ∀ {n}, Op n → (Fin n → V) → V) (test : V → Bool) (none : V) {S X Y I O : Shape}

private theorem cut_left (a b : Array V) (n : Nat) (h : a.size = n) : (a ++ b).extract 0 n = a := by
  subst h; simp [Array.extract_append]

private theorem cut_right (a b : Array V) (n : Nat) (h : a.size = n) : (a ++ b).extract n = b := by
  subst h; simp [Array.extract_append]

theorem loop_table (f : Array V → Array V) (g : ((S.sum X).Pos → V) → (S.sum Y).Pos → V)
    (h : ∀ x, f ((S.sum X).table x) = (S.sum Y).table (g x)) (a : Array V) (n start : Nat) (s : S.Pos → V)
    (z : Fin n × X.Pos → V) (out : Array V)
    (at_ : ∀ i : Fin n, a.extract (start + i.val * X.width) (start + i.val * X.width + X.width) = X.table fun j => z (i,j)) :
    let y := Dataflow.iterateM (m := Id) (fun _ => g) (Sum.elim s z)
    Arrays.loop f S.width X.width a n start (S.table s) out =
      S.table (fun i => y (.inl i)) ++ (out ++ ((Shape.axis n).prod Y).table (fun j => y (.inr j))) := by
  induction n generalizing start s out with
  | zero =>
    have e : ((Shape.axis 0).prod Y).table (fun j => (Dataflow.iterateM (m := Id) (fun _ => g) (Sum.elim s z)) (.inr j)) = #[] :=
      Array.eq_empty_of_size_eq_zero (by simp)
    simp only [e,Array.append_empty]
    rfl
  | succ n ih =>
    have e := at_ 0
    simp only [Fin.val_zero,Nat.zero_mul,Nat.add_zero] at e
    let first := g (Sum.elim s fun j => z (0,j))
    have hf : f (S.table s ++ a.extract start (start + X.width)) =
        S.table (fun i => first (.inl i)) ++ Y.table (fun i => first (.inr i)) := by
      rw [e,← Shape.table_sum,h,← Shape.table_sum]
      congr 1; funext j; cases j <;> rfl
    simp only [Arrays.loop]
    rw [hf]
    have hs : (S.table (fun i => first (.inl i)) ++ Y.table (fun i => first (.inr i))).extract 0 S.width = S.table (fun i => first (.inl i)) := by
      exact cut_left _ _ _ (by simp)
    have hy : (S.table (fun i => first (.inl i)) ++ Y.table (fun i => first (.inr i))).extract S.width = Y.table (fun i => first (.inr i)) := by
      exact cut_right _ _ _ (by simp)
    rw [hs,hy]
    refine (ih (start + X.width) (fun i => first (.inl i)) (fun p => z (p.1.succ,p.2)) _ ?_).trans ?_
    · intro i
      have := at_ i.succ
      simpa [Nat.succ_mul,Nat.add_assoc,Nat.add_comm,Nat.add_left_comm] using this
    · rw [Array.append_assoc]
      congr 2
      symm
      refine (congrArg _ (funext fun p => ?_)).trans (Shape.table_rows n fun i j =>
        (Dataflow.iterateM (m := Id) (fun _ => g) (Sum.elim s z)) (.inr (i,j)))
      rfl

/-- Running on arrays is Core's evaluation. -/
theorem onArrays_eq (p : Program Op I O) (x : I.Pos → V) :
    p.onArrays eval test none (I.table x) = O.table (p.run eval test x) := by
  let R := fun {i o} (u : Body Op i o) (v : ULift.{1} (Array V → Array V)) =>
    ∀ x : i.Pos → V, v.down (i.table x) = o.table (u.graph.run (m := Id) (interpret eval) test x)
  suffices h : R p.body (foldRows (arrays eval test none) p) from h x
  apply foldRows_induction
  · intro n g x
    change #[eval g fun i => ((Shape.axis n).table x).getD i.val none] = _
    have e : (fun i : Fin n => ((Shape.axis n).table x).getD i.val none) = x := by
      funext i; exact Shape.getD_table (I := .axis n) none x i
    rw [e]
    apply Array.ext
    · simp
    · intro i h _
      have : i = 0 := by simpa using h
      subst this
      simp only [Shape.table,Array.getElem_ofFn]
      rfl
  · intro I O w x
    exact Arrays.gather_table none w x
  · intro I O A B p q p' q' w hp hq x
    change q'.down (I.table x ++ p'.down (Arrays.gather none (Arrays.sources w.slices) (I.table x))) = _
    rw [Arrays.gather_table,hp,← Shape.table_sum,hq]
    rfl
  · intro I O p q p' q' j hp hq x
    change (if test ((I.table x).getD (I.order.index j).val none) then p'.down (I.table x) else q'.down (I.table x)) = _
    have t := (Shape.getD_table none x (I.order.index j)).trans (congrArg x (I.order.name_index j))
    rw [t,hp,hq]
    change _ = O.table (if test (x j) then _ else _)
    split <;> rfl
  · intro S X Y p p' n hp x
    change Arrays.loop p'.down S.width X.width (((Shape.batch n S X)).table x) n S.width ((Shape.batch n S X).table x |>.extract 0 S.width) #[] = _
    let s : S.Pos → V := fun i => x (.inl i)
    let z : Fin n × X.Pos → V := fun i => x (.inr i)
    have e : x = Sum.elim s z := by funext i; cases i <;> rfl
    have t : (Shape.batch n S X).table x = S.table s ++ ((Shape.axis n).prod X).table z := by
      rw [e]; exact Shape.table_sum (A := S) (B := (Shape.axis n).prod X) s z
    have h := loop_table p'.down (p.graph.run (m := Id) (interpret eval) test) hp ((Shape.batch n S X).table x) n S.width s z #[] (by
      intro i
      rw [t]
      apply Array.ext
      · have := Nat.mul_le_mul_right X.width (Nat.succ_le_of_lt i.isLt)
        simp [Nat.succ_mul] at this ⊢; omega
      · intro j hj hj'
        have hx : j < X.width := by simpa using hj'
        rw [Array.getElem_extract,Array.getElem_append_right (by simp; omega)]
        simp only [Shape.table,Array.getElem_ofFn,Function.comp_apply]
        change z (⟨_ / X.width,_⟩,X.order.name ⟨_ % X.width,_⟩) = _
        have k : S.width + i.val * X.width + j - (Array.ofFn (s ∘ S.order.name)).size = X.width * i.val + j := by
          rw [Array.size_ofFn]; change S.width + i.val * X.width + j - S.width = _
          rw [Nat.mul_comm X.width]; omega
        congr 2
        · apply Fin.ext
          refine (congrArg (· / X.width) k).trans ?_
          change (X.width * i.val + j) / X.width = i.val
          rw [Nat.mul_add_div (by omega),Nat.div_eq_of_lt hx,Nat.add_zero]
        · congr 1; apply Fin.ext
          refine (congrArg (· % X.width) k).trans ?_
          change (X.width * i.val + j) % X.width = j
          rw [Nat.mul_add_mod,Nat.mod_eq_of_lt hx])
    rw [t,cut_left _ _ _ (by simp),← t]
    refine h.trans ?_
    rw [Array.empty_append,← Shape.table_sum]
    change _ = (Shape.batch n S Y).table (Dataflow.iterateM (m := Id) _ x)
    congr 1
    funext i
    rw [← e]
    cases i <;> rfl
  · intro I O p p' t hp
    exact hp

end Program
end Verity.Circuit
