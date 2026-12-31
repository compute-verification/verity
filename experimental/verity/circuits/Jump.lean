module

public import verity.circuits.Index
public import verity.circuits.Shape
import all verity.circuits.Shape

/-! Look up the source at an arbitrary iteration of a scan. A rotation needs
    one modular offset. For small arbitrary state maps, cache powers of two.
    Both paths refine CircuitIndex.source, including inside a named call. -/
@[expose] public section
set_option autoImplicit false
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

namespace Verity.Circuit
open Dataflow (CircuitIndex Numbering)
open Dataflow.CircuitIndex (Wire)
variable {A : Type} {S X Y : Shape} {Op : Nat → Type}

private def steps (f : A → A) : Nat → A → A
  | 0, x => x
  | n+1, x => steps f n (f x)

private theorem twice (f : A → A) (n : Nat) (x : A) :
    steps (f ∘ f) n x = steps f (2*n) x := by
  induction n generalizing x with
  | zero => rfl
  | succ n ih => rw [Nat.mul_succ, steps, ih]; rfl

-- Keep the table outside the lookup closure. Passing the function alone
-- lets the evaluator rebuild the whole vector on each application.
private def readTable (o : Numbering A) (t : Vector A o.size) (x : A) := t[o.index x]

private theorem readTable_eq (o : Numbering A) (f : A → A) :
    readTable o (Vector.ofFn (f ∘ o.name)) = f := by
  funext i; simp [readTable, o.name_index]

private structure Powers (A : Type) where
  get : Nat → A → A

private def powers (o : Numbering A) (f : A → A) (n : Nat) : Powers A :=
  if h : n = 0 then ⟨fun _ x => x⟩
  else
    let square := Vector.ofFn ((f ∘ f) ∘ o.name)
    let rest := powers o (readTable o square) (n/2)
    ⟨fun i x => rest.get (i/2) (if i%2 = 0 then x else f x)⟩
termination_by n
decreasing_by omega

private theorem powers_eq (o : Numbering A) (f : A → A) (n i : Nat) (hi : i ≤ n) (x : A) :
    (powers o f n).get i x = steps f i x := by
  rw [powers]
  split
  · have : i = 0 := by omega
    subst i; rfl
  · dsimp only
    rw [readTable_eq, powers_eq o _ (n/2) (i/2) (by omega), twice]
    split
    · rw [show 2*(i/2) = i by omega]
    · conv => rhs; rw [show i = 2*(i/2)+1 by omega, steps]
termination_by n
decreasing_by omega

private def shift (s : Shape) (d : Nat) (i : s.Pos) : s.Pos :=
  let j := s.order.index i
  s.order.name ⟨(j.val + d) % s.width, Nat.mod_lt _ (Nat.zero_lt_of_lt j.isLt)⟩

private theorem shift_steps (s : Shape) (d n : Nat) (i : s.Pos) :
    shift s (n*d) i = steps (shift s d) n i := by
  induction n generalizing i with
  | zero =>
    have hi : (s.order.index i).val < s.width := Fin.isLt _
    simp [steps,shift, Nat.mod_eq_of_lt hi, s.order.name_index]
  | succ n ih =>
    rw [steps, ← ih]
    simp only [shift, s.order.index_name, Nat.mod_add_mod, Nat.succ_mul]
    congr 2
    rw [Nat.add_assoc, Nat.add_comm d]

private def spans (m d : Nat) := Wiring.span d (m-d) ++ Wiring.span 0 d

-- A step may also produce outputs. Only the leading state wires must rotate.
private theorem rotates (w : Wiring (.sum S X) (.sum S Y)) (d : Nat) (hd : d ≤ S.width)
    (h : w.slices.take (spans S.width d).length = spans S.width d) (i : S.Pos) :
    w.get (.inl i) = .inl (shift S d i) := by
  apply Wiring.get_eq
  let j := (S.order.index i).val
  have hj : j < S.width := Fin.isLt _
  change Slice.source w.slices j = (S.order.index (shift S d i)).val
  simp only [shift, S.order.index_name]
  have eq : w.slices = spans S.width d ++ w.slices.drop (spans S.width d).length := by
    conv => lhs; rw [← List.take_append_drop (spans S.width d).length w.slices, h]
  rw [eq,Slice.source_left]
  · unfold spans
    by_cases k : j < S.width-d
    · rw [Slice.source_left _ _ (by rw [Wiring.width_span]; exact k), Wiring.source_span k]
      change d+j = (j+d)%S.width
      rw [Nat.mod_eq_of_lt (by omega), Nat.add_comm]
    · obtain ⟨q, hq, eq⟩ : ∃ q, q < d ∧ j = Slice.width (Wiring.span d (S.width-d)) + q :=
        ⟨j - (S.width-d), by omega, by rw [Wiring.width_span]; omega⟩
      change _ = (j+d)%S.width
      rw [eq, Slice.source_right, Wiring.source_span hq, Wiring.width_span,
        show S.width-d+q+d = S.width+q by omega, Nat.add_mod_left, Nat.mod_eq_of_lt (by omega), Nat.zero_add]
  · have e : ∀ a b, Slice.width (a ++ b) = Slice.width a + Slice.width b := by
      intros; simp [Slice.width]
    rw [spans,e,Wiring.width_span,Wiring.width_span]
    omega


private abbrev Step (Op : Nat → Type) (S X Y : Shape) :=
  CircuitIndex Op (S.Pos ⊕ X.Pos) (S.Pos ⊕ Y.Pos) Nat

private theorem forward (p : Step Op S X Y) (f : S.Pos → S.Pos)
    (h : ∀ s, p.output (.inl s) = .inl (.inl (f s))) {n : Nat} (i : Fin n) (s : S.Pos) :
    p.source i (.inl (.inl s)) = .inl (.inl (steps f i.val s)) := by
  obtain ⟨i,hi⟩ := i
  induction i generalizing s with
  | zero => rw [CircuitIndex.source]; rfl
  | succ j ih =>
    rw [CircuitIndex.source, h]
    exact ih _ (by omega)

private abbrev Lookup (p : Step Op S X Y) (n : Nat) :=
  {g : Fin n → Wire (S.Pos ⊕ X.Pos) → Wire (Dataflow.Batch S.Pos n X.Pos) //
   g = p.source (n := n)}

private def skip (p : Step Op S X Y) (n : Nat) (f : S.Pos → S.Pos)
    (h : ∀ s, p.output (.inl s) = .inl (.inl (f s)))
    (jump : Nat → S.Pos → S.Pos) (eq : ∀ i, i ≤ n → ∀ s, jump i s = steps f i s) :
    Lookup p n :=
  ⟨fun i w => match w with
    | .inl (.inl s) => .inl (.inl (jump i.val s))
    | _ => p.source i w, by
    funext i w
    rcases w with (s|x)|g
    · exact (congrArg (fun z => Sum.inl (Sum.inl z)) (eq i.val (Nat.le_of_lt i.isLt) s)).trans
        (forward p f h i s).symm
    · rfl
    · rfl⟩

/-- Check a small transition table once. Never allocate a vector the size
    of an arbitrary carry. Item and gate sources still use their own indices. -/
private def small (p : Step Op S X Y) (n : Nat) : Lookup p n :=
  if n > 32 && S.width ≤ 4096 then
    let f (s : S.Pos) : Option S.Pos := match p.output (.inl s) with
      | .inl (.inl t) => some t
      | _ => none
    if ok : ∀ i : Fin S.width, (f (S.order.name i)).isSome then
      have all (s : S.Pos) : (f s).isSome = true := by simpa [S.order.name_index] using ok (S.order.index s)
      let t := Vector.ofFn ((fun s => (f s).get (all s)) ∘ S.order.name)
      let next := readTable S.order t
      have h (s : S.Pos) : p.output (.inl s) = .inl (.inl (next s)) := by
        unfold next t
        rw [readTable_eq]
        have hs : f s = some ((f s).get (all s)) := (Option.some_get _).symm
        generalize (f s).get (all s) = t at hs ⊢
        unfold f at hs
        split at hs <;> cases hs
        assumption
      skip p n next h (powers S.order next n).get (powers_eq S.order next n)
    else ⟨p.source,rfl⟩
  else ⟨p.source,rfl⟩

private def lookup (p : Step Op S X Y) (n : Nat)
    (hint : Option {w : Wiring (.sum S X) (.sum S Y) // p.output = Sum.inl ∘ w.get}) :
    Lookup p n :=
  match hint with
  | none => small p n
  | some ⟨w,h⟩ =>
    let d := (w.slices.head?.map Slice.first).getD 0
    if hd : d ≤ S.width then
      if hw : w.slices.take (spans S.width d).length = spans S.width d then
        skip p n (shift S d) (by
          intro s
          rw [h,Function.comp_apply,rotates w d hd hw])
          (fun i => shift S (i*d)) (fun i _ => shift_steps S d i)
      else small p n
    else small p n

/-- Choose a lookup algorithm once per scan. Reuse it for the outputs,
    operands and both sides of every call. -/
def indexScan (p : Step Op S X Y) (n : Nat)
    (hint : Option {w : Wiring (.sum S X) (.sum S Y) // p.output = Sum.inl ∘ w.get}) :=
  p.scanFrom n (lookup p n hint).val

theorem indexScan_eq (p : Step Op S X Y) (n : Nat) (hint) :
    indexScan p n hint = p.scan n := by
  rw [indexScan, (lookup p n hint).property]; rfl

end Verity.Circuit
