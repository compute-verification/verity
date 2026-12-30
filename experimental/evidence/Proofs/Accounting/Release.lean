module

public import evidence.Constructions.Link

@[expose] public section

namespace Verity.Link
variable {k n capacity : Nat}

private theorem failed (a : Fin n → List (Bits k)) :
    (release capacity none a).carry = none := by
  induction n with
  | zero => rfl
  | succ n ih => rw [release]; exact ih _

private theorem step {a : Fin (n+1) → List (Bits k)} {q : List (Bits k)}
    (ok : (release capacity (some q) a).carry.isSome = true) :
    let w := release capacity (some q) a
    let xs := q ++ a 0
    let next := release capacity (some xs.tail) (a ∘ Fin.succ)
    w.carry = next.carry ∧ w.grid 0 = xs.head? ∧ (w.grid ∘ Fin.succ) = next.grid := by
  by_cases fit : q.length + (a 0).length ≤ capacity
  · simp only [release, Option.bind_some, ite_eq_left fit, Option.map_some]
    exact ⟨trivial,rfl,rfl⟩
  · simp only [release, Option.bind_some, ite_eq_right fit, Option.map_none,failed] at ok
    contradiction

/-- On one FIFO, list equality accounts for order and multiplicity. Frames
    left over at the end have arrived but have yet to reach the receiver. -/
theorem conservation {a : Fin n → List (Bits k)} {q rest : List (Bits k)}
    (ok : (release capacity (some q) a).carry = some rest) :
    q ++ (List.ofFn a).flatten =
      (List.ofFn fun i => ((release capacity (some q) a).grid i).toList).flatten ++ rest := by
  induction n generalizing q with
  | zero =>
    change some q = some rest at ok
    simp [Option.some.inj ok]
  | succ n ih =>
    have success : (release capacity (some q) a).carry.isSome = true := by rw [ok]; rfl
    obtain ⟨next,head,tail⟩ := step success
    rw [next] at ok
    have later := ih ok
    rw [List.ofFn_succ,List.flatten_cons,← List.append_assoc,List.ofFn_succ (f := fun i =>
      ((release capacity (some q) a).grid i).toList), List.flatten_cons, head, List.append_assoc _ _ rest]
    change _ = _ ++ ((List.ofFn fun i =>
      (((release capacity (some q) a).grid ∘ Fin.succ) i).toList).flatten ++ rest)
    rw [tail, ← later]
    cases (q ++ a 0) <;> rfl

/-- Each padded tick certifies the queue is empty. Starting empty and
    padding after every occupied tick therefore fixes the arrival batches. -/
theorem alternating {a : Fin (2*n) → List (Bits k)}
    (ok : (release capacity (some []) a).carry.isSome = true)
    (shape : ∀ i, ((release capacity (some []) a).grid i).isSome = decide (i.val % 2 = 0)) :
    a = (fun i => ((release capacity (some []) a).grid i).toList) ∧
      (release capacity (some []) a).carry = some [] ∧ (List.ofFn a).flatten.length = n := by
  induction n with
  | zero =>
    refine ⟨funext (fun i => Fin.elim0 i),rfl,?_⟩
    change (List.ofFn (n := 0) a).flatten.length = 0
    simp
  | succ n ih =>
    obtain ⟨c₀,g₀,r₀⟩ := step (n := 2*n+1) ok
    rw [c₀] at ok
    obtain ⟨c₁,g₁,r₁⟩ := step (n := 2*n) ok
    rw [c₁] at ok
    have first := shape 0
    have second := shape (Fin.succ 0)
    rw [g₀] at first
    have e := (congrFun r₀ 0).trans g₁
    simp only [Function.comp_apply] at e
    rw [e] at second
    have split : (a 0).tail = [] ∧ a (Fin.succ 0) = [] := by
      apply List.append_eq_nil_iff.mp
      apply List.head?_eq_none_iff.mp
      exact Option.isNone_iff_eq_none.mp (Option.isSome_eq_false_iff.mp second)
    have single : a 0 = (a 0).head?.toList ∧ (a 0).length = 1 := by
      have t := split.1
      simp only [List.nil_append] at first
      change (a 0).head?.isSome = true at first
      generalize a 0 = xs at t first ⊢
      cases xs with
      | nil => contradiction
      | cons x xs =>
        change xs = [] at t
        subst xs
        exact ⟨rfl,rfl⟩
    have pad : ([] ++ a 0).tail ++ (a ∘ Fin.succ) 0 = [] := List.append_eq_nil_iff.mpr split
    rw [pad] at ok g₁ r₁ c₁
    let later : Fin (2*n) → List (Bits k) := a ∘ Fin.succ ∘ Fin.succ
    have suffix (i : Fin (2*n)) : (release capacity (some []) a).grid i.succ.succ =
        (release capacity (some []) later).grid i :=
      (congrFun r₀ i.succ).trans (congrFun r₁ i)
    have form (i : Fin (2*n)) :
        ((release capacity (some []) later).grid i).isSome = decide (i.val % 2 = 0) := by
      rw [← suffix,shape]
      apply Bool.eq_iff_iff.mpr
      simp only [decide_eq_true_eq, Fin.val_succ]
      omega
    obtain ⟨equal,empty,count⟩ := ih (a := later) ok form
    refine ⟨?_,c₀.trans (c₁.trans empty),?_⟩
    · funext i
      cases i using Fin.cases with
      | zero => rw [g₀]; exact single.1
      | succ j =>
        cases j using Fin.cases with
        | zero =>
          rw [show (release capacity (some []) a).grid (Fin.succ 0) = none from
            (congrFun r₀ 0).trans g₁]
          exact split.2
        | succ i =>
          rw [suffix]
          exact congrFun equal i
    · rw [List.ofFn_succ (n := 2*n+1),List.ofFn_succ (n := 2*n), List.flatten_cons,
        List.flatten_cons, List.length_append, List.length_append, single.2, split.2]
      change 1 + (0 + (List.ofFn later).flatten.length) = n + 1
      omega

/-- The 32-tick profile determines all sixteen frames handed to this FIFO
    and leaves no backlog. This is tick-level timing on just this link. -/
theorem «exact» {obs : Observation k} {payload : Bits (16*k)}
    (ok : (release 2 (some []) obs).carry.isSome = true)
    (grid : (release 2 (some []) obs).grid = scheduled payload) :
    obs = expected payload ∧ (release 2 (some []) obs).carry = some [] ∧
      (List.ofFn obs).flatten.length = 16 := by
  have shape (i : Fin 32) : ((release 2 (some []) obs).grid i).isSome =
      decide (i.val % 2 = 0) := by
    rw [grid,scheduled,label]
    split <;> simp_all
  have h := alternating (n := 16) ok shape
  rw [grid] at h
  exact h

/-- With consecutive occupied ticks, the second arrival can move by a
    tick while both releases, including their payloads, stay identical. -/
theorem backlog (x y : Bits k) :
    let early := fun i : Fin 2 => if i == 0 then [x,y] else []
    let paced := fun i : Fin 2 => if i == 0 then [x] else [y]
    early ≠ paced ∧ release 2 (some []) early = release 2 (some []) paced ∧
      (release 2 (some []) early).carry = some [] := by
  intro early paced
  refine ⟨?_,?_,rfl⟩
  · intro eq
    have h : [x,y] = [x] := congrFun eq 0
    simp at h
  · have eq : (release 2 (some []) early).grid = (release 2 (some []) paced).grid := by
      funext i
      match i with
      | ⟨0,_⟩ | ⟨1,_⟩ => rfl
    exact congrArg (Window.mk (some [])) eq

end Verity.Link
