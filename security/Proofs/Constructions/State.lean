module

/-! Compare a stateful implementation with a pure computation. Only
their results are related. The auxiliary state can change arbitrarily. -/
public section
set_option autoImplicit false
namespace StateM
variable {A B C D S : Type}

theorem bind_rel (R : A → B → Prop) {T : C → D → Prop}
    {p : StateM S A} {q : Id B} {f : A → StateM S C} {g : B → Id D}
    (step : ∀ s, R ((p.run s).1) (Id.run q))
    (next : ∀ a b, R a b → ∀ s, T (((f a).run s).1) (Id.run (g b))) (s : S) :
    T (((p >>= f).run s).1) (Id.run (q >>= g)) := by
  rw [StateT.run_bind]
  exact next _ _ (step s) (p.run s).2

theorem fold_rel (R : A → B → Prop) (f : A → C → StateM S A) (g : B → C → Id B)
    (step : ∀ a b, R a b → ∀ x s, R (((f a x).run s).1) (Id.run (g b x)))
    (xs : List C) {a : A} {b : B} (init : R a b) (s : S) :
    R (((xs.foldlM f a).run s).1) (Id.run (xs.foldlM g b)) := by
  induction xs generalizing a b s with
  | nil => exact init
  | cons x xs ih =>
    rw [List.foldlM_cons,List.foldlM_cons]
    exact bind_rel R (step a b init x) (fun _ _ h => ih h) s

theorem bind_result {p : StateM S A} {q : Id A} {f : A → StateM S B} {g : A → Id B}
    (eq : ∀ s, (p.run s).1 = Id.run q)
    (next : ∀ a s, ((f a).run s).1 = Id.run (g a)) (s : S) :
    ((p >>= f).run s).1 = Id.run (q >>= g) :=
  bind_rel Eq eq (fun a _ h => h ▸ next a) s

theorem fold_result (f : A → B → StateM S A) (g : A → B → Id A)
    (eq : ∀ a b s, ((f a b).run s).1 = Id.run (g a b))
    (xs : List B) (a : A) (s : S) :
    ((xs.foldlM f a).run s).1 = Id.run (xs.foldlM g a) :=
  fold_rel Eq f g (fun a _ h => by cases h; exact eq a) xs rfl s

end StateM
