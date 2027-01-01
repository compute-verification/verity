module

@[expose] public section
set_option autoImplicit false
namespace MonadAttach
variable {M : Type → Type} [Monad M] [MonadAttach M] {A B C D : Type}

/-- Every result the implementation can return is related to the specification. -/
def Refines (R : A → B → Prop) (p : M A) (q : Id B) : Prop :=
  ∀ a, CanReturn p a → R a (Id.run q)

namespace Refines
variable [LawfulMonad M] [LawfulMonadAttach M]

theorem pure_rel {R : A → B → Prop} {a : A} {b : B} (h : R a b) :
    Refines R (pure a : M A) (pure b) := by
  intro x hx
  rw [← LawfulMonadAttach.eq_of_canReturn_pure hx]
  exact h

theorem bind_rel (R : A → B → Prop) {T : C → D → Prop}
    {p : M A} {q : Id B} {f : A → M C} {g : B → Id D}
    (step : Refines R p q)
    (next : ∀ a b, R a b → Refines T (f a) (g b)) :
    Refines T (p >>= f) (q >>= g) := by
  intro x hx
  obtain ⟨a,ha,hx⟩ := LawfulMonadAttach.canReturn_bind_imp' hx
  exact next a _ (step a ha) x hx

theorem fold_rel (R : A → B → Prop) (f : A → C → M A) (g : B → C → Id B)
    (step : ∀ a b, R a b → ∀ x, Refines R (f a x) (g b x))
    (xs : List C) {a : A} {b : B} (init : R a b) :
    Refines R (xs.foldlM f a) (xs.foldlM g b) := by
  induction xs generalizing a b with
  | nil => exact pure_rel init
  | cons x xs ih =>
    rw [List.foldlM_cons,List.foldlM_cons]
    exact bind_rel R (step a b init x) (fun _ _ h => ih h)

theorem bind_eq {T : C → D → Prop} {p : M A} {q : Id A} {f : A → M C} {g : A → Id D}
    (step : Refines Eq p q)
    (next : ∀ a, Refines T (f a) (g a)) :
    Refines T (p >>= f) (q >>= g) :=
  bind_rel Eq step (fun a _ h => h ▸ next a)

end Refines
end MonadAttach

namespace StateM
open MonadAttach
variable {A B C D S : Type}

theorem refines_iff {R : A → B → Prop} {p : StateM S A} {q : Id B} :
    Refines R p q ↔ ∀ s, R ((p.run s).1) (Id.run q) := by
  constructor
  · intro h s
    exact h _ ⟨s,(p.run s).2,rfl⟩
  · rintro h a ⟨s,t,e⟩
    change p.run s = (a,t) at e
    have eq := h s
    rwa [e] at eq

theorem bind_result {p : StateM S A} {q : Id A} {f : A → StateM S B} {g : A → Id B}
    (eq : ∀ s, (p.run s).1 = Id.run q)
    (next : ∀ a s, ((f a).run s).1 = Id.run (g a)) (s : S) :
    ((p >>= f).run s).1 = Id.run (q >>= g) :=
  refines_iff.mp (Refines.bind_eq (refines_iff.mpr eq) (fun a => refines_iff.mpr (next a))) s

theorem fold_result (f : A → B → StateM S A) (g : A → B → Id A)
    (eq : ∀ a b s, ((f a b).run s).1 = Id.run (g a b))
    (xs : List B) (a : A) (s : S) :
    ((xs.foldlM f a).run s).1 = Id.run (xs.foldlM g a) :=
  refines_iff.mp (Refines.fold_rel Eq f g
    (fun a _ h x => by cases h; exact refines_iff.mpr (eq a x)) xs rfl) s

end StateM
