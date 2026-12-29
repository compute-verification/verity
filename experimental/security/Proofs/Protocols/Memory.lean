module

public import security.Proofs.Finite

/-! PoUS and PoUB charge the same kind of information at different times.

    PoUS fixes a response for each possible address using the information
    available before the query, including any help that could affect it.
    Failed addresses can be supplied by a correction.

    PoUB fixes the receipt table before the opening position is known.
    The observation includes the starting cache and all arrivals through
    the deadline. Collisions may require additional bits for recovery.

    In both proofs vary the registered data R and a second target X.
    The same observation must serve both. Count distinct observations
    jointly, including timing, addresses and control. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Accounting

theorem memory {R X K A Table : Type} {n m : Nat}
    {good : R × X → Prop} {seen : R × X → K} {extra : R × X → A}
    (worlds : List (R × X)) (unique : worlds.Nodup)
    (limit : possibilities good seen n) (ambiguity : possibilities good extra m)
    (table : R × X → Table)
    (fixed : ∀ u v, good u → good v → seen u = seen v → table u = table v)
    (recover : ∀ u v, good u → good v → table u = table v → extra u = extra v → u.1 = v.1)
    (target : ∀ u v, good u → good v → seen u = seen v → u.1 = v.1 → u.2 = v.2) :
    hits worlds good ≤ n*m := by
  apply (limit.pair ambiguity).count worlds unique
  intro u v a b same
  obtain ⟨obs,aux⟩ := Prod.mk.inj same
  have eq := recover u v a b (fixed u v a b obs) aux
  exact Prod.ext eq (target u v a b obs eq)

end Verity.Accounting
