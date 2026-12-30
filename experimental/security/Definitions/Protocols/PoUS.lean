module

/-! Proof of useful space. Freeze the history just before the address
    challenge. A successful timed read must return the designated word.
    The hardware model separately bounds what can arrive in time. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.PoUS
variable {W Word : Type} {n : Nat}

def Reads (store reply : W → Fin n → Word) (pass : W → Fin n → Bool) :=
  ∀ w i, pass w i = true → reply w i = store w i

/-- At most e addresses fail, counting refusals and late replies. -/
def high (e : Nat) (pass : Fin n → Bool) : Bool :=
  decide (n ≤ (List.finRange n).countP pass + e)

end Verity.PoUS
