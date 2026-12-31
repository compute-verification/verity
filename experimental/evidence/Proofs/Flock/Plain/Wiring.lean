module

public import constructions.Flock.Plain.Program

@[expose] public section

/- The first pass unfolds the program spine. The second reduces the named
   wiring to typed values. Use simp -index there because products hide
   sums of ports behind Layout.Port. -/
set_option autoImplicit false
namespace Constructions.Flock.Plain
open Verity.Dataflow Layout
namespace Wiring
variable {I J K O : Type}

theorem let_eq (p : Program Op Tag J K) (w : J → I) (q : Program Op Tag (I ⊕ K) O)
    (x : I → Bool) :
    run (.let p w q) x = run q (Sum.elim x (run p (x ∘ w))) := rfl
theorem ret_eq (w : O → I) (x : I → Bool) : run (.ret w) x = x ∘ w := rfl
theorem place_eq (l : Party) (p : Program Op Tag I O) : run (atParty l p) = run p := rfl
theorem name_eq (s : String) (p : Program Op Tag I O) : run (named s p) = run p := rfl
theorem reassoc (f : K → Bool) (g : J → K) (h : I → J) :
    f ∘ (g ∘ h) = (f ∘ g) ∘ h := rfl
variable {A B : Type} [Layout A] [Layout B] (a : A) (b : B)
theorem fst (v : A × B) : encode v ∘ Sum.inl = encode v.1 := rfl
theorem snd (v : A × B) : encode v ∘ Sum.inr = encode v.2 := rfl
theorem pair : Sum.elim (encode a) (encode b) = encode (a,b) := rfl
end Wiring

end Constructions.Flock.Plain
