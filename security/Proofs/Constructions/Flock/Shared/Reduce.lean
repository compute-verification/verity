module

public import constructions.Flock.Verifier.Sumchecks
public import Proofs.Flock.Soundness.Refine.Exec

/-!
# A sumcheck's rounds as a fold, for any way of holding a number
-/

@[expose] public section

set_option autoImplicit false

namespace FlockArgument.Shared

open Flock Transcript FlockSoundness.Refine
open Verity.Flock.Argument.Verifier
open Verity.Local (steps)

variable {A : Type} [Inhabited A] (h : Held A)

/-- `n` rounds of a sumcheck on the claim, at the coins `c 0, c 1, …`: the claim and the coins pushed. -/
def foldRounds (s : Sumcheck A) (coordinates : Array F128) (p : Proof) (c : ℕ → F128) (n : ℕ) (x : A) :
    A × Array F128 :=
  (List.range' 0 n).foldl (fun st i => (s.next i coordinates st.1 (s.message p i) (c i), st.2.push (c i))) (x, #[])

end FlockArgument.Shared
