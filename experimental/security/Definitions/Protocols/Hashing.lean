module

public import security.Definitions.Finite

/-! A finite one-query experiment. Fix the whole base run x, including
    the challenge, prover state and all other randomness. Then draw h.
    The response can depend on h only through the optional query result. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Security.Hashing
variable {X H D : Type} {N : Nat}

def trials (xs : List X) (hs : List H) :=
  xs.flatMap fun x => hs.map (Prod.mk x)

/-- Only the one- and two-point laws are used. The table may be much
    smaller than the set of all functions. -/
structure Fresh (hs : List H) (hash : H → D → Fin N) : Prop where
  uniform : ∀ t d, N * hits hs (fun h => hash h t = d) ≤ hs.length
  pair : ∀ q t, q ≠ t → ∀ d e,
    N * hits hs (fun h => hash h q = d ∧ hash h t = e) ≤ hits hs (fun h => hash h q = d)

/-- Both no query and no answer are allowed. -/
def answer (hash : H → D → Fin N) (query : X → Option D)
    (respond : X → Option (Fin N) → Option (Fin N)) (w : X × H) :=
  respond w.1 ((query w.1).map (hash w.2))

def Correct (hash : H → D → Fin N) (target : X → D) (query : X → Option D)
    (respond : X → Option (Fin N) → Option (Fin N)) (w : X × H) :=
  answer hash query respond w = some (hash w.2 (target w.1))

end Verity.Security.Hashing
