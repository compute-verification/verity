namespace Verity.Storage
variable {n : Nat}

/-- No more than e addresses fail for a fixed pre-query state. -/
def high (e : Nat) (pass : Fin n → Bool) : Bool :=
  decide (n ≤ (List.finRange n).countP pass + e)

/-- Query one uniform address at each history. A refusal cannot count
    as a successful read. A storage bound additionally needs a recovery
    argument and a bound on all information available by the deadline. -/
def OneRead {H : Type} (histories : List H) (pass : H → Fin n → Bool) (e : Nat) : Prop :=
  (histories.flatMap fun h => (List.finRange n).map (Prod.mk h)).countP
    (fun w => pass w.1 w.2) ≤
    (n-(e+1)) * histories.length + (e+1) * histories.countP (high e ∘ pass)

end Verity.Storage
