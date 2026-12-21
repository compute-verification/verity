import verity.circuits.Description

/-! PoUW compares a tuple of declared bits with the actual trace.
    A position can denote a bit of any nominated product in any period.
    In an application, instantiate v by projecting the common declaration.
    E specifies exactly which inputs can vary. -/
set_option autoImplicit false
namespace Verity.PoUW
variable {W G I : Type}

/-- One run. The ordered inputs to an observed operation carry the
    designated values. An absent input cannot stand for a zero bit. -/
def Materialized (τ : G → Bool) (v : I → Bool) (source : I → Option G) :=
  ∀ i, (source i).map τ = some (v i)

/-- One actual source per selected position throughout E.
    S selects eligible sources, for example the computed gates in a block.
    The same gate may supply multiple positions. -/
def Matches (E : W → Prop) (τ : W → G → Bool) (v : W → I → Bool)
    (S : G → Prop) (selected : I → Prop) :=
  ∀ i, selected i → ∃ g, S g ∧ ∀ w, E w → τ w g = v w i

/-- Different functions need distinct sources. A difference at a single
    run per pair suffices. Use this only when adding credits. -/
def DistinctOn (E : W → Prop) (v : W → I → Bool) (positions : List I) :=
  positions.Pairwise fun i j => ∃ w, E w ∧ v w i ≠ v w j

end Verity.PoUW
