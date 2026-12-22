import security.Definitions.Argument

/-! Facts about the properties of an argument that hold for every
    construction. They read no protocol and no execution model. -/
set_option autoImplicit false
namespace Verity.Security

variable {Statement Witness Witness' Prover Verifier Coins Tape Transcript : Type}

/-- Completeness pulls back along a witness map. If `compile` carries
    every witness of `relation'` to a witness of `relation`, the honest
    prover on the compiled witness is complete for `relation'`, with the
    bound read at the compiled witness. -/
theorem Complete.pullback {relation : Statement → Witness → Prop}
    {relation' : Statement → Witness' → Prop}
    {honest : Statement → Witness → Tape → Prover} {verifier : Coins → Verifier}
    {run : Prover → Verifier → Statement → Transcript}
    {accepts : Statement → Transcript → Prop}
    {within : Statement → Witness → (Tape × Coins → Prop) → Prop}
    (complete : Complete relation honest verifier run accepts within)
    (compile : Statement → Witness' → Witness)
    (keeps : ∀ x w, relation' x w → relation x (compile x w)) :
    Complete relation' (fun x w => honest x (compile x w)) verifier run accepts
      (fun x w => within x (compile x w)) :=
  fun x w related => complete x (compile x w) (keeps x w related)

end Verity.Security
