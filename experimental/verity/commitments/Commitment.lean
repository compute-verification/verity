import verity.protocols.Message

namespace Verity

/-- Commit to a message at a particular position using private randomness.
    The construction chooses both the randomness type and the tag width. -/
abbrev Commitment (Blind : Type) (width : Nat) :=
  Nat → {n : Nat} → Bits n → Blind → Bits width

def Commitment.opens {Blind : Type} {width n : Nat} (commit : Commitment Blind width)
    (slot : Nat) (value : Bits n) (blind : Blind) (tag : Bits width) : Bool :=
  List.ofFn (commit slot value blind) == List.ofFn tag

end Verity
