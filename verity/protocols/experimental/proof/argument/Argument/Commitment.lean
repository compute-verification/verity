/-
A commitment scheme as a compiler takes it.
-/
module

public import Base.Bytes

@[expose] public section

namespace ProofLayer

/-- **A commitment scheme**: `commit message salt` is `size` bytes, under a salt of `salt` bytes that opens it. It binds
when no two openings of one commitment differ, and hides when a commitment under a fresh salt says nothing of its
message. -/
structure Scheme where
  /-- Its id and version. -/
  id : String
  salt : Nat
  size : Nat
  commit : ByteArray → ByteArray → ByteArray

/-- `salt` opens `commitment` to `message`. -/
def Scheme.opens (c : Scheme) (commitment message salt : ByteArray) : Bool :=
  salt.size == c.salt && c.commit message salt == commitment

end ProofLayer
