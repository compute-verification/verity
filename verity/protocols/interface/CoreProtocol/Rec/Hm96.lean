module

public import CoreProtocol.Rec
public import Commitments.Hm96

/-!
The hiding commitment `hm96-sha512/v1` under its default key, as recursion's commitment scheme.
-/

@[expose] public section

namespace Core.Rec

/-- A commitment to a message is the commit string `b ‖ c` of the message's SHA-512 digest. -/
def hm96 : Com where
  id := Flock.Hm96.sha512.name
  size := 2 * Flock.Hm96.sha512.digestBytes
  salt := Flock.Hm96.sha512.saltBytes
  commit message salt := Flock.Hm96.Default512.commitString (Flock.Sha512.hash message) salt

end Core.Rec
