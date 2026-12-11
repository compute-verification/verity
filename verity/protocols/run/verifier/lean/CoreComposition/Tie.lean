module

/-!
A tie: subprotocols that must name one value, each reading the values it names off its case, the way onsite's space and
bandwidth subprotocols must be on one store (`Core.Onsite.store`). This file holds the tie and the case only, so a list
(`CoreComposition.List`) reads them and nothing of the older composition, which holds a tie in `CoreComposition.TiedSame`.
-/

@[expose] public section

namespace Core.Composition

/-- A subprotocol's case: its id and the three things its `answer` reads, the parameters as canonical JSON text. -/
structure Case where
  id : String
  params : String
  commitment : ByteArray
  evidence : ByteArray

/-- The subprotocols `names` must all name one value, `what`, each naming the values its function reads off its case
(`none`: the case doesn't decode, and the subprotocol rejects). -/
structure Tie where
  what : String
  names : List (String × (Case → Option (List ByteArray)))

end Core.Composition
