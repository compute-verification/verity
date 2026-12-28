import constructions.Break.Collision
import constructions.Break.Count

/-!
# Breaks returned, and how often

The one form in which a construction's theorem says "the good conclusion holds, or a commitment, hash
or signature was broken", and the one count of how often the break happens. Every library imports it.

A commitment always has collisions, so binding is never assumed: a break stated as "a collision
EXISTS" is true of every real hash and leaves the theorem saying nothing. A break is DATA of this run,
returned by a FINDER built from the prover, and "accepted but wrong" is bounded by how often that
finder succeeds.

* `Collision opens`: one commitment, two different values, each with an opening `opens` accepts. A
  hash is the commitment whose opening is its equation (`Hash`, `HashCollision`, `HashCollision.mk`).
  The proposed `Collision (hash : α → β)` is the special case; the opening form is taken because most
  constructions commit by a scheme's opening check (a Merkle path), with no function from an opening
  to its commitment to collide. `Forgery verify signed`: a signature that verifies under a key, on a
  message that key's signer did not sign.
* `Finder Run B`: from one run's data, the prover's messages and the coins, the break that data holds,
  or none. A finder over pairs of runs is a finder whose runs are pairs. `Finder.map` composes a
  reduction (a Merkle collision to a hash collision).
* ONE execution: an "or a break" theorem returns `f w = some b`, never `∃ b`.
* COUNT, `Finder.count`: if every accepted run with `bad` makes the finder return some break,
  `hits runs (accepted ∧ bad) ≤ hits runs f.Finds`. `Finder.count_le`: with the finder's success at
  most κ, so is `accepted ∧ bad`. `Finder.charge`: a headline that counted the runs with no break
  gains κ as its error term, named "break returned; bounded by the finder's success κ".
* The finder's success κ is the deployed tree's: `Proofs.Constructions.Finder` makes a finder whose
  breaks are collisions of SHA-512 a `Claims.Finder` and its count `F.Pr H`, the quantity Flock's
  `FindersBelow` bounds.

Core's `Verity.Security.Collision` is fixed to its `Commitment Blind width`, a function of slot,
value and randomness: it is `Collision.ofCore`'s case of this one, and a collision refutes Core's
`Binding` of its opening relation (`Collision.not_binding`). Core's `Binding.count` and
`Binding.declaration` take binding as a hypothesis; a construction uses them on the runs where its
finder returns nothing and charges the rest through `Finder.charge`.
-/
