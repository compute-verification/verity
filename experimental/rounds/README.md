# A protocol as a list of rounds

This prototype sits alongside [the existing implementation](../verity/README.md).
Start with [Round.lean](Round.lean), then read [the protocols](Protocols.lean).
The four-party [example](Examples/Period.lean) combines them for one matrix product.

A round says **who computes, which earlier messages they receive, what they
compute, and whether the result is an output**. Its function also receives
that party's private input, including any randomness. A protocol is a list
of these rounds. A position in the list is the message's index.

## When does a party learn a message?

| Index | Party | Inputs | Result |
| --- | --- | --- | --- |
| 0 | Verifier | — | A private random bit |
| 1 | Prover | — | A guess |
| 2 | Verifier | 0, 1 | Whether the bits agree |
| 3 | Prover | 0 | A copy of the bit |

The verifier gets the guess before the prover gets the bit. No simultaneous
step is needed. The verifier could equally well choose the bit after receiving
the guess. SPOT does precisely this with a commitment as input. Its challenge
function ignores the commitment's contents, yet the verifier must receive it
before issuing the challenge.

A reference function reads just its listed messages. A party can remember
everything it received in *any* earlier round, including another child's
rounds. `known` lists these indices and its own earlier results. Moving round 3
before round 1 changes what the prover knows even though round 1 still takes
no inputs. [The comparison](Examples/Composition.lean) checks both orders.
An implementation must preserve the order of disclosures. For an arbitrary
prover, a private computation alone gives the verifier no evidence that a
reply was fixed.

## Composition

* `connect` supplies the parent's labelled results as the child's first
  inputs. The parent can give SPOT and PoUW one common declaration this way.
* `interleave` takes the next round of each child in turn. It checks local
  references before assigning global indices. Each child retains its own
  order. The parent chooses which inputs to share.
* `conjunction` removes output labels and appends a verifier round that
  reads the previous verdicts. It requires verifier-owned outputs.
  `followedBy` instead keeps both periods' outputs.
* `project` filters by party. An absent result propagates through the
  rounds that need it. An independent round can still finish. A verdict
  of zero is a completed result.

Lean proves the reference function respects its input list, including after
reindexing when the corresponding messages and private input agree. The
index of a round can change during composition. The caller must supply the
intended private inputs at the new indices. Equal functions alone do not
justify sharing their coins. A valid list only establishes that references
point backwards. It gives no general security theorem about interleaving.

[Recursion](Recursion.lean) replaces the verifier's reads of prover replies
with reads of commitments. It requires a proof that each intermediate
verifier function ignores message contents for fixed private input.
Freshness and independence of the private coins remain separate assumptions.

## Checks

With Lean 4.34.0, run from `experimental/`.

```sh
bash rounds/check.sh --core
bash rounds/check.sh
```

The first command needs only this folder. The second adds the repository's
matrix arithmetic, row encoding, Flock frame codec, memory checks and network
report. Both run the Lean checks and replay the new modules with `leanchecker`.

The example uses a fixed two-by-two circuit. The declaration carries the
eight operand rows and four output rows. SPOT selects a dot product, then
one of its two multiply-add steps. PoUW separately samples a Pearl+ tile.
The verifier and memory attester compare the registered rows. The checks
include late and missing data, an abort partway through the proof, and two
successive periods.

The frames carry clear bytes and the test argument discloses its openings.
The timings and network observations are fixture inputs. These checks
exercise composition. They establish neither Flock soundness nor privacy
nor a measured resource bound.
