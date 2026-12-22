# A protocol as a list of rounds

This prototype sits alongside [the existing implementation](../verity/README.md).
Start with [Round.lean](Round.lean), then read [the protocols](Protocols.lean).
The four-party [example](Examples/Period.lean) combines them for one matrix product.

A round says **who computes, which earlier messages they receive, what they
compute, and whether the result is an output**. A protocol is a list of
these rounds. A position in the list is the message's index.

## What does a party run?

`g.project p x t` selects party `p` and supplies its private input `x` and
random tape `t` once. Each remaining function takes only its listed messages.
The tape can be a record of random choices. For example, the verifier in
[the matrix example](Examples/Matrix.lean) has the registration as input
and four choices on its tape. The prover has its own data and no access
to that tape.

| Round | Party | Messages received | Result |
| --- | --- | --- | --- |
| 0 | Prover | — | Commitments to the inputs and outputs of stage-one blocks |
| 1 | Verifier | 0 | Stage-one challenge |
| 2 | Prover | 1 | Commitments for the stage-two blocks in the sample |
| 3 | Verifier | 2 | Stage-two challenge |
| 4 | Prover | 1, 3 | First proof frame |
| 5 | Prover | 1, 3 | Second proof frame |
| 6 | Verifier | 4, 5, 0, 1, 2, 3 | Verdict |

Both challenges can be chosen before the first round. The verifier must
receive message 2 before releasing the second challenge to the prover.
Listing 2 as an input to round 3 expresses this order even though the
challenge function ignores the contents of 2.

A party remembers inputs and results from its earlier rounds across all
children. `known` lists those indices. If another protocol already gave
the prover the second challenge, restricting the inputs to round 2 would
give no protection against an arbitrary prover.

## Composition

* `precompose` selects each child's private input and tape from its parent's
  data for that same party. Two copies of the same protocol use the same
  coins by default. To run them with separate coins, the parent can give
  one copy the first part of its tape and the other copy the second part.
* `connect` supplies the parent's labelled results as the child's first
  inputs. The parent can give SPOT and PoUW one common declaration this way.
* `interleave` takes the next round of each child in turn. It checks local
  references before assigning global indices. Each child retains its own
  order. The parent chooses which inputs to share.
* `conjunction` removes output labels and appends a verifier round that
  reads the previous verdicts. It requires verifier-owned outputs.
  `followedBy` instead keeps both periods' outputs.

An absent result propagates through the rounds that need it. Independent
rounds can still finish. A verdict of zero is a completed result.

Lean proves that renumbering rounds commutes with binding their private
inputs and tapes. It also proves that running a child after `precompose`
equals running it directly on the selected inputs and coins. This holds
for the entire execution and for each party’s projected algorithm.

[Recursion](Recursion.lean) replaces the verifier's reads of prover replies
with reads of commitments. It requires a proof that, for a fixed tape,
each intermediate verifier function ignores both the private input and
the contents of prior messages. During replay, the verifier recomputes
those challenges from the same tape and compares them with the transcript.
[The nested example](Examples/Composition.lean) uses separate inner and
outer bits and checks what happens when replay swaps them.

The caller supplies the tapes. Their distribution and independence are
separate security assumptions. The two-period example supplies recorded
measurements for each period. It does not model live inputs arriving
during a period.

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
