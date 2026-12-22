# A protocol as a list of rounds

Start with [Round.lean](Round.lean), then read [the protocols](Protocols.lean)
and the [four-party example](Examples/Period.lean). This prototype sits
alongside the [existing implementation](../verity/README.md).

A round names a party, lists earlier messages, computes a message and
marks whether the result is an output. Its position in the list is the
message's index.

## One private input per round

`g.project p` selects the rounds of party `p`. When each round runs, its
function receives two arguments.

```python
message = round.function(private_input, earlier_messages)
```

The private input is whatever this invocation needs. A prover can supply
the same witness twice. A verifier can supply a fresh random string.
A memory attester can supply the elapsed time of a read that just finished.
A round with no private data can take the unit value.

For example, in two-stage SPOT with [Flock's two proof frames](Examples/Matrix.lean),
the verifier receives a commitment before issuing each challenge. The
challenge function ignores the commitment's contents. Its presence in
the input list still fixes the order of disclosure.

| Round | Party | Messages received | Private input | Result |
| --- | --- | --- | --- | --- |
| 0 | Prover | — | Witness | Commitments to stage-one inputs and outputs |
| 1 | Verifier | 0 | Random bits | Stage-one challenge |
| 2 | Prover | 1 | Witness | Commitments to stage-two inputs and outputs within the first sample |
| 3 | Verifier | 2 | Random bits | Stage-two challenge |
| 4 | Prover | 1, 3 | Witness | First proof frame |
| 5 | Prover | 1, 3 | Witness | Second proof frame |
| 6 | Verifier | 4, 5, 0, 1, 2, 3 | — | Verdict |

A party can remember messages from any of its earlier rounds, including
other protocols. `known` lists the indices released to it and its prior
results. If another protocol already disclosed the second challenge,
restricting the inputs to round 2 would give no protection against an
arbitrary prover.

## Composition

* `connect` supplies one protocol's labelled results as the next protocol's
  first inputs. SPOT and PoUW can read the same declaration this way.
* `interleave` takes one turn per child, preserving each child's order
  and renumbering the message references. Lean proves that a round given
  the same private value and corresponding messages computes the same result.
* `conjunction` removes verifier output labels and appends a verifier round
  that reads those results and computes their conjunction. `followedBy`
  keeps each period's outputs.

[Recursion](Recursion.lean) replaces verifier reads of prover replies with
reads of commitments. It requires a proof that each intermediate verifier
round forwards exactly the challenge supplied to that round. The final
check uses the actual challenge messages from the transcript. The outer
argument supplies the openings. The [nested example](Examples/Composition.lean)
checks that substituting a different outer bit for an inner opening fails.

## What the examples check

The reference simulator takes one list of private values per participating
party, in the order of that party's projected rounds. Only the current
value reaches a round. An abort propagates through dependent rounds.
Each still occupies its place in the list so independent rounds receive
the intended inputs. A verdict of zero is a completed result.

The four-party example uses the same `weave` operation to interleave
rounds and recorded inputs. This matters because wrapping SPOT changes
the order of SPOT and PoUW challenges. The example also checks that
delaying the second memory read leaves the entire earlier transcript
unchanged.

The proof frames and openings are transparent. The clock readings and
network observations are recorded inputs. Authentic measurements, fresh
randomness, consistency of repeated private values and the security of
the supplied argument are separate obligations.

With Lean 4.34.0, run from `experimental/`.

```sh
bash rounds/check.sh --core
bash rounds/check.sh
```

The first command needs only this folder. The second adds matrix arithmetic,
row encoding, the Flock frame codec, memory checks and the network report.
Both replay the new modules with `leanchecker`.
