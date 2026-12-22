# A protocol as a list of rounds

Start with [Round.lean](Round.lean), then read [the protocols](Protocols.lean)
and the [four-party example](Examples/Period.lean). This prototype sits
alongside the [existing implementation](../verity/README.md).

A round names a party, lists earlier messages, declares a private input,
computes a message and marks whether the result is an output. Its position in the list is the
message's index.

## One private input per round

`g.project p` selects the rounds of party `p`. When each round runs, its
function receives two arguments.

```python
private_input = provide(round.private_input)
message = round.function(private_input, earlier_messages)
```

A request is fixed when the protocol is built. Its answer arrives when
the round runs. Lean checks the party and the type of the answer. A
provider sees only the request. A round with no request skips the provider. A prover can supply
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

The same provider supplies recorded values by request in the direct and
recursive protocols. It has no copy of their schedules. In the memory
example the prover requests its store. The round function uses the address
message to select a word. When the reply arrives the attester requests a
measurement for that read. Delaying the second read leaves the entire
earlier transcript unchanged.

A missing dependency prevents a request. An unavailable answer or an
aborted message propagates only through dependent rounds. An independent
round can finish. A verdict of zero is a completed result.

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
