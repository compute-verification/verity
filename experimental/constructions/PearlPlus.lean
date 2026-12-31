module

public import constructions.PearlPlus.Protocol
public import constructions.PearlPlus.Exchange
public import constructions.PearlPlus.Count
public import constructions.PearlPlus.Sound
public import constructions.PearlPlus.Converse
public import constructions.PearlPlus.Headline
public import constructions.PearlPlus.Accounting
public import constructions.PearlPlus.Numbers
public import constructions.PearlPlus.Instance
public import constructions.PearlPlus.Open
public import constructions.PearlPlus.Breaks
public import constructions.PearlPlus.Complete
public import constructions.PearlPlus.Satisfiable
public import constructions.PearlPlus.Matches
public import constructions.PearlPlus.MatrixWords
public import constructions.PearlPlus.Masked

/-! # Pearl+

## Calculation

Start with `Common/Matmul.lean`. Fix the arithmetic of one dot product, multiply A and B,
then restrict the result to a tile. `Modular.multiply_tile` proves that restricting the
operands and the original noise factors first gives the same result. The challenge
determines the noise for the whole multiplication. Changing a draw never regenerates it.

`Modular.masked` takes the two masks and the two operands as named bundles.
Given correct addition, subtraction and dot products, `Modular.masked_eq` proves
that the outputs are AB and (A + L)(B + R) modulo 2^16. `Modular.product` implements
each dot product by scanning pairs of 16-bit words. The circuit computes the
masked product once for both outputs. The verifier needs only its selected words.
The program and opening check use the same scalar identity, `Modular.unmask`.

* `Toy.modular_words` connects the typed calculation modulo 2^16 to the words
  the verifier reads. `Toy.denoises` proves exact recovery for both toy samplers.
* `d1_reference` and `ncp_reference` compare both outputs with the integer protocols.
  `d1_correct` and `ncp_correct` give exactness on signed 7-bit inputs for k ≤ 2¹⁹ − 1.
* `TwoRows.useful` and `TwoRows.agrees` compare a 2×1 integer example with
  two binary products. `TwoRows.bounds` gives the gate, source and communication
  bounds for the low bits of the two accumulators. The example uses three
  independent challenge bits and lies outside the deployed shape range.
* `pearlFP8_checkedTile` in `MatmulVerifier.lean` compares the verifier's product calculation
  with the full multiplication in `evidence/Constructions/Accounting/Matmul.lean`.
  For valid selected rows, a successful calculation returns exactly the selected
  words of C and U in order, including repeats. Both computations also agree on
  the BF16 conversion of U, including failure.
* `pearlFP8_reference` and `pearlFP4_reference` recover the reference layout
  and noise. Each format's `noisyMatmul_reference` compares the arithmetic with
  its numerical model. `pearlFP4_response_eq` shows why changing the application conversion
  leaves the checked words alone.
* `Scheme.decodedProduct` pairs a decoded value with the checked product. `Scheme.leaves`
  relates the honest commitment to those same words in `Witness.inputs` order.
  A failed product keeps the wire format's zero placeholder.

## Execution and accounting

Read `Protocol.lean` for the placed program and `Exchange.lean` for execution.
`Sound.lean` covers any prover. `Instance.lean` instantiates the general results
and runs both the honest and forged provers.

The declaration fixes the roots of B. `program` issues a challenge, receives a
ticket committing the digests, issues the sample challenge and receives the selected rows
and paths. `ticket_fixed` fixes the ticket before sampling. The prover chooses the calls
and their sizes after the first challenge.

* `projected_eq` proves agreement with the deployed graph on the verdict, first reply
  and every delivered message up to a refusal. The verifier's final test is local.
* `verdict_eq`, `accepted` and `opened_holds` give `Tile.Holds` for each requested tile.
  `EverySampledProduct.of_verdict` keeps repeated draws and their separate work flags.
  `Tile.Holds.result` transports an arithmetic law to the opened inputs.
* `holds_binds` compares two openings. Different rows yield a commitment collision
  through `findBreak_mem`. Under `BreakCollides`, `holds_binds_hash` returns a hash
  collision. `SaltCollides` is separate. `Collide.same_none` and `Collide.differ_collides`
  exercise the two cases.
* `complete` assumes `SampleBelow` and `Servable`. Only the trees used by the prover
  must open, each in its own domain. Only the messages it constructs must round-trip.
  `Toy.sampleBelow` and `deployed_sampleBelow` establish the sampler premise.

## Sampling

For one prover and first challenge, a tile is excluded if no listed sample gives an
accepted opening within the work bound (`CanOpenWithinBound.holds`). Different tiles may use
different samples. If x draws exceed the bound, `headline` counts accepted runs where
excluded tiles hold at least num x / den of the tickets. It uses `small` to bound `miss`
by cap / den^t and adds η sources per first challenge under `Within`.

At 44 draws with none over the bound, `point` gives 1/100 for a tenth of the tickets,
plus the sampling error. `satisfiable` realizes the hypotheses with a toy hash and
uniform digits (`within_digits`, `digits_within`, `direct`). For three draws,
`epsilon_three` is about 78.5%. No useful η is proved for the SHA-512 sample.
See `sample_not_uniform` and `within_all` for the limits of these bounds.

## Deployed check

* `refines_declared` maps an accepted version-2 run with positive ticket weight to
  `checks` on its words or returns a coin, salt or fold collision. `refines_reference`
  relates library draws to the deployed plan. Under `premises_declared`,
  `opened_product` gives the digest and `deployed_within` bound for a requested tile,
  on its stated range, before the final BF16 conversion. The check can accept a tile
  that exceeds the work bound.
* `refines_excluded` covers additional exclusion tiles. The word check omits served
  output openings. `converse_tile` applies without them. Generic completeness for
  the deployed honest prover remains open.
* `deployed_sound` specializes the count. `deployed_count` uses `lift` for a fixed
  prover, in-scope runs, `Fits`, no returned collision and `WithinAt`.
* `sampling_bound` supplies the sampling premise of `Verity.Compute.trace_recovery`.
  The circuit premises remain separate. `matches_operands` requires fixed wiring
  and the same first draw for each selected tile across accepted runs.
  `Toy.instance_matches` illustrates it. `saving_operands` applies to that family
  when the bits are novel. A digest alone does not locate product wires.
-/

@[expose] public section
