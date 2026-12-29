import constructions.PoUB.Protocol
import constructions.PoUB.Honest
import constructions.PoUB.Run
import constructions.PoUB.Sound
import constructions.PoUB.Count
import constructions.PoUB.Headline
import constructions.PoUB.Breaks
import constructions.PoUB.Numbers
import constructions.PoUB.Open

/-! # Proof of useful bandwidth, by sketch receipts

In each pass the prover sketches units of one registered store under a seed and commits a receipt for
each. A sample of the receipts is opened. The graph is one chain of turns (`Protocol.lean`: `graph`):
the first challenge; for each window the pass roots, the next window's challenge, its closing coin,
the openings; the memory attester's close; the verdict. The attester draws every challenge.

In Core's design. Computation: none: the useful work reads units of the store, and no output of it is in
the code. Construction: `receipts`, whose additional values T are one sketch receipt a unit; `y = f x` is
not stated, for want of a y. Response: a digest of a sketch, each pass's root over its receipts, with
openings of the sampled units' data. Handoff: no `Matches` theorem; missing is that a receipt's sketch was
on the prover's wires before the closing coin, which needs an argument through the root's hash inputs.
Program form: plain Lean functions called from the graph's rounds; none is in Core's Dataflow yet.

## (i) What the prover has to solve

Fixed before each challenge:
* Before the first: the declaration (`Params`, a Lean parameter no message carries: the windows, samples a
  window, fewest passes, most receipts, units of each pass, store's root, first root), the primitives
  (`Scheme`, another), the prover.
* Before a window's closing coin: the window's pass roots (`messages_fixed`, `words_fixed`: any prover,
  as the coins vary, no assumption).

Still the prover's choice:
* After a window's challenge: the number of passes and their roots, one after another. Pass i's seed
  is `seed challenge i previousRoot`, so the prover influences every seed after the first.
* After the closing coin: the openings, and everything later.

## (ii) What acceptance establishes

* `accepted_holds`. ONE execution, no assumption. Every receipt a closing coin samples is opened:
  data on the store's root at the plan's unit, whose `receipt seed unit (sketch seed data)` is on
  the pass's root. A receipt binds the sketch of the data under the seed, and no more of the data.
* `store_or_break`. ONE execution, any store with a path for each unit: each sampled receipt's
  opening in the run's openings message is the store's datum. Break returned otherwise: the finder
  `storePair` of the run returns that opening beside the store's, a collision of the store's commitment
  (`Common.Opened`). Nothing bounds how often yet.
  `closing_coin`: the sampling coin is the attester's.
* `headline`. COUNT over the attester's coins, any ONE prover, any window sizes up to the cap: the runs
  accepted while more than a/b of the session's receipts are wrong are at most num/den of the runs. A
  receipt is wrong when the prover shows it at no value of its window's closing coin (`Shown`, `wrong`).
  (a) The set is over the executions that share the coins before the closing coin; the ONE that happened
  shows only the sampled receipts. (b) "Not wrong" does not say the value under the pass's root is unique.
  That is `continuations_or_break`: two continuations of one prover open a receipt to one value, or the
  finder `continuationPair` returns their two openings, a collision of the pass's commitment; how often is
  the deployed package's `binding_graph` (`6·2^-119` at `2^100` SHA-512 calls). (c) The error is paid once,
  at the first window with more than a/b wrong: `first_bad`.
* By evaluation: an honest run accepted; wrong data, too few passes, an abort not (`Honest.lean`). At a store
  digest of 2 bits the finder returns nothing on an honest run (`honest_none`), and a cheat's two data
  (`cheat_collides`).
* `point`. The headline with no hypothesis left, at the digit sampler (`digits_fair` proves `Fair`).

Not established:
* That the bytes of a unit crossed a particular interface, or that a particular device made the
  sketches: the check reads messages only.
* The cost of a sketch. Its width bounds what a count over the receipts can show, not its price.
* `Pooled` (`Open.lean`), a `Prop` still to be proved: the count that charges every window, at the digit
  sampler. It is proved for the deployed sampler (`pooled_count`, `sampler_misses`, below).

## (iii) How Verity uses it

First missing hypothesis: `Verity.PoUB.Requires` asks that the node's arrivals fix a target and that
no shorter summary does. It needs a certified record of the bytes that reached the node in each
window, which this check does not read. No theorem of Verity reads this library yet.

The deployed check (`security/Proofs/Constructions/Poub`):
* `refines_decoded`. ONE execution, no assumption: where it accepts, `accepts` accepts the decoded
  messages. `opens_checks`, `checks_opens`: its check of an opening is `Receipt.checks`, both ways.
* `samplerFair`, `deployed_headline`: `Fair` proved for the deployed sampler, and the headline there
  with no hypothesis left.
* `bridge`. ONE execution, any deployed prover, any coins: where the deployed check accepts the log of
  its interaction with the attester, the prover of `graph` it induces is accepted on the same coins.
* `deployed_point`. COUNT over the attester's coins, any ONE deployed prover: the runs the deployed check
  accepts while more than 2.71% of the session's receipts are unanswered (`Answered`) are at most a
  share 2^-40. `relayed_point`: the same on the evidence the prover relays. Trust in a device: the
  attester signs its own log alone (`Signs`). Break returned: `CloseBreak`, a forgery or a collision.
* `pooled_count`. COUNT, any ONE prover of `graph`, any sampler with a miss share (`Misses`; the deployed
  one's is `sampler_misses`): the runs accepted while the product of the windows' miss shares is at most ε
  are at most a share ε. `credited_point`, `relayed_credited_point`: so the deployed check credits more
  than 8,224 bytes for each answered receipt on at most a share 2^-40.
* Missing: how far the deployed coins are from uniform; the device expands them from one secret by
  SHA-512. `closes` is not instantiated: the deployed close also signs clock readings.

Parameter point (`point`, `deployed_headline`): 1,024 samples a window. The runs accepted while more than
2.71% of the session's receipts are wrong are at most a share 2^-40. `point` takes windows of at most
2^32 receipts.

Do not conclude: that a receipt binds more of the data than its sketch, or that 2^-40 bounds a
collision of a commitment, which is a break here and is priced in the deployed package
(`error_most`: at most 6·2^-119 more, at 2^100 SHA-512 calls a window). -/
