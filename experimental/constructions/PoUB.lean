import constructions.PoUB.Protocol
import constructions.PoUB.Honest
import constructions.PoUB.Run
import constructions.PoUB.Sound
import constructions.PoUB.Count
import constructions.PoUB.Headline
import constructions.PoUB.Numbers
import constructions.PoUB.Open

/-! # Proof of useful bandwidth, by sketch receipts

The deployed construction (P2), in its small form. `ForcedReads` is another construction for memory
bandwidth, the newer design: there a read is answered against a key drawn after the data is
committed; here a pass sketches whole units of one registered store under a seed, and a sample of
the receipts is opened. The two share no Lean.

## (i) What is fixed before what

Fixed before any coin (`Session`, `Scheme`): the windows, the samples a window draws, the fewest
passes and the most receipts of a window, the units each pass reads, the store's root, the root
before the first pass, and the prover's strategy. The graph (`graph`) is one chain: the attester's
first challenge; for each window t the prover's roots, one a pass (it picks how many), the
attester's challenge for window t + 1, its closing coin, the prover's openings; then the attester's
close and the verdict. Pass i's seed is `seed challenge i previousRoot`: only the challenge is a
coin, and the prover chooses every later seed of the window through the roots it sends. After a
closing coin it chooses the openings and everything later. `fixed_before`, `words_fixed` (the
executions of ONE strategy as the coins vary, no assumption): the first m messages are fixed by the
coins numbered up to m/2, so a window's roots are fixed before its closing coin.

A finding for Core: `Rounds.poub` is one window and returns only its verdict bit, so it cannot
express a window's last root feeding the next window's seed. The graph here is a chain in which
each turn reads every earlier message. Changes from the deployed session: every window has the same
four messages, so a challenge that nothing reads follows the last; the attester's clock readings
are not checked; a closing coin is one word; a leaf's salt is part of its path.

## (ii) What acceptance establishes

* `accepted_holds`. ONE execution, no assumption. Every receipt a closing coin samples is opened:
  data on the store's root at the plan's unit, whose `receipt seed unit (sketch seed data)` is on
  the pass's root. A receipt binds the sketch of the data under the seed, and no more of the data.
* `store_or_break`. ONE execution, an explicit break: the data is the store's unit, or two data on
  the store's root at one unit are returned. `closing_coin`: the sampling coin is the attester's.
* `headline`. COUNT over the attester's coins, any ONE strategy, any window sizes up to the cap.
  It rests on `Fair`, an idealized primitive: the sampler misses a set of more than a/b of a
  window's receipts at no more than num/den of the closing coins. Then the runs accepted while more
  than a/b of the session's receipts are wrong are at most num/den of the runs. A receipt is wrong
  when the strategy shows it at no value of its window's closing coin (`Shown`, `wrong`). (a) The
  set is defined over the executions that share the coins before the window's closing coin; in the
  ONE execution that happened only the sampled receipts are shown. (b) "Not wrong" says the
  strategy gives a valid opening of that position at some coin; it does not say the value under
  the pass's root there is unique. Uniqueness is `pass_or_break`, ONE execution, which returns a
  collision of the pass's commitment; how often a strategy's continuations exhibit one is the
  deployed package's `binding_graph` (`Binding.lean`: `6·2^-119` at `2^100` SHA-512 calls). (c) The
  error is paid once, at the first window with more than a/b wrong: `first_bad`, on `slice`.
* `point`: the headline at the digit sampler, 1,024 samples, at most 2^32 receipts a window: more
  than 2.71% wrong in at most 2^-40 of the runs. `Fair` is proved for that sampler (`digits_fair`,
  COUNT, no assumption), so `point` has no hypothesis. The deployed sampler (`receiptSample`,
  distinct receipts from the coin's bytes) is not proved `Fair`: `SamplerFair` in the refinement
  states it with the error its bias adds, `1,024/2^64` a window.
* `Open.lean`, `Pooled`: the count that charges every window, which the deployed credit uses.
* `Honest.lean`, by evaluation: an honest run accepted; wrong data, too few passes, an abort not.
* `security/Proofs/Constructions/Poub/Refines.lean`: the deployed check of an opening is
  `Receipt.checks` at the deployed primitives, both ways; the whole check is a `Prop` there.

Not established. A receipt binds a function of data at a time: that the unit's bytes crossed a
particular interface needs a separate hardware argument. Forcing the sketches somewhere is not
forcing them on a particular device: the check reads only messages. The sketch's width (512 bits)
limits what a counting argument over the receipts can establish, and says nothing about the cost of
computing a sketch. The number of hash calls q is a declared label with no cost model; no theorem
here reads it.

## (iii) How Verity uses it

No theorem of Verity reads these yet. `Verity.PoUB.Requires` asks that the node's arrivals fix a
target and that no shorter summary does. The first missing hypothesis is the arrivals: a certified
record of the bytes that reached the node in each window, which this check does not read.

`Run.lean` holds the run of a chain (`accepted`, `said_turn`, `turn_eq`), as ForcedReads' does. -/
