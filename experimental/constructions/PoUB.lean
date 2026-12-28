import constructions.PoUB.Protocol
import constructions.PoUB.Honest
import constructions.PoUB.Run
import constructions.PoUB.Sound
import constructions.PoUB.Count
import constructions.PoUB.Headline
import constructions.PoUB.Numbers
import constructions.PoUB.Open

/-! # Proof of useful bandwidth, by sketch receipts

The deployed construction (P2), in its small form. Namespace `Constructions.PoUB`. `ForcedReads` is
another construction for memory bandwidth, the newer design: there a read is answered against a key
drawn after the data is committed; here a pass sketches whole units of one registered store under a
seed, and a sample of the receipts is opened. The two share no Lean.

## (i) What is fixed before what

Fixed before any coin (`Session`, `Scheme`): the number of windows, the samples a window draws, the
fewest passes and the most receipts of a window, the units each pass reads in order, the store's
root, the root before the first pass, and the prover's strategy. The graph (`graph`, `kinds`) is one
chain: the attester's first challenge; then for each window t the prover's roots, one for each pass
(it picks how many); the attester's challenge for window t + 1; the attester's closing coin; the
prover's openings; and last the attester's close of the log and the verifier's verdict. Pass i's seed
is `seed challenge i previousRoot`: only the window's challenge is a coin, and the prover chooses
every later seed of the window through the root it sends. After a challenge the prover can still
choose the number of passes and every root; after a closing coin, the openings and everything in
later windows. `fixed_before`, `words_fixed` (the executions of ONE strategy as the coins vary, no
assumption): the first m messages are fixed by the coins numbered up to m/2; so a window's roots are
fixed before its closing coin, and a window is fixed before every later window's closing coin.

Core's `Rounds.poub` is one window and returns only a bit. Core lacks a window that takes the last
root and the coins so far and returns its own last root; the graph here is a chain in which each turn
reads every earlier message. Changes from the deployed session, each named: every window has the same
four messages, so a challenge follows the last window that nothing reads; the attester's clock
readings (a root's lateness, a window's length) are not messages and are not checked; a closing coin
is one word; a leaf's salt is part of its path.

## (ii) What acceptance establishes

* `accepted_holds`. ONE execution, any strategy, no assumption. Every receipt a closing coin samples
  is opened: data on the store's root at the unit the plan names, whose
  `receipt seed unit (sketch seed data)` is on the pass's root at its position. So a receipt binds
  the sketch of a unit's data under a seed, and no more of the data than the sketch.
* `store_or_break`. ONE execution, an explicit break. The data is the store's unit, or two data on
  the store's root at one unit are returned.
* `closing_coin`. ONE execution. The coin the verifier samples with is the attester's.
* `headline`. COUNT over the attester's coins, any ONE strategy, any window sizes up to the cap. The
  runs accepted while more than a/b of the session's receipts are wrong are at most num/den of the
  runs. A receipt is wrong when the strategy shows it at no value of its window's closing coin
  (`Shown`, `wrong`); a shown receipt is one the strategy exhibits an opening of, under the root it
  sent before the coin. Hypothesis: `Fair`, an idealized primitive, the sampler as missing a set of
  more than a/b with frequency at most num/den; no other. The pass commitment's binding does not
  enter: the count needs no reference value for an unopened receipt. The error is paid once.
* `point`, the deployed numbers, a value of `headline`: more than 2.71% wrong, at most 2^-40 of the
  runs, with 1,024 samples a window drawn as 64-bit digits and at most 2^32 receipts a window. `Fair`
  is proved for that sampler (`digits_fair`: COUNT, no assumption), so `point` has no hypothesis.
  The deployed sampler draws distinct receipts from the coin's bytes; that it is `Fair` is the
  refinement's open item.
* `Open.lean`, `Pooled`: the count that charges every window, which the deployed credit uses.
* Runs by evaluation (`Honest.lean`): an honest run accepted; wrong data, too few passes and an
  abort not accepted.

What acceptance does not establish. A receipt binds a function of data at a time: that the unit's
bytes crossed a particular interface needs a separate hardware argument. Forcing the sketches
somewhere is not forcing them on a particular device: the check reads only messages, and any device
holding the store can compute them. The sketch's width (512 bits at 16 rows) limits what a counting
argument over the receipts can establish, and says nothing about the computational cost of producing
a sketch. No hash call is counted here: the headline needs no bound q on them; the deployed
package's q, the prover's SHA-512 calls in a window, is a declared label with no cost model.

## (iii) How Verity uses it

No theorem of Verity reads these yet. `Verity.PoUB.Requires` (Core's definition of required
bandwidth) asks that the node's arrivals determine a target and that no shorter summary of them does.
The first missing hypothesis is the arrivals: a certified record of the bytes that reached the node
in each window, which this check does not read. With it, the receipts of a window are the target, and
the statement to prove is that the shown receipts are not determined by fewer bits than the units'
sketches.

Files: `Protocol` (the messages, the check, the graph), `Honest`, `Run` (the run of the chain),
`Sound`, `Count`, `Headline`, `Numbers`, `Open`. -/
