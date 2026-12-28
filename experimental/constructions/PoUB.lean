import constructions.PoUB.Protocol
import constructions.PoUB.Honest
import constructions.PoUB.Run
import constructions.PoUB.Sound
import constructions.PoUB.Count
import constructions.PoUB.Headline
import constructions.PoUB.Numbers
import constructions.PoUB.Open

/-! # Proof of useful bandwidth, by sketch receipts

In each pass the prover sketches units of one registered store under a seed and commits a receipt for
each. A sample of the receipts is opened. The graph is one chain of turns (`Protocol.lean`: `graph`):
the first challenge; for each window the pass roots, the next window's challenge, its closing coin,
the openings; the memory attester's close; the verdict. The attester draws every challenge.

## (i) What the prover has to solve

Fixed before each challenge:
* Before the first: the declaration (`Session`: the windows, samples a window, fewest passes, most
  receipts, units of each pass, store's root, first root), the primitives (`Scheme`), the prover.
* Before a window's closing coin: the window's pass roots (`fixed_before`, `words_fixed`: any prover,
  as the coins vary, no assumption).

Still the prover's choice:
* After a window's challenge: the number of passes and their roots, one after another. Pass i's seed
  is `seed challenge i previousRoot`, so the prover influences every seed after the first.
* After the closing coin: the openings, and everything later.

## (ii) What acceptance establishes

* `accepted_holds`. ONE execution, any prover. No assumption. Every receipt a closing coin samples is
  opened: data on the store's root at the plan's unit, whose `receipt seed unit (sketch seed data)`
  is on the pass's root. `closing_coin`: the coin the verifier reads is the attester's.
* `store_or_break`, `pass_or_break`. ONE execution. Break returned: the opened data is the store's
  unit, and a position holds one receipt, or two openings of one position are returned.
* `headline`. COUNT, any ONE prover, any window sizes up to the cap. Counted over: the attester's
  coins, each uniform on its listed values. The runs accepted while more than a/b of the session's
  receipts are wrong are at most a share num/den of the runs, paid once for the session. A receipt
  is wrong when the prover opens it at no value of its window's closing coin (`Shown`, `wrong`): that
  is a property of the prover and the earlier coins, not of what one run shows.
  Primitive idealized: the sampler, `Fair` (more than a/b of a window wrong is missed at no more than
  num/den of the closing coins). Nothing is assumed of a hash, a signature or the prover's cost.
* `point`. The headline with no hypothesis left, at the digit sampler (`digits_fair` proves `Fair`).

Not established:
* That the bytes of a unit crossed a particular interface, or that a particular device made the
  sketches: the check reads messages only.
* The cost of a sketch. Its width bounds what a count over the receipts can show, not its price.
* `Pooled` (`Open.lean`), a `Prop` still to be proved: the count that charges every window.

## (iii) How Verity uses it

First missing hypothesis: `Verity.PoUB.Requires` asks that the node's arrivals fix a target and that
no shorter summary does. It needs a certified record of the bytes that reached the node in each
window, which this check does not read. No theorem of Verity reads this library yet.

The deployed check (`security/Proofs/Constructions/Poub`):
* `refines_decoded`. ONE execution, no assumption: where it accepts, `accepts` accepts the decoded
  messages. `opens_checks`, `checks_opens`: its check of an opening is `Receipt.checks`, both ways.
* `samplerFair`, `deployed_headline`: `Fair` proved for the deployed sampler, and the headline there
  with no hypothesis left.
* Missing: a theorem that makes a deployed prover a prover of `graph`. That its roots were sent
  before the closing coin left is the attester's record (trust in a device), and the deployed check
  takes a window's openings after later coins too. `closes` is not instantiated: the deployed close
  also signs clock readings.

Parameter point (`point`, and `deployed_headline`): 1,024 samples a window. The runs accepted while
more than 2.71% of the session's receipts are wrong are at most a share 2^-40 of the runs. `point` takes windows of
at most 2^32 receipts.

Do not conclude: that a receipt binds more of the data than its sketch, or that 2^-40 bounds a
collision of a commitment, which is a break here and is priced in the deployed package
(`error_most`: at most 6·2^-119 more, at 2^100 SHA-512 calls a window). -/
