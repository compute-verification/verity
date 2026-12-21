# From local checks to a claim about a receiver

This example uses the [standalone matrix period](../../evidence/Examples/Matrix/Period.lean). The statement is conditional. A positive verifier decision alone does not yet imply all its premises.

## One run

Fix a circuit $C$, its evaluated trace $\tau$, one placement, one schedule of copies, the receiving devices and a 32-tick period. [Matrix.of_checks](Accounting/Enforced.lean) combines the following evidence for **one request**.

| Evidence | Consequence |
|---|---|
| Policy succeeds and the four designated commitments match registration | The declaration meets the block policy and fixes the four registered frames. |
| The answer satisfies the sampled relation | The two selected tiles have correct equations on that declaration. |
| The memory checks succeed and a fixed readout of the actual block gives the replies | The replies contain five distinct bytes. The second read repeats a byte of the opening. |
| The link check succeeds on the observed traffic, the port measures actual deliveries and every ingress crosses it within the stated limits | Exactly 256 bits enter the chosen devices. Their order, timing and values agree with all sixteen declared frames. |

These conclusions form [Requirements](Accounting/Enforced.lean). Every declared value bit has an actual source in this transparent encoding. Keeping the delivery schedule fixed across inputs gives [functional correspondence](WORK.md). The sources may be primary inputs. [Realized](Examples/Realized.lean) exhibits this case.

**Open step.** Derive the local checks for the same request from the composed runtime verdict, subject to explicit argument soundness, binding, authentication and timing assumptions. The port and readout still require independent physical justification. A report about outgoing traffic on a server cannot establish ingress to it.

## Across runs

[Receiver](Accounting/Receiver.lean) bounds the number of possible incoming histories by $2^{202}$ under the joint constraints. The [worked example](Examples/Separation.lean) fixes one receiver, no other inputs or prior storage and a uniform 184-bit prediction task with an independent eight-byte store.

* Without the sampled equations, an explicit encoding preserves registration, supplies the five bytes and carries the exact answer.
* With the joint constraints, [under_tiles](Examples/Separation.lean) bounds the fraction of all trials that both satisfy those constraints and achieve the learning target by $2^{-22}$. The five bytes account for 40 bits, leaving at most 162 of the required 184.

The [general bound](Training/Separation.lean) keeps the task, additional information and covered trials explicit. Charge exceptions and refusals before drawing a conclusion about all runs. The [adaptive argument](PROGRAM.md) explains how to handle changing circuits.
