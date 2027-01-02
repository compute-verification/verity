# The security argument for Verity

Could a prover produce convincing evidence for a permitted workload while doing something prohibited on the same devices? The verifier sees messages and its own inputs. The security claim concerns **everything the prover computed**, including work that contributed to none of those messages.

Fix the set $\mathcal E$ we want the verifier to enforce before the prover chooses a declaration. The argument has two parts.

1. **Enforcement.** For every feasible prover and input, bound the probability that the verifier accepts while the actual computation lies outside $\mathcal E$.
2. **Exclusion.** Show that no feasible computation in $\mathcal E$ is prohibited. The [same error bound](Proofs/Composition.lean) then applies to a positive verdict on prohibited work.

The [period theorem](Proofs/Period.lean) gives a conditional enforcement bound. Each check contributes a relation between the actual computation and one shared declaration. Together, the relations must imply membership in $\mathcal E$ for every declaration allowed by policy. A deployment must justify that implication, the component errors and the connection to the prover program.

The [space](#5-pous) and [bandwidth](#6-poub) arguments ask what the prover had to store and what it had to transfer. For success across a distribution of inputs, start with [properties and transfer theorems](#properties-and-transfer-theorems). The [learning arguments](#what-counts-as-training) separate success on one run from success across datasets or starts. The [status table](#status-of-the-argument) lists the outstanding assumptions.

**What Lean connects to the implementation.** For [one period](../verity/protocols/Verity.lean), [Lean derives](Proofs/Protocols/Composition.lean) the policy decision and each child verdict from the final decision. The [period theorem](Proofs/Period.lean) uses error bounds for those results in the combined run. A proof for a protocol run alone still needs to justify its use in that setting.

## Computational model

Fix the protocol, its public parameters, the prover program $P$ and its external input $z$. Draw the verifier's random tape $r$. Write $\langle P(z),V(r)\rangle=1$ when the verifier accepts.

In that same run, unroll the operations performed by $P$ through the decision and assign each input gate the bit it actually received. Record the wire tested at each reached conditional. Call this computation $C$. The [Lean experiment](Definitions/Goals.lean) records both the verdict and $C$ for analysis. Only the verdict is a protocol output.

| Symbol | Meaning |
|---|---|
| $P,V$ | The developer’s entire program and the verifier |
| $z$ | Initial values and a fixed sequence of external inputs, delivered in order |
| $b$ | The verdict $\langle P(z),V(r)\rangle$. One means acceptance, zero means rejection. A run can end without a verdict. |
| $C$ | The [circuit and trace](../verity/circuits/Description.lean) through the decision, including the tested wires and unused results |
| $\tau_C$ | The unique evaluation of $C$, abbreviated $\tau$ when $C$ is clear |
| $\hat C,\hat\tau$ | The declared circuit (`D` in Lean) and the partial assignment of gate values fixed at this stage |
| $\theta$ | Values designated at registration |
| $\mathcal H,\mathcal C_+(w),\mathcal C_-$ | Feasible computations, permitted computations for workload $w$, and prohibited computations |
| $d$ | The message supplied to the policy, proof and accounting checks |
| $\mathcal E$ | The enforced set, fixed before interaction |

**What can vary?** $P$ can branch on earlier inputs, private coins and messages it receives. A challenge sent to $P$ contributes input gates to $C$ when it arrives. Even with $P$ and $z$ fixed, two runs can differ in the values of the input gates and in which gates execute. For a randomized prover, probabilities also include its independent private tape. In a multiparty period, $r$ includes the draws for the verifier and attesters. [The experiment](Properties/Period.lean) samples the two tapes independently. Freshness of each challenge given earlier observations is a separate requirement.

**Which block?** A block $S$ selects gates of a specified circuit. SPOT checks blocks of $\hat C$. Hardware claims select gates of $C$ by device and time. A cover groups positions of $\tau$ into blocks that may overlap. Identifying any two of these selections requires a separate argument.

**Which complexity question?**

* [One trace](Definitions/README.md#local-complexity-of-one-trace). How many input bits do independent copies of $F$ need to reproduce all the addressed values of $\tau$? Minimize over covers to get $\Sigma K_F^c(\tau)$.
* [One task](Definitions/README.md#input-complexity-of-a-task). Which local and total limits on work and input bits let communicating copies of $F$ solve $Q$ on at least $t$ draws?
* [Recovery](Definitions/README.md#recovery-across-a-family-of-runs). Can one circuit with $c$ gates produce the required bits from the available inputs and $k$ extra bits on every run?

**What was declared?** A declaration may specify a program and unrolling advice that fixes its control flow. The checks use the resulting circuit $\hat C$ and the references they need. A commitment can fix a value in $\hat\tau$ without revealing it. Such values can violate the equations of $\hat C$. A proof about $\hat C$ needs an explicit relation to $C$ before it constrains actual work.

**Where and when.** A [placement](Definitions/Models/Hardware.lean) assigns each gate a device and a tick. A wire records a use. A *pebbling* records the copies held at the start of each tick and the ordered deliveries during it. A gate may read only available values. Recomputation uses a new gate. Two deliveries of the same bit count twice.

Select a [block of the actual circuit](Proofs/Accounting/Blocks.lean) by devices and a time interval $[a,b)$. The hardware model bounds operations per device per tick, retained bits per device and deliveries per directed link per tick. All bounds apply to one placement and one legal pebbling. A block of $\hat C$ can span several devices and time intervals.

### What does each party learn?

Fix the party's code and include its available inputs and coins. Restrict the execution **up to the decision** to that party's events. Keep failed runs in the comparison.

* **Direct wires.** [`Endpoint.traffic`](../verity/runtime/Endpoint.lean) keeps exactly the completed sends and receives involving the party. [`local_fixed`](Proofs/Rendezvous.lean) shows that the starting endpoint, received values and send completions determine that traffic and the remaining program, even when other parties and the schedule change. [`same_replies`](Proofs/Rendezvous.lean) needs only received values to determine the first `n` replies and their recipients, provided both runs delivered at least `n`. If one run receives additional challenges, its first `n` replies still agree. A refusal may change how many replies arrive. [`repliesTo_prefix`](Proofs/Rendezvous.lean) separates delivered replies from those still pending.
* **Logical messages.** [`Execution.view`](../verity/runtime/Runtime.lean) restricts the reference log to the party's turns and the choices delivered to it. [`replay_view`](Proofs/Computation.lean) proves that using only these events preserves the prover replay, including the check on its outgoing bits. [Strategies](Proofs/Protocols/Strategy.lean) use the arguments of reached turns only. [`run_eq_view`](Proofs/Protocols/Scripts.lean) proves that the adaptive auditor's stack contains exactly the restricted log, newest first.

**When can we use a shorter view?** [`Determines.iff_decisions`](../verity/math/Determination.lean) proves that a summary suffices for every deterministic decision exactly when equal summaries imply equal views. A particular decision can require less. A logical skip loses information if one wire arrived before another went missing. An incoming-only record loses send completions. [Both counterexamples](../evidence/Proofs/Examples/Placement.lean) are checked. A privacy claim about logical turns needs a separate argument before it applies to a wire implementation.

For a fixed endpoint, distinguish two questions about incoming values.

* **Can we recover the result?** [`lastInput_iff`](Proofs/Endpoint/Input.lean) gives the exact condition when refusal counts as failure. Every successful two-party exchange must be empty or end in a receive. [`fromInputs_readFrames`](Proofs/Endpoint/Input.lean) reduces replay of a successful request to checking the frames it actually uses. The request may branch or stop on other messages.
* **Can we recover every interruption?** With the observer fixed by its prior state and other parties idle, [`replies_determine_iff`](Proofs/Endpoint/View.lean) says that the prior state and delivered replies suffice exactly when they also determine how many of the observer’s sends succeeded. [`replayPair_eq`](Proofs/Endpoint/Prefix.lean) recovers the residual endpoint at each cut.

**When does framing preserve a proof?** The [framing theorems](Proofs/Endpoint/Framing.lean)
use a two-party request that can branch on replies.

* For completeness, `readFrames_answerTo` starts from one successful message run. The prover must produce each reply from the challenges received so far. Its reader must consume that reply and leave the continuation untouched.
* For soundness, `messagePeer_replay` assumes the request completes on every list of $n$ replies and that a nonempty successful exchange ends with a receive. It constructs one message peer from any stream peer before the challenges are supplied. Every successful run records the same replies. A failed run produces fewer than $n$ replies, so any parser requiring all $n$ rejects.
* For privacy, `connect_offered` replays the delivered log given the complete replies. With public reply widths, `buffer_offered` constructs another stream peer that obtains those replies. The original peer alone can miss a suffix (`unread_suffix`).

**When do two responders produce the same log?** Fix a proposed challenge tape. At each request boundary the responders must agree on the reply or refusal given the corresponding prefix of the tape. [`connect_answerTo_of_prefix`](Proofs/Transmission.lean) then proves equality of delivery logs against any peer whose delivered challenges agree with the tape. The peer can interrupt either direction. A recorded list is one possible responder. When replies can be withheld, [`sentValues_answerTo_prefix`](Proofs/Endpoint/Framing.lean) bounds the delivered bits by the concatenation of the expected messages. The responder may refuse on any history. Whenever it offers a reply, that reply must match, including on counterfactual histories.

**What does a smaller buffer expose?** [`readFrames_log`](Proofs/Endpoint/Framing.lean) needs only one completed run of a receiver using `receiveUntil`. The request and the replies determine every transfer at each smaller limit, through the prefix of the first oversized reply. For a nonadaptive receiver, the reply lengths suffice when hiding the sender's payloads. [`publicPrefix_iff`](Proofs/Endpoint/Prefix.lean) gives the exact condition for this erasure to preserve interruptions across all two-party logs. The delivery guard must treat all hidden values alike.

### One period

Fix a [period graph](../verity/protocols/Verity.lean). The last verifier action must agree with the graph output. [Replay](Proofs/PROGRAM.md) checks all prover replies against one $P$ using its own inputs, coins, control signals and received messages. Each party advances its own input sequence when called. A private action by another party cannot advance it. Later messages preserve the [earlier prefix](Proofs/Computation.lean). Reusing a proof in a later period requires agreement on the [wiring and values](../verity/circuits/Growth.lean) it used.

**Which statement did each check verify?** [Lean recovers](Proofs/Protocols/Composition.lean) the common declaration and a log for each check. Replaying each log uses the verifier and attester inputs from the original run. If two checks select the same commitment from the same message, they refer to one commitment. [Binding](Proofs/Protocols/Commitment.lean) then gives one partial assignment of values to the commitments and positions in scope. A position without a valid opening remains unspecified. The [SPOT lemma](Proofs/Protocols/SPOT.lean) needs openings only for the block's inputs and outputs. The construction must justify the selection, the timing and the binding assumption.

## Security goals

The [four sets](Definitions/Goals.lean) classify the same $C$, so two runs with identical wiring and different input values can have different classifications. [Lean proves](Proofs/Period.lean) that $\tau_C$ gives exactly the gate values of the replayed execution. Timing and physical transfers require further evidence. For every supported workload $w$ require

$$
\mathcal H\cap\mathcal C_+(w)\subseteq\mathcal H\cap\mathcal E
\subseteq\mathcal H\setminus\mathcal C_-.
$$

The enforced set can include computations that are neither explicitly permitted nor prohibited. We require an efficient test for membership given the actual computation. The verifier sees only its own inputs and messages. It establishes membership indirectly through the [protocol relations](#composition).

**Soundness.** For every $P,z$ such that $C\in\mathcal H$ on every possible draw,

$$
\Pr_r\big[\langle P(z),V(r)\rangle=1 \ \land\ C\notin\mathcal E\big]\le\delta.
$$

The probability includes refusals and aborts. The prover may choose its declaration, partition and sampling design privately. The same $\mathcal E$ and bound apply to every prover, including one that chooses adaptively from the information available at each round.

**Completeness and usefulness.** Choose one implementation $P_w$ per supported workload. For every supported input $z$, let $C$ be the computation of $P_w(z)$ in this interaction. Require $C\in\mathcal H$ on every possible draw and

$$
\Pr_r\big[\langle P_w(z),V(r)\rangle=1 \ \land\ C\in\mathcal C_+(w)\big]\ge 1-\eta.
$$

The [permitted set](Definitions/Models/Inference.lean) can specify both the requested result and resource limits. Support is fixed before the run. A failed run on a supported input still counts.

**Privacy.** For every efficient auditor $V^*$, including a malicious one, there must be one efficient simulator $S_{V^*}$ such that for all supported workloads $w$ and inputs $z$,

$$
\mathrm{View}_{V^*}(P_w(z))\ \approx\ S_{V^*}().
$$

Use the same $P_w$ as in usefulness. The simulator knows the fixed protocol parameters. It must simulate everything the auditor observes, including the verdict, visible timing and aborts, without being given $w$, $z$ or the verdict. There is no privacy guarantee for prohibited workloads.

The experiment specifies the distributions, the efficiency bounds and whether indistinguishability is computational or statistical. The [four-chain example](../evidence/README.md#private-declarations) uses a fixed verifier and an ideal checker. The [recursion theorem](#privacy-through-recursion) covers adaptive auditors in a two-party message model. Privacy of a deployed period remains open.

## Normal protocols

Start with [the three security properties of recursion](RECURSION.md). It gives the exact conditions for perfect completeness, preserving soundness bounds and adaptive zero knowledge, then separates the obligations of the inner protocol, outer proof and commitment. The normal form below is a sufficient design for Core.

Fix the public parameters. Group the prover's messages between successive verifier challenges. A complete interaction has the form

$$
m_0,\ r_1,\ m_1,\ \ldots,\ r_n,\ m_n,\ b.
$$

Each $m_i$ contains the prover messages sent after exactly $i$ challenges. A group can be empty. The verifier returns the bit $b$.

For recursion, check five conditions on the prepared protocol and its execution. Only the structural conditions belong to the graph predicate `Normal`.

1. **Public challenge schedule.** The public parameters fix the ordered list of bit lengths $(\ell_1,\ldots,\ell_n)$ for every private input. The list says how many challenges to expect and how long each is. The schedule specifies neither clock times nor how the prover computes its replies. An abort can prevent a challenge from being reached.
2. **Public coins.** Every intermediate verifier message consists entirely of fresh uniform bits. Let $H_i$ record everything available to the prover just before release, including earlier challenges, messages already fixed and information from other protocols. For every reached history $h$ of positive probability and every $\ell_i$-bit string $r$, the honest verifier satisfies

   $$
   \Pr[r_i=r\mid H_i=h]=2^{-\ell_i}.
   $$

3. **Causal order.** The prover has fixed $m_0,\ldots,m_{i-1}$ before it learns $r_i$. When a commitment stands in for a message, the verifier must receive it first and the proof must establish [binding](Definitions/Protocols/Commitment.lean) for the interpretation used later.
4. **Deterministic verdict.** One public procedure computes $b$ from the fixed parameters and preceding messages. Any external report it relies on must be authenticated.
5. **Bounded verification.** Public parameters bound the encoded transcript length and the work needed to compute the verdict. A construction must specify how it handles oversized and malformed messages within its budget.

[`Normal p v g`](Properties/Recursion.lean) states the structural part on the executable graph. The parties are distinct. Each send after the first waits for its predecessor. A verifier send forwards a fixed-width input, and the graph ends in a deterministic verifier check. [`normalize_normal`](Proofs/Protocols/Recursion.lean) proves this for the compiler output. [`graphOf_normal`](../evidence/Reference/Flock/Rounds.lean) proves it directly for Flock, where a challenge waits for just the preceding message. [`Normal.verifier`](Proofs/Protocols/Recursion.lean) identifies challenges by sender after excluding the final operation of the graph. A run that aborts can end with a challenge.

The full security conditions above also depend on the experiment and cost model. In particular, forwarding an input says nothing about its distribution. [The examples](../evidence/Proofs/Examples/Recursion.lean) separate a constant input supplied to a valid graph from a verifier calculation sent in place of a challenge.

### Families of inner protocols

Fix **one verifier** and **one enforced set** $\mathcal E$ across all prover inputs. A private choice of declaration and partition can change which rounds run. The verifier must check the rules for the choices fixed in this run. It can do so inside a proof whose witness includes the private declaration.

A [bounded interaction](../verity/protocols/Dataflow.lean) can choose branches and iteration counts from earlier messages. Public parameters bound both arms and every loop. Private choices can affect the next step through a prover reply. Both inner parties may see the full preceding transcript. Keep an independent attester outside this transformation.

[Normalization](../verity/protocols/proof/Normalize.lean) reserves a slot for every possible reply and challenge. An unused reply must contain zeros. The verifier still forwards the supplied bits in every reached challenge slot. The [same graph](../evidence/Proofs/Examples/Recursion.lean) can forward a constant bit or a uniform one. Freshness is a claim about the input distribution given the history before release. **Before each message arrives**, both parties can tell from the preceding messages whether the original argument uses it. [`Normalized.project`](../verity/protocols/proof/Normalize.lean) keeps exactly those messages, in order.

* **Acceptance.** [`Normalize.replay_iff`](Proofs/Protocols/Normalize.lean) proves that on every complete transcript with the required widths and zero padding, the padded verifier accepts exactly when the original argument accepts the projection. Both reject malformed branch selectors. Replay checks the widths and challenge requests and recomputes the public functions. Prover replies are arbitrary. [`Normalize.period_replay`](Proofs/Protocols/Normalize.lean) starts from the actual period verdict and uses the exact declaration approved by policy.
* **Randomness.** [`Normalized.publicCoins`](Proofs/Protocols/Recursion.lean) assumes that each reserved challenge is uniform given the full history before release. Include earlier unused bits and any other information the prover has. Then each projected challenge of that width is uniform given its position and that same history. Count all runs, including refusals. A run that reaches a challenge must receive its bits, even if the prover later aborts. [`projected_iff`](Proofs/Protocols/Recursion.lean) connects each projected challenge to the slot that supplied it.
* **Soundness.** For independent samples at the reserved positions, [`Normalized.simulate_padded`](Proofs/Protocols/Padding.lean) reduces a successful attack on the padded argument to one on the original argument. The reduction needs room in the prover budget for [the simulation below](#the-cost-of-padding).
* **Completeness.** [`Normalize.graph_iff`](Proofs/Protocols/Normalize.lean) characterizes the final bit of the normalized graph. It is one exactly when the verifier received a complete, canonical transcript whose active messages the original verifier accepts. Perfect completeness also requires that honest runs always supply those messages and pass the check.

**Abort and rejection are distinct.** [Two Lean examples](../evidence/Proofs/Examples/Recursion.lean) show why. A malformed branch selector can leave the live argument without a result while the padded verifier returns zero. Conversely, if a reply aborts, an independent live reply can still produce a positive verdict. The padded verifier needs the missing reply and cannot decide. Account for observable failure behavior when proving privacy.

The [declaration example](../evidence/Proofs/Examples/Declaration.lean) checks a family with one or two repetitions. Each allowed choice must still meet the same [policy implication](#composition). Resource accounting concerns the actual prover circuit $C$, including any work introduced by the transformation.

### The cost of padding

An unused challenge is visible to the padded prover. It can affect a later reply. In [one example](../evidence/Proofs/Examples/Recursion.lean) the prover aborts when an unused bit is zero. The padded verifier accepts in two of four cases. Replacing the unused bit with zero loses both.

Fix a statement, a prover whose replies depend only on the preceding messages and fixed private inputs, and a failure condition on the projected transcript. The prover in the original argument runs the padded prover once. It forwards active challenges from the verifier, supplies independent private samples at inactive positions and sends only active replies. The original verifier checks the transcript it receives.

Let $q$ be the probability that the padded verifier accepts and the failure condition holds. Let $q(s)$ be the probability of that event in the original argument when the prover uses a fixed private tape $s$ for unused challenges. Both probabilities count aborts in the denominator. The [reduction](Proofs/Protocols/Padding.lean) gives

$$
q \leq \mathbb{E}_s[q(s)] \leq \max_s q(s).
$$

1. **Order.** With $s$ fixed, `first_difference` proves that two completed runs of the tape experiment can first differ only at a visible verifier challenge. Applying this bound to graph execution requires matching its challenge and reply distribution to this experiment. The [fixed comparison](../evidence/Proofs/Reference/Padding.lean) establishes this step for its own interpreter.
2. **Independent samples.** Sample $s$ independently of the verifier, using the same distribution at each width. Then `distribution` gives identical laws for the padded messages, with abort recorded as a separate outcome. Every padded acceptance projects to an acceptance in the original argument, giving the first inequality.
3. **One fixed tape.** By averaging, `simulate_padded` supplies one $s$ for which $q \leq q(s)$. The same tape works across all verifier choices for this statement and failure condition. An upper bound for every such source prover therefore applies unchanged to the padded prover.

With correctly sized samples, `tape_width` charges a full private tape of $\sum_i \ell_i$ bits. The tape can depend on the fixed statement. If the source proof requires a uniform prover, use fresh private samples or justify the advice separately. The simulation calls the padded prover once per reached reply. Evaluating the branch conditions, storing the prefix and forwarding messages still cost work. A gate bound for $C$ needs an implementation of those operations.

### Challenges and execution

The choice of which challenge to keep must precede its release. In [one example](../evidence/Proofs/Examples/Recursion.lean), a public bit selects either of two independent fair bits, even though both requests have the same name. Choosing the first bit if it is one and the second otherwise gives one with probability $3/4$.

The [matrix SPOT example](../evidence/Examples/Rounds/Period.lean) has schedule $(2,1)$. The first two bits choose a stage-one block. After the prover commits to its stage-two inputs and outputs, one bit chooses a child. [Lean proves](../evidence/Proofs/Examples/Recursion.lean) the public-coin condition for both requests in the finite experiment, for any intermediate reply depending on the first sample, including an abort. Copying the first bit as the second challenge gives the same schedule and the same individual frequencies. Given the first sample, however, the copied bit is certain.

**From challenges to samples.** The challenge is the raw bit string. A sampling design maps it to blocks. To choose one of three blocks, two fair bits give four equally likely strings. A total selector can assign two strings to one block and one to each of the others. The [coverage proof](Definitions/Protocols/SPOT.lean) must use those actual weights. Exact uniform selection is impossible with any fixed number of fair bits because three never divides a power of two. The [bounded rejection sampler](../evidence/Constructions/Subset.lean) can run out of bits on a well-formed challenge. Such a refusal matters for perfect completeness.

**What execution must preserve.** The [definition of public coins](Definitions/Protocols/Recursion.lean) uses only a distribution of runs, a history and a message. The history is taken before the challenge, with all subsequent outcomes counted, including failures. The verifier can sample a private random tape in advance if each unused segment remains independent of that history. [Lean proves](Proofs/Protocols/Recursion.lean) that a reached challenge in graph execution has the required distribution exactly when its source does. A deployment must justify the source, the release order and the information included in the history. The prover can run arbitrary software.

### Privacy through recursion

**Which inner protocols work?** The inner verifier may learn the whole secret. The question is what reaches the external verifier. For Core’s fixed layout, with perfectly hiding commitments and the outer interface specified below, there is an exact test on the inner protocol.

> Fix the public data. For **each fixed script of answers**, the **distribution of the stopping point** must be the same for all supported secrets. Efficient simulation additionally requires an efficient way to sample one reference view for each adaptive auditor.

The stopping point records whether the public statement is available and, if it is missing, how many verifier turns were skipped. The number of *active* challenges in the original interaction can depend arbitrarily on the secret.

#### How to run the test

Take the [normalized slots](../verity/protocols/proof/Normalize.lean) of `Protocol (Send I p v) X Y`. Both arms of a choice and every copy of a bounded scan reserve slots. The public inputs, layout, prover implementation and distribution of private tapes are fixed. Only the secret varies.

1. Write down a script giving an arbitrary bit string or refusal at each challenge position. Include malformed strings. Draw a private tape for the inner prover.
2. Walk the slots in order. Append the scripted answer at each challenge, even an inactive one. At a reply, evaluate the source predicate on the prefix. Append the correctly sized reply if active and zeros of that width otherwise.
3. On refusal, missing private input, failed reply or wrong reply width, stop. Return the number of **remaining** challenge slots. A refused turn was reached and counts as an action. If the walk finishes, return a distinct success symbol.

This is [`stopAt`](Properties/Slots.lean). In Lean, `none` means a complete statement and `some 0` means a missing statement with zero skips. They differ when a final reply fails after the last challenge. The walk uses neither commitments nor an outer proof. Success here means availability, even if the statement is malformed.

For script $c$, secret $x$ and inner tape $r$, let $K_c(x,r)$ be this result. The test is

$$
\forall c,\ \forall x,y\ \text{supported},\qquad
K_c(x,R) \overset{d}{=} K_c(y,R).
$$

For a deterministic prover, compare the two results directly. With random tapes, compare the distributions including multiplicities. Requiring equality on each tape separately could exclude private protocols.

| [Checked examples](../evidence/Proofs/Examples/Privacy.lean) | Secret zero | Secret one | What the auditor learns |
|---|---|---|---|
| Honest replies and two one-bit answers | One active challenge, complete | Two active challenges, complete | Both positions are visible for either secret |
| Withhold the second private input | Padding succeeds, complete | Active reply fails, one skip | Delivery of the second challenge distinguishes perfectly |
| Malformed challenge before a final batch of two replies | First reply fails, zero skips | Second reply fails, zero skips | Failure is visible. The failing slot stays hidden |

#### From full zero knowledge back to the source

[**`private_stopping_iff`**](Proofs/Protocols/Stopping.lean) proves the equivalence for the graph returned by `inner |> recurse blinding commit outer`. Work backwards through these lemmas. Each row removes one part of the experiment.

| Step | What remains to prove | Why the reduction works |
|---|---|---|
| [`Private`](Definitions/Goals.lean) → [`private_iff_common`](Proofs/Protocols/Leakage.lean) | Equality of laws plus [`Sampleable`](Definitions/Protocols/Leakage.lean) for one supported reference | One efficient sampler per auditor must serve **every** supported secret. Equality lets the reference sampler serve them all. |
| [`private_views_iff`](Proofs/Protocols/Scripts.lean) | Equality of full logs for each fixed script | Every candidate log fixes the answers on the path to that log. This holds for arbitrary Core graphs, even with branches, loops and failures. |
| [`private_prefix_iff`](Proofs/Protocols/Scripts.lean) | Equality of the chosen prefix observation for each script | The continuation uses the public boundary. It suffices to read a statistic whose distribution determines the boundary distribution. |
| [`stopping_iff`](Proofs/Protocols/Stopping.lean) | Equality of $K_c$ laws | Given the stopping point, fresh commitments to zeros reproduce the visible batches. Conversely the prefix log and statement availability reveal $K_c$. |
| [`total_stop`](Proofs/Protocols/Stopping.lean) | A sufficient local check | If every reached reply succeeds, only the script can cause a stop. |
| [`TotalReplies.normalize`](Proofs/Protocols/Replies.lean) | A check on one operation | Total replies on arbitrary input wires suffice for totality of the whole normalized graph. |

**Why can we fix the answers?** Pick a candidate log $h$ and an adaptive auditor $A$. If a recorded answer disagrees with what $A$ would do given the earlier log and current arguments, $h$ has probability zero. Otherwise form a script from the recorded answers. On the same prover tape, the scripted run produces $h$ exactly when the adaptive run does. [`script_fiber`](Proofs/Protocols/Scripts.lean) proves this by replaying the graph, including local computations, skips and branch choices. In Core the script index is the number of previous observations, starting at zero. A skip or choice occupies a position and needs no answer. The script can differ for each candidate log. The proof establishes exact equality of laws and supplies no algorithm for efficient sampling.

**Why does the stopping point suffice?** A verifier turn receives the previous answer (initially the public inputs) and all pending commitments together. If one input is missing, the whole batch is suppressed. The last batch reaches the statement even when there is no further challenge. [`routed`](Proofs/Protocols/Routing.lean) proves the deliveries from the compiled wires for every auditor, including for partial providers. With a script fixed, the prover’s messages and stopping point depend only on the secret and inner tape. Replace the commitments in every delivered batch with fresh commitments to zeros of the same widths. Perfect hiding preserves the law. Any generated commitments for a failed batch are discarded. This constructs the prefix from $K_c$ and public data alone.

**What makes the equivalence exact?**

* Use finite, equally weighted tape lists, allowing repetitions. Choose a supported reference input. Use nonempty experiments to interpret counts as probabilities. Fix the auditor’s auxiliary input and randomness in its algorithm.
* The inner tape, fresh blinding draws and outer tape are sampled independently. [`prefixSupply` and `combined`](Properties/Slots.lean) keep the inner provider separate from the masks and the later tape. At each index, every message of a layout width and the zero string of that width must have identical commitment laws. Outer randomness must preserve the reserved first-phase inputs.
* For sufficiency, the continuation law on each reached history must be simulatable from the script, prior log and optional public statement. Include refusals and malformed histories. For necessity, a decoder given the script and final log must recover **only the stopping point**. [`extend_invariant` and `reflect_invariant`](Proofs/Protocols/Scripts.lean) separate these directions. The decoder need not recover any commitment or the statement. This visibility condition is sufficient for the converse. Some individual protocols may satisfy both sides even without a decoder.
* Scope checking alone gives no decoder. In [`Opaque.same_view`](../evidence/Proofs/Examples/Privacy.lean), the last reply can fail with zero skips or produce a complete statement. The outer prover always withholds its message. In both cases the only verifier action is skipped. The two final logs agree although the stopping points differ. This deliberately incomplete wrapper isolates the need for visibility. Use `private_views_iff` directly in such cases.
* [`Sampleable`](Definitions/Protocols/Leakage.lean) concerns the full **adaptive** view. A public supported representative with efficient execution suffices. The reference specifies a distribution and the simulator receives no secret. Lean leaves the efficiency predicate and uniformity across public parameters to the application. A proof about counts alone gives neither an efficient sampler nor an online simulator.

This explains why a condition on uncompiled source syntax alone cannot characterize arbitrary wrappers. A prover can send openings in an outer message. A wrapper can also hide an otherwise observable choice. The exact reduction identifies the assumptions needed in each direction.

#### How the local proofs compose

The table follows the intermediate values inside `recurse`. Both `normalize inner` and `recurse blinding commit outer inner` derive the same schedule. [`Normalize.graph_iff`](Proofs/Protocols/Normalize.lean) applies to the fixed graph. [`transfer_recurse`](Proofs/Protocols/Transfer.lean) applies to the recursive graph and charges the errors for obtaining a checked opening and relating it to the original replies.

Start with the [two-node example](../evidence/Proofs/Examples/Privacy.lean) and the [gate expansion rule](../verity/README.md#implementing-an-operation). Follow one of two independent arguments through the same program.

| Program | Availability and privacy | Acceptance |
|---|---|---|
| One operation | [`TotalReply`](Properties/Slots.lean) requires each reply to succeed at the declared width on every input. A challenged computation needs a live send request. | [`replay_challenged_eq`](Proofs/Protocols/Normalize.lean) reads the expected challenge and response, checks both widths and verifies the response. |
| `g.expand (implement rule)` | [`TotalReplies.expand`](Proofs/Protocols/Replies.lean) lifts local availability to the graph. | [`replay_expand`](Proofs/Protocols/Normalize.lean) lifts an operation’s verifier semantics to the graph, including the unused transcript suffix. |
| `fixed := Normalize.schedule inner` | [`TotalReplies.normalize`](Proofs/Protocols/Replies.lean) implies totality on reached histories. [`total_stop`](Proofs/Protocols/Stopping.lean) makes stopping public. | [`replay_iff`](Proofs/Protocols/Normalize.lean) identifies a canonical accepting transcript with accepting replay of its active projection. |
| `hidden ← fixed.conceal blinding commit` | [`private_conceal`](Proofs/Protocols/Slots.lean) simulates the prefix for each adaptive auditor. It needs no acceptance premise. | [`ready_conceal`](Proofs/Protocols/Slots.lean) uses perfect source replay to obtain a true statement on a well-formed delivery. It needs no hiding premise. |
| `hidden.recurse outer` | [`resume_close`](Proofs/Protocols/Adaptive.lean) handles the three continuations. [`private_recurse`](Proofs/Protocols/Privacy.lean) composes their simulation with prefix privacy. | [`perfect_iff`](Proofs/Protocols/Completeness.lean) characterizes honest success. [`ready_generated`](Proofs/Protocols/Completeness.lean) handles individual honest draws. Soundness has its own assumptions below. |

**How local is totality?** The easiest rule checks a reply on arbitrary wires. It composes through `comp`, `withInput`, both arms, maps and scans. This can overstate the work. A decoder may fail on values its predecessor never emits. [`Total.append_iff`](Proofs/Protocols/Replies.lean) gives the exact weaker obligation for two consecutive slot lists. Prove the first part total, then prove the suffix total only on histories the first part can produce.

**How local is stopping?** Keep the same secret, tape and complete history across the boundary. [`stopAt_append`](Proofs/Protocols/Replies.lean) adds every suffix challenge to the skip count if the prefix failed. Otherwise it runs the suffix at the reached history, advancing the challenge and reply indices separately. Comparing isolated fragments after averaging out shared randomness is unsound. For instance, reveal a fair bit $r$ in one fragment and $r \oplus x$ in the next. Each marginal is uniform and the pair reveals $x$.

#### How to prove privacy for a new protocol

[**`private_normalize`**](Proofs/Protocols/Slots.lean) is the constructive sufficient theorem. It gives a simulator and an error bound for adaptive verifiers. It needs no prefix decoder or supported reference. Start with fixed inputs safe to disclose. [`conceal_iff`](Proofs/Protocols/Routing.lean) proves that concealment succeeds for every normalized interaction with distinct parties. The outer graph must pass Core’s scope check.

| Obligation | Who discharges it |
|---|---|
| [`Total`](Properties/Slots.lean) on reached histories, including malformed answers | The protocol author proves that each active private request yields a reply of the declared width. Padding bypasses the source request and still consumes blinding randomness. |
| Perfect acceptance on [`Generated`](Properties/Slots.lean) transcripts | The protocol author proves source replay accepts the active projection for all correctly sized challenges, including unused ones. |
| Private inputs | Supply the source at logical reply index $k$ (including padding), a typed provider returning the requested mask, and the outer provider. [`feeds` and `combined_first`](Proofs/Protocols/Routing.lean) prove the physical indexing and first-phase stability. |
| Hiding, outer ZK and simulator cost | The construction supplies single-message hiding, closure under the simulated continuations, adaptive auxiliary-input outer ZK, public handling of malformed complete statements and efficiency of the composed simulator. |

The compiler proofs derive the remaining facts. [`follows` and `prefix_ideal`](Proofs/Protocols/Slots.lean) connect actual deliveries to the dummy prefix. On complete, well-sized histories, [`opens`](Proofs/Protocols/Slots.lean) recovers the exact openings and canonical transcript. [`ready_of_replay`](Proofs/Protocols/Adaptive.lean) and [`relation_iff`](Proofs/Protocols/Conceal.lean) establish a true outer statement. On missing statements [`outer_skips`](Proofs/Protocols/Scope.lean) proves exactly one skip for every outer verifier action, including scan copies.

The simulator sends fresh commitments to zeros, lets the auditor choose its challenges from the simulated history and resumes from the resulting log. It uses the outer simulator on well-sized statements, a public rejection path on malformed complete statements and the graph’s skip count on missing ones. Honest-verifier ZK alone leaves the adaptive continuation uncovered.

The order of the proof matters. First replace the outer proof on **real**, well-sized histories, where replay establishes truth. Then replace commitments, starting with the last. Dummy commitments need not have accepting openings. The simulator must run within budget on those inputs too, but its ZK guarantee is used only on true statements.

For $M$ equally weighted choices per mask, $T$ outer tapes, single-send advantage $\delta/M$ and outer advantage $\varepsilon/T$, [`hidden` and `loss_eq`](Proofs/Protocols/Adaptive.lean) with [`private_recurse`](Proofs/Protocols/Privacy.lean) give

$$
\operatorname{Adv} \le d\,\delta/M + \varepsilon/T.
$$

Each single-message test runs the remaining dummy simulation before applying the final test. [`statistical`](Proofs/Protocols/Slots.lean) handles unrestricted tests. A computational application must justify the resource bounds for auditors and composed tests. Count refusals, failures and unused random draws in the experiment. A small error on each fixed script can grow under adaptation. In [`adaptive_gap`](Proofs/Examples/Leakage.lean) a fixed guess matches a random bit on half the tapes. An auditor that first sees the bit matches it on every tape.

#### What can be relaxed?

* **Continuation.** [`private_cut_iff`](Proofs/Protocols/Preservation.lean) needs only equality of the prefix laws and the conditional laws of the final log given a readable prefix, plus efficient sampling of the common law. This averages over all hidden states reaching the same observation.
* **Commitment hiding.** [`private_stopping_on_iff`](Proofs/Protocols/Stopping.lean) allows a reference message for each script, slot index and width. [`Covered`](Properties/Slots.lean) restricts the comparison to reachable replies that survive delivery. A failing pending batch imposes no hiding obligation. A verifier who refuses after delivery still sees that batch.
* **Fixed layout.** For a general [`Dialogue`](Definitions/Protocols/Leakage.lean), test the joint law of the visible requests **and ending** on each script. The abstract script numbers requests from one. Include observable tags, widths, skips and failures in the trace unless they can be reconstructed from it and the auditor’s actions. [`private_traces_iff` and `adaptive_iff`](Proofs/Protocols/Leakage.lean) give the exact criterion when this trace is the view. [`private_iff`](Proofs/Protocols/Leakage.lean) transfers it through a faithful, readable ideal interface. [`Follows`](Properties/Schedule.lean) allows the next visible step to depend on simulated commitments.
* **Round count.** [`rounds_iff`](Proofs/Protocols/Leakage.lean) suffices for identical request formats and a single ending. A visible tag or different ending breaks that reduction. Even identical marginal length laws can leak when correlated with the auditor’s challenge. See the [separations](Proofs/Examples/Leakage.lean).
* **Control flow.** Public control implies a common control law. A common law implies trace privacy if the control record and script determine the trace ([`of_public`, `of_control`](Proofs/Protocols/Leakage.lean)). Secret control can disappear entirely. A fixed schedule is sufficient. [Padding](Proofs/Protocols/Leakage.lean) can create one given a public bound, compatible formats and hidden private results. The abstract model also permits finite runs with no common bound.
* **Totality and completeness.** Total replies simplify simulation. The exact stopping test permits partial replies. Perfect inner completeness justifies invoking ZK for true statements. Other outcomes need their own simulation argument. Honest acceptance still needs completeness of the outer proof.

#### What does acceptance buy?

For ordinary soundness, [`Online.preserves`](Proofs/Protocols/Online.lean) needs consistent opening choices on the surviving trials. [`preserves_of_binding`](Proofs/Protocols/Online.lean) shows when ordinary outer soundness and perfect binding suffice for an unrestricted prover class. The [resource-bounded version](RECURSION.md#how-to-get-an-online-prover) requires an admissible decoder and accounts for simulation work. The following is an alternative when one has an extractor.

[`sound_conceal`](Proofs/Protocols/Conceal.lean) bounds acceptance on a fixed false public input. Fix the prover, its inputs and other randomness. Use the product of the honest challenge samples, counting every refusal. The bound adds three errors on this same sample space.

1. The outer proof accepts but the extractor fails to supply a checked opening of the actual public statement.
2. The opening disagrees with one padded prover that produces replies online from the earlier transcript. This is where binding, extraction, and the link to the issued challenges matter. A consistent opening found after the last challenge does not by itself give an efficient online prover.
3. The source verifier accepts the projected exchange with a fixed private padding tape. [`Normalized.simulate_padded`](Proofs/Protocols/Padding.lean) supplies one such tape across the entire challenge experiment. Charge this tape and the simulation work to the source prover.

Use the same challenge law in the inner soundness bound. [`publicCoins`](Proofs/Protocols/Recursion.lean) transfers uniformity conditional on the full earlier history, including unused challenges. The privacy auditor can choose its answers freely.

**A value and a wire.** [`Product.checked`](../evidence/Proofs/Examples/Privacy.lean) illustrates one multiplication over $\mathbb F_2$. With public operands $a,b$ and challenge $(s,t)$ the verifier checks $T=(a+s)(b+t)$ and returns $ab$. For $a=b=0$, sending zero passes three of four challenges. On that success set $T$ is an available constant. Across all four challenges $T$ equals one exactly once. Each wire in $\{0,1,s,t\}$ equals one zero, two or four times. That gives the novelty premise of [`Complexity.subtract`](Proofs/Complexity/Subtract.lean) for these wires. [`Product.correspondence`](../evidence/Proofs/Examples/Privacy.lean) proves [`Matches`](Definitions/Correspondence.lean) if all four replays pass and the raw response comes from one eligible wire in the actual computation across all four runs. Recovering $T$ from an opening alone cannot identify that wire. A sketch, digest or commitment needs its own connection to the values credited. Count shared sources once.

**What is counted?** For $d$ reserved replies and $q$ challenges, [`conceal_counts`](Proofs/Protocols/Routing.lean) gives $3d+q$ reserved action nodes including $q$ verifier turns. The three prover nodes are the reply, blinding request and commitment. [`actions_comp`](Proofs/Dataflow.lean) appends the outer actions. This measures the schedule. Local work can be recomputed across replies and needs separate accounting. [Core’s view](Properties/Recursion.lean) records delivered arguments, answers, skips and delivered branch choices. It omits timing, private routing state, private turn counts, attester traffic and other side channels.

### When does recursion preserve a claim about the actual prover?

**Keep the execution fixed.** An opening gives a transcript. A construction may need a value at a particular gate, a deadline, or the same sources across several executions. Replaying a different prover that sends the right messages can change every one of these facts.

Fix the whole experiment, including the prover, its input, the challenge law and any auxiliary randomness. Let $A$ mean recursive acceptance. Let $B$ be the premise the construction needs **on that run**. For example, $B$ could say that the inner verifier accepts the actual raw messages. On a finite list of trials write $|F|$ for the count of event $F$, including multiplicities. Keep refusals in the list. [`Transfers.iff_events`](Proofs/Protocols/Transfer.lean) gives the exact price of preserving all joint bounds.

$$
|A \setminus B| \leq \delta
\quad\Longleftrightarrow\quad
\forall F,\quad |A\cap F| \leq |B\cap F|+\delta.
$$

For necessity take $F=\neg B$. For sufficiency split at $B$. A particular failure test can cost less. The equivalence quantifies over **all run events**, including events that distinguish two executions with identical outputs.

* **One execution.** Take $F$ to be failure of a property of the actual computation. [`sound_actual`](Proofs/Protocols/Transfer.lean) uses the verdict and program replay from the same [`observe`](Properties/Period.lean). A missing replay cannot witness the property. If the construction bounds $|B\cap F|$ by $\eta$, the recursive bound is $\delta+\eta$.
* **A family of executions.** Keep the actual runs in $A\cap B$. [`Transfers.family`](Proofs/Protocols/Transfer.lean) passes a family of size greater than $k$ to the construction whenever $|A|>k+\delta$. Recheck any hypothesis about its support. Many accepting trials can repeat a single challenge. Fixed sources, distinctness and savings must all refer to the same family.

#### Two ways to cross the commitment

[`Slots.statement_eq`](Proofs/Protocols/Routing.lean) identifies the public statement with the inputs, challenges and commitments from the execution log, even for arbitrary prover replies. [`Opened.transcript`](Proofs/Protocols/Transfer.lean) recovers an accepting opening on runs covered by outer soundness. There are two different uses of that fact.

1. **Use the earlier raw answers.** [`Aligned`](Properties/Recursion.lean) says every opening of a delivered commitment agrees with the corresponding earlier reply, including padding. Binding and evidence that the actual reply and mask produced the commitment suffice. [`transfer_recurse`](Proofs/Protocols/Transfer.lean) adds the outer and alignment exception counts. [`Accepted.replay`](Proofs/Protocols/Transfer.lean) then erases padding and replays the source interaction. A construction using this route still needs its execution argument on these runs.
2. **Use what determined the commitment.** Sometimes the construction only needs the opened value to be a function of a particular observation. [`factors_iff`](Proofs/Protocols/Transfer.lean) gives the exact test on the surviving executions. Whenever two observations agree, the required values must agree. Choose a representative for each observation that occurs. This proves existence, with no efficiency claim. It works for a bound against arbitrary postprocessing.

Binding alone cannot justify the first route. In [`wrong_wire`](../evidence/Proofs/Examples/Hashing.lean) the prover puts one on the private reply wire and commits to zero. The recursive verifier checks the unique valid opening and accepts. The raw exchange fails. Core allows the prover to choose its reply at each reached action. The second route still works when the commitment itself supplies the observation required by the construction.

#### Test case · one hash query

Fix a base run $x$. Draw a fresh hash seed $h$ independently. The prover may query $q(x)$ once or skip the query. Let $o$ be the optional result. Suppose the commitment is determined by $(x,o)$, the digest encoding is injective and the commitment binds. On two sound accepting runs with the same $(x,o)$ the same commitment opens to both required digests. Hence the digests agree. [`hashed`](../evidence/Proofs/Examples/Hashing.lean) proves this using the third reached prover action of the compiled graph. The private reply may be unrelated. The outer proof can subsequently depend on the seed.

Now suppose the target is $T(x)$ and the digest has $N$ possible values. [`Fresh.miss`](Proofs/Protocols/Hashing.lean) needs only uniformity and pairwise independence. If the query misses $T(x)$, even after observing $o$ the target digest is uniform. Split by the observed result and sum. The seed stays hidden except for the permitted oracle response until the commitment is fixed, or the same dependence must be proved by other means. Collision resistance alone gives no such law.

Let $E$ consist of trials that accept, satisfy the required evidence and query the target. Let $p$ be the fraction of base runs with at least one seed represented in $E$. Write $e$ for the fraction of all trials that accept without the required evidence. [`support_bound`](Proofs/Protocols/Hashing.lean) proves, with integer counts,

$$
\Pr[A] \leq e + p + \frac{1-p}{N}.
$$

A represented base run contributes at most one. Every other base run either misses the target or has no surviving success. This is why the guessing term applies only to the missing fraction. [`of_observation`](Proofs/Protocols/Hashing.lean) turns the bound into [`Matches`](Definitions/Correspondence.lean) on $E$ given fixed eligible sources for the query bits. A different wire on each run would leave a [gap](Proofs/Examples/Moving.lean).

For two products $T=((a+s)(b+t),(a+s)(d+u))$ over $\mathbb F_2$, draw $(s,t,u)$ uniformly. On any seven of eight challenges the two functions differ from each other and from each available bit in $\{0,1,s,t,u\}$. Thus

$$
\Pr[A] > e + \frac34 + \frac{1}{4N}
$$

forces the required support. [`Products.recursed`](../evidence/Proofs/Examples/Hashing.lean) fixes a program, input and random tape, runs the recursive graph and indexes the resulting unrolled circuit by gate number. Its evidence premise charges any accepting trial without a checked opening, program replay or materialized query bits at the designated positions. Padding the trace with zeros cannot supply missing gates. [`Complexity.subtract`](Proofs/Complexity/Subtract.lean) then reduces the combined cost of gates and extra input bits by at least two units when both products are supplied free to a common trace decoder on $E$.

**What was checked.** The finite test uses all eight affine hashes of two bits to one bit and transparent binding commitments. The verifier checks the opening itself. All 64 honest trials pass. Making one query on $(T_1,T_1)$ gives exactly 56 acceptances in 64 recursive trials, with a target query on only six challenges. The strict threshold is necessary for the support conclusion.

**What remains assumed.** An application must justify the outer error, the binding or agreement used, the challenge and oracle laws, the information available before commitment and the placement of the actual query inputs. The test supplies no hiding. The saving is a conditional reconstruction bound. Pricing the supplied values and justifying a physical device, traffic or deadline claim remain separate obligations.

## Composition

Let $d$ be the **message** the declaration protocol outputs. The verifier may see the declared circuit in full, or just a commitment. For each proof or accounting check $i$, write $R_i(C,d)$ for the claim it establishes about the actual computation and that message.

**What does one message guarantee?** The [policy obligation](Definitions/Composition.lean) is

$$
\forall C\in\mathcal H,\ \forall d,\qquad
\mathrm{policy}(d)=1\ \land\ \bigwedge_i R_i(C,d)
\quad\Longrightarrow\quad C\in\mathcal E.
$$

[Lean proves](Proofs/Composition.lean) that we can equivalently collect the feasible computations for which **one allowed message satisfies every claim** and check that this collection lies in $\mathcal E$. Different messages can justify different subsets of that fixed set. Usefulness separately requires that each supported workload can pass.

The protocol designer proves the implication. At runtime the verifier checks the policy and the proofs. For example, when $d$ hides the circuit, the proof can require that its opening contain a minimum number of distinct, eligible positions. An empty declaration then fails even if every local correctness check holds.

**Which private values must agree?** Suppose SPOT and compute accounting both refer to a vector of outputs. Write $z$ for the data they must share, including which outputs those are and their values. Each check can prove its own relation

$$
R_i(C,d)\iff \exists z,\ \mathrm{Opens}(d,z)\land Q_i(C,z).
$$

If each opening of $d$ gives the same $z$, [Lean proves](Proofs/Protocols/Commitment.lean) that all these checks together establish $\exists z,\ \mathrm{Opens}(d,z)\land\forall i,\ Q_i(C,z)$ for any nonempty group of checks. Each $Q_i$ can still use its own proof witnesses. Without agreement, one check could use one vector and another check a different vector. In that case prove a joint claim or establish agreement separately. A construction using computational binding must bound the probability of inconsistent openings and include it in the error analysis.

**Which periods does the theorem cover?** Every graph built by [`period`](../verity/protocols/Verity.lean), including local computations, loops and message-dependent branches. [The projection laws](Proofs/Protocols/Dataflow.lean) cover wiring, sequencing and loop expansion for each party. A general correspondence between connected channels and the graph interpreter remains open.

[`Execution.accepted`](Proofs/Protocols/Composition.lean) splits the record of an accepting interaction into the declaration, the interleaved checks and the final verifier action. Each child uses the deliveries from that same run, retaining their original indices for each party. No party receives the full record. Each child approved the same declaration $d$ that passed policy. Agreement on private contents still requires the opening argument above.

**Which replies count?** The [finite experiment](Properties/Period.lean) describes prover replies by a candidate table and checks them against $P$. For the full security claim, a construction must prove that whenever any table replays on the same draw, the chosen table yields that same verdict and actual circuit. [An example](Proofs/Examples/Program.lean) shows why an arbitrary table of aborts fails this requirement.

**What can make the final decision incorrect?** For each child $i$, let $\delta_i$ bound the probability that its own verdict is one and a matching replay violates $R_i(C,d)$. Count this event even if a sibling aborts. Let $\delta_{\mathrm{replay}}$ bound the probability of a positive final verdict with no matching replay of the prover program.

Under feasibility and the policy obligation, [`period_sound`](Proofs/Period.lean) gives

$$
\Pr\big[b=1\ \land\ (\text{no matching replay}\ \lor\ C\notin\mathcal E)\big]
\le \delta_{\mathrm{replay}}+\sum_i\delta_i.
$$

All probabilities use the original experiment, including aborts. Lean [counts runs](Definitions/Finite.lean) with multiplicity. Divide by the nonzero total for the displayed rates. The [union bound](Proofs/Composition.lean) requires no independence. Multiplying errors for repeated checks requires a [bound on fresh continuations](Proofs/Finite.lean) after every surviving prefix. [Padding the schedule](../evidence/Examples/Rounds/Declaration.lean) earns no additional reduction in error.

## How to read a resource claim

Start by establishing what the check forces the prover to compute. Then [bound what the actual computation can also accomplish](#properties-and-transfer-theorems).

1. **Materialization.** Which bits must occur at which actual sources, on which devices, by what deadline?
2. **Causality.** What was fixed before the challenge? Which later inputs could affect the response?
3. **Complexity.** Given those inputs, how much work or additional information does producing the required tuple cost?

For the last two questions, fix a family $\Omega$ of runs. Write

$$
X\xrightarrow{c,k}Y
$$

when [one fixed circuit](Definitions/Complexity.lean) with at most $c$ computed gates recovers the entire tuple $Y$ from $X$ and $k$ extra bits on every run in $\Omega$. The extra bits may depend arbitrarily on the run. Their production is free. Specify the gate basis, all input wires and whether constants are available. With free constants a single run gives no lower bound.

Write $X\xrightarrow{\infty,0}Y$ when equal $X$ implies equal $Y$ throughout $\Omega$. For example, if $X$ is the history before a challenge, this [causality statement](Definitions/Causality.lean) says that later choices cannot change $Y$. It places no finite bound on work. For a common basis and family, [composition of decoders](Proofs/Complexity.lean) gives

$$
X\xrightarrow{c,k}Y \ \land\ Y\xrightarrow{d,b}Z
\quad\Longrightarrow\quad X\xrightarrow{c+d,k+b}Z.
$$

These are upper bounds. A joint circuit may share intermediate results. Adding lower bounds requires justification that the same work cannot satisfy both claims.

**When the circuit varies.** The [family theorem](Proofs/Period.lean) requires a decoder valid across the entire comparison family, derived from even one positive run satisfying all relations. The comparison family specifies where the decoder must work. The list of verifier runs supplies the error weights. A [common rule for each tick](Proofs/Accounting/Local.lean) is one way to justify this. Its inputs must include any control choices that convey information.

### What a commitment tells us

A [binding commitment](Definitions/Protocols/Commitment.lean) fixes the opened value once its message is fixed, outside the binding error event. This alone says nothing about the device that computed it.

For a resource claim, identify the actual block, its ordered input sources and the outputs carrying the observed receipt. `Produced` requires the values at those sources to agree with the proposed inputs and the receipt to equal the commitment function on them. Include the randomness among the inputs when needed. If those same positions work across the comparison family, [correspondence](Proofs/Protocols/Commitment.lean) follows for the inputs and receipts together. This is a premise about the actual circuit. A successful opening alone supplies no such premise.

A [two-period example](Proofs/Examples/Tradeoff.lean) gives two toy receipts with a shared input. The joint argument counts that input once. Only a further complexity argument gives a cost.

### Work and bandwidth

Select a block of $C$. Fix the circuit, placement and legal delivery schedule across $\Omega$. Suppose the same wires in the block or at its inputs carry the required tuple $Z$ on every run. Let $A$ list the initial cache bits and all fresh local inputs. Let $R$ be the ordered bits that arrive from other devices. Count $w$ computed gates and $r$ arrivals, including repeated copies.

[Extracting the block](Proofs/Accounting/Tradeoff.lean) gives $(A,R)\xrightarrow{w,0}Z$. Using $R$ as the extra bits gives $A\xrightarrow{w,r}Z$. Now suppose an independent argument rules out a pair of budgets. The [common resource bound](Proofs/Accounting/Tradeoff.lean) is

$$
A\not\xrightarrow{c,k}Z \quad\Longrightarrow\quad w>c \ \lor\ r>k.
$$

| Given | Conclusion |
|---|---|
| At most $k$ bits can arrive | [Work](Proofs/Accounting/Tradeoff.lean) exceeds $c$ gates. |
| At most $c$ gates can run by the deadline | [Incoming traffic](Proofs/Accounting/Tradeoff.lean) exceeds $k$ bits. |

Each row needs its own upper bound. Excluding one pair alone cannot tell us which resource exceeded its budget. The [two-period example](Proofs/HARDWARE.md#when-can-a-transfer-replace-computation) shows both possibilities and how keeping the actual $R$ strengthens the result when the sender lacks the challenge.

**What if we locate only a receipt $Y$?** If $Y\xrightarrow{d,0}Z$, composition gives $A\xrightarrow{w+d,r}Z$. Any lower bound on the combined work must allow for those $d$ decoding gates. A circuit computing the receipt from $Z$ gives the arrow in the opposite direction.

### Properties and transfer theorems

A **transfer theorem** takes a property of the declared computation and evidence linking it to the prover, and concludes something about the **actual computation**. A security theorem can then use that conclusion to bound the probability of passing the check and solving a private task.

#### Complexity of the declared function

Start with the declared functions $(f_i)_{i\in I}$, one index per occurrence. Two reads of the same slot have different indices. Organize [results](Proofs/Examples/Transfer/Declared.lean) by two independent choices.

1. **Grouping.** Which evaluations must one implementation produce together? For $S\subseteq I$ the joint function is $f_S=(f_i)_{i\in S}$. A result can cover a family of such sets, for example every selection of reads touching exactly $d$ slots.
2. **Complexity measure.** Which resource is counted, in what units, and which other budgets are fixed? One result can constrain several budgets simultaneously.

| Grouping | Gate count | Retained information | Communication |
|---|---|---|---|
| [Two masked products sharing a weight](#two-multiplications-sharing-a-weight) | Four NANDs necessary at fixed operands for success above $3/4$ | The bound survives arbitrary preprocessing of the operands | With challenges fixed, two one-input blocks suffice |
| [Any fixed subset of XOR reads](#two-reads-sharing-an-encoding) | One XOR per selected occurrence | Without deliveries, one bit per distinct selected slot | For a covering schedule, bits fixed before the challenges can replace saved bits one for one |
| [One XOR read per slot in order](Proofs/Examples/Transfer/Reads.lean) | $w$ gates and $r$ incoming bits satisfy $w+r\ge n$ | $b$ saved bits satisfy $b+r\ge n$ | The two inequalities together are exact for $n$ slots when incoming bits can depend on challenges |

Read each entry with its hypotheses. The XOR rows use independent uniform key and challenge bits and require joint correctness on a strict majority of draws. The decoder gets the incoming bits all at once. [Communication between circuit blocks](Definitions/Communication.lean) and bits supplied to a decoder have different definitions. A [hardware model](Proofs/HARDWARE.md) is needed to interpret either as physical traffic.

When adding a result, link its Lean statement under the relevant grouping and measure. Specify the available inputs, timing, gate basis and success condition. In particular, a cycle can select a group of reads, impose a limit on the state carried into those reads, or do both.

**Combining results.** Across groupings, study $f_{S\cup T}$ directly. For exact circuit cost with the same inputs and free output selection,

$$
\max\{\mathrm{Cost}(f_S),\mathrm{Cost}(f_T)\}
\le \mathrm{Cost}(f_{S\cup T})
\le \mathrm{Cost}(f_S)+\mathrm{Cost}(f_T).
$$

Projection gives the lower bound and running both circuits gives the upper bound. Shared work can make the upper bound loose. Across measures, intersect necessary constraints on the **same implementation in the same experiment**. Separate minima may require different implementations. To show a budget tuple is attainable, exhibit one implementation meeting every limit. When the correct set varies with the draw, a [separate argument](#what-the-other-proofs-supply) must handle that variation.

##### Work and retained bits

Fix the gate basis. Let $S$ select output positions and $E$ be a set of input and challenge pairs $u=(x,\sigma)$. Write $X(u)$ for the free wires and $h(u)$ for what is known when $b$ extra bits are chosen. A pair $(c,b)$ is feasible for $f_S=(f_i)_{i\in S}$ when

$$
\exists f' \text{ of circuit size at most }c,\quad
\forall a\;\exists z\in\{0,1\}^b\;\forall u\in E,\quad
h(u)=a\ \Longrightarrow\ f'(z,X(u))=f_S(u).
$$

[`Complexity.Prepared`](Definitions/README.md#recovery-across-a-family-of-runs) fixes one decoder, including its wiring, across $E$. It charges only the decoder. The string $z$ can contain anything, but the same string must work for every continuation of $a$. A lower bound excludes pairs for **every** decoder and choice of strings. An upper bound supplies one construction.

| Question about $f_S$ | What to measure |
|---|---|
| What is its circuit complexity $m$? | Minimize $c$ at $b=0$. The timing $h$ drops out. |
| How many distinct output bit functions $d$ are missing from $X$? | Let $h(u)=u$. Minimize $b$ at $c=0$, or equivalently minimize $c+b$. |
| What can preprocessing save? | Fix $h$ before the fresh challenges. Bound $c$ as a function of $b$. |

[`Prepared.total_iff`](Proofs/Complexity/Prepared.lean) gives the two ways to measure $d$. A string chosen after the entire input is known can supply one bit per gate. With zero gates each output wire must select an input or a supplied bit. Repeated functions count once. Constants are free only when available. For a computable NAND declaration, [`source_iff_zero`](Proofs/Transfer/Declared.lean) identifies lower bounds on $d$ with lower bounds on distinct computed gates supplying the outputs. With nonempty input ports the [loss in the general reuse argument](Proofs/Transfer/README.md#what-limited-reuse-measures) is $m-d$ on the full domain.

[Selecting fewer outputs or restricting the domain](Proofs/Complexity/Prepared.lean) preserves feasibility. The converse can fail. Even a hard function costs zero on a single input with free literals. Two individually cheap reads may need different saved bits together. When $X$ omits necessary inputs, a zero-bit solution may be impossible.

#### What the other proofs supply

* A [sampled check](#3-spot) needs its own argument for which positions agree, on which inputs, and with what probability. [`Matches`](Definitions/Correspondence.lean) links each selected coordinate to one actual wire throughout $E$. If the correct positions vary, [account for the possible selections](Proofs/Transfer/README.md#when-the-incorrect-positions-change). A bound for each fixed $S$ allows a different decoder for each $S$.
* A [transfer theorem](Proofs/Transfer/README.md) chooses which bounds to use. Some additionally need a [low-communication implementation](Definitions/Communication.lean) or a description of [which wires every optimal circuit uses](Proofs/Examples/Transfer/TwoReads.lean). The budgets alone need not determine that structure.
* A [hardware argument](#6-poub) identifies what the device could retain or receive and when. An unrestricted auxiliary bit can already be the answer to a fresh challenge. Counting it as a pre-challenge memory bit would change the problem.

#### Functions of one draw

A developer wants to compute a **target function** $g$. Verity requires the developer to compute a **declared function** $f$ as well. How much does it cost to compute both in one circuit, allowing arbitrary sharing?

The **declared circuit** $\hat C$ specifies $f$. The **actual circuit** $C$ may use a different algorithm. To apply a joint cost bound, we need evidence that $C$ computes $f$ on the same draws on which it computes $g$. The verifier may see only a digest or a sample of the declared values.

Both functions take the same input $x$ and challenges $\sigma$. Write $w=(x,\sigma)$ for one draw and $E$ for the draws on which we require agreement. Fix the gate basis and which input bits the circuit receives. When these choices are clear, write simply $f$, $g$ and $\mathrm{Cost}(f,g)$.

| Lean type | Value on draw $w$ |
|---|---|
| `inputs : W → I → Bool` | The bits available to the circuit, indexed by input wire |
| `f : W → J → Bool` | The declared function’s output $f(w)$ |
| `g : W → K → Bool` | The target function’s output $g(w)$ |

For example, `f w` is the whole vector of declared values and `f w j` is bit $j$. If $w$ is itself the vector of available bits, use `inputs = id`. Otherwise specify the available bits explicitly. In a [read](../constructions/README.md#comparing-circuit-costs), the draw can include the write key while the circuit sees only retained bits and a fresh challenge. If two draws in $E$ give the same input bits, one fixed circuit must give the same answers on both.

For exact NAND costs, see [joint circuit cost](Proofs/Transfer/README.md#joint-circuit-cost). The same definitions give bounds on shareability and the cost multiplier for masked matmul and logical reads.

#### Which bounds does a transfer use?

[`Size inputs f c E`](Definitions/Declared.lean) specializes the zero-bit case to NAND circuits. `SizeLowerBound` requires at least $L$ gates on every agreement set above a specified probability threshold. `SourceBound` requires $L$ distinct computed gates directly supplying the answers there. [`security.Proofs.Transfer.All`](Proofs/Transfer/All.lean) gives the proofs that use these properties.

[`Comm inputs f b`](Definitions/Communication.lean) asks for a circuit computing $f$ whose blocks fit local and total limits on gates and incoming bits. Count a wire once per receiving block. Primary inputs constant on the full domain can be supplied as literals. `CommOn` requires agreement only on $E$. The circuit gets no indicator of $E$.

[**Distributional communication complexity.**](Proofs/Transfer/DistributionalComm.lean) When the comparison starts with $x$ alone, `DistributionalComm` lets an independent seed select a circuit. Together with $x$ it must reproduce the original joint distribution of draws, preserving $x$. Each circuit must meet the budget and agree on the relevant draws. [Deterministic computations](Proofs/Transfer/DistributionalComm.lean) use one seed. [Salted products](Proofs/Examples/Transfer/Salted.lean) use independent masks.

#### Two multiplications sharing a weight

[`TwoMul`](Proofs/Examples/Transfer/TwoMul.lean) fixes one weight bit, two input bits $x$ and three independent uniform challenge bits $\sigma$. The declared function $f$ returns the two products sharing the masked weight.

* Fix $x$. Correctness on at least seven of the eight challenges forces four NANDs (`hardness`), including two distinct gates that directly supply the products (`sources`). At zero operands `tight` attains four gates on all challenges, so $\beta=1$ for that declaration.
* [TwoMul.prepared](Proofs/Examples/Transfer/TwoMul.lean) allows any number of extra bits chosen from $x$ before the challenges. For fixed $x$ these are constants, which the circuit already has. The same four-gate lower bound holds.
* [TwoMul.total](Proofs/Examples/Transfer/TwoMul.lean) gives the other extreme. At zero operands, allowing the bits to depend on the challenges makes the minimum of $c+b$ equal to one per selected product. Supply the products directly. With both products selected, $m=4$ and $d=2$.
* Fix $\sigma$. Each product is zero, an input bit or its negation. Two one-input blocks suffice to supply the products and original inputs together (`simplicity`).

[`TwoRows.bounds`](../../security/Proofs/Constructions/PearlPlus/MatmulTransfer.lean) gives the gate, output source and communication bounds for bit zero of the D1 accumulators in a 2×1 integer example. A larger shape or different noise distribution needs its own proof.

For larger binary products [`LongDot.sources`](Proofs/Examples/Transfer/LongHardness.lean) counts the gates supplying the masked checkpoints, even with errors in some cells. With two banks of shared masks, [`Shared.Example.hardness`](Proofs/Examples/Transfer/RowScale.lean) applies that count to the declaration returning both checkpoints and the ordinary product. For each fixed operand input, success above $2^{-64}$ over uniform masks requires at least 95% of the stated gate budget. This example uses $2^{13}$ pairs of matrices of shapes $2^{18}\times256$ and $256\times2^{18}$.

#### Two reads sharing an encoding

Fix the address schedule $a$. For an encoded bit $v_{a_i}$ and fresh challenge $s_i$, the receipt is $f_i=s_i\oplus v_{a_i}$. Select any set $S$ of positions. The decoder sees all challenges and $b$ bits prepared from the store before the challenges. With independent uniform key and challenge bits, [`Reads.selected`](Proofs/Examples/Transfer/Reads.lean) gives the exact condition for agreement on any strict majority of the joint inputs, with one-bit gates and unit-cost XOR.

$$
c\ge |S|,\qquad b\ge |\{a_i:i\in S\}|.
$$

Save each distinct addressed bit once and spend one XOR per selected position. This works on every input. For the schedule $(A,A,B)$, positions $\{1,2\}$ need two gates and one saved bit. Positions $\{1,3\}$ need two gates and two saved bits. A threshold on $|S|$ alone loses the difference.

Why fix $S$? Consider two distinct addresses. [`TwoReads.echo`](Proofs/Examples/Transfer/TwoReads.lean) returns the two challenge bits with no saved bits or gates. Each answer is correct exactly when its encoded bit is zero. With independent uniform bits, at least one answer is correct on $3/4$ of the inputs, yet each fixed answer is correct on only $1/2$. The subset theorem therefore gives no credit for the event “at least one correct.”

[`Reads.passiveFrontier`](Proofs/Examples/Transfer/Reads.lean) splits $b=s+r$ into saved bits and passive deliveries fixed before the challenges. The receiver sees the whole vector at once, with free fan-out.

[`TwoReads.alone`](Proofs/Examples/Transfer/TwoReads.lean) gives the exact two-request case for AND and XOR. Repeating an address needs one saved or delivered bit. Reading different addresses needs two. In either case, `TwoReads.optimal` proves that an exact circuit with two gates uses both for the responses and must receive each requested bit directly.

#### Read-only snapshots

Freeze $n$ one-bit blocks for one encoding cycle. After the commitments the verifier samples one bit $\sigma$ and supplies it for every slot. At read $j$ the prover names a slot $a_j$, receives a fresh bit $s_j$ and sends

$$
f_j = s_j \oplus (B_{a_j} \oplus \sigma).
$$

[Snapshot](../constructions/ForcedReads/Snapshot.lean) uses transparent commitments and opens every read. The verifier counts each distinct slot once. The [live demo](../evidence/ForcedReadsDemo.lean) still uses independent slot keys and permits writes.

One circuit emits the addresses and receipts of all $m$ reads. It sees the public seed, both constants, $b$ arbitrary bits saved after encoding and the entire challenge vector. We count $w$ gates, with free wiring. Commitments, preparation and openings are outside this cost. In both experiments we assume the outputs match the addresses and digests in the observed transcripts. The verifier supplies the receipt equations and credit count. Refusals count as failures.

##### One fixed snapshot

Fix $B$ before sampling the uniform seed and independent challenges. The circuit can depend on $B$. On successful runs, equal seeds and equal challenge prefixes must give the same next address. [Snapshot.shared](../constructions/ForcedReads/Snapshot.lean) uses this timing condition as a premise. A single transcript cannot establish it.

For a given pair of schedules, one per seed, let $J_\sigma$ contain the read positions where the selected block encodes to one. With one saved bit, [SharedSeed.scheduled](Proofs/Examples/Transfer/SharedSeed.lean) prices the entire circuit at $|J_0\cup J_1|$ AND/XOR gates on any strict majority of inputs. For example, on $B=(0,1)$ reading slots $(0,1)$ at both seeds costs two gates. Reverse the order at seed zero and both schedules need an XOR only at the first read.

Now let the prover choose the addresses, including in response to earlier challenges. Let $t$ be the smaller of the counts of zeros and ones in $B$. For $1\le k\le\min(n,m)$ distinct credits, [SharedSeed.frontier](Proofs/Examples/Transfer/SharedSeed.lean) gives the exact minimum number of AND/XOR gates to succeed on more than half the inputs with at least one saved bit available.

$$
w_{\min} =
\begin{cases}
m & t=0,\\
\max(0,k-t) & t>0.
\end{cases}
$$

A slot matching the seed encodes to zero, so its receipt can reuse the challenge wire. Each read position that ever needs a nonzero encoding on a success requires its own gate. Flipping that challenge leaves earlier receipts unchanged and flips this one on a pair of successful runs. A strict majority guarantees such a pair for every position.

[SharedSeed.plan](Proofs/Examples/Transfer/SharedSeed.lean) attains the bound on every input. Choose as many matching slots as possible among the $k$ and read the mismatches first. For remaining reads, repeat a matching slot if possible, otherwise repeat slot zero. The whole schedule depends only on the seed. Save $\neg\sigma$ and each address bit is already an input wire. With zero saved bits, one extra XOR suffices to produce $\neg\sigma$.

For $B=(0,0,1)$, three reads and two credits, the schedules are $(1,0,0)$ at seed zero and $(0,2,2)$ at seed one. Only the first receipt ever needs a gate. If the address sequence is fixed across successful runs, [SharedSeed.fixed](Proofs/Examples/Transfer/SharedSeed.lean) requires all three gates. The [verifier checks](../constructions/ForcedReads/SynchronousCheck.lean) cover every three-bit snapshot and challenge vector.

##### Varying snapshots

Fix the shared key and sample the snapshot and challenges independently and uniformly. One circuit must work across snapshots. Let $p$ be the fraction of inputs accepted with at least $k$ credits. [Snapshot.bounds](../constructions/ForcedReads/Snapshot.lean) gives the following [circuit bounds](Proofs/Examples/Transfer/Chosen.lean) for $1\le k\le n$.

| Condition | Necessary budget |
|---|---|
| The circuit chooses addresses | $p\le 2^{b-k}$, hence $b\ge k$ if $p>1/2$ |
| One fixed address sequence across successes | $w\ge m$ if $p>1/2$ |
| Any address policy | $w\ge m$ if $p>1-2^{-n}$ |

The addresses tell us which bits the receipts reveal. Given the saved bits and challenges, we can replay the circuit and fill in the rest of the snapshot with at most $n-k$ bits. For the gate bound, restrict to the all-zero and all-one **encoded** stores. Every choice then reads the same bit. Fewer than $2^m$ failures force majority success on these two stores combined.

The gate threshold is sharp for one credit. Save the address of a zero encoding if there is one. Repeat that address and return each challenge unchanged. This costs zero gates for the address and receipt wires and succeeds except on the all-one encoding. [Chosen.zeroGates](Proofs/Examples/Transfer/Chosen.lean) uses enough saved bits to name one slot.

For any fixed key vector, XOR permutes the set of plaintext snapshots ([Snapshot.plaintexts](../constructions/ForcedReads/Snapshot.lean)). This argument needs variation in the data. For example, [Snapshot.twoSlots](../constructions/ForcedReads/Snapshot.lean) earns one credit by returning the challenge unchanged on three of four snapshots per seed. On the single snapshot $(0,1)$ it succeeds for every shared seed and challenge.

#### Storage and work with a public seed

Fix the data before drawing the seed. For read $j$ the prover names slot $a_j$ before seeing $s_j$ and sends $y_j$ before the next challenge. Let $M$ be the incorrect read indices and $D(S)$ the number of distinct slots named at indices in $S$.

$$
D(M^c)=|\{i\mid\exists j,\ a_j=i\ \land\ y_j=f_j(i)\}|.
$$

The declared receipt $f_j(i)$ depends on the seed, data and challenge. A slot with one correct response counts once even if another response for it is wrong. The set $M^c$ can change with the draw.

[Reads.WorkBound](Definitions/Reads.lean) states one point on the tradeoff. For every allowed address policy and one joint circuit for addresses and responses with $b$ saved bits,

$$
w<L \quad\Longrightarrow\quad \Pr[D(M^c)\ge k]\le\delta.
$$

Use faithful bit representations for slots and receipts. [Prepared](Definitions/Complexity.lean) allows an arbitrary $b$-bit string per seed, shared across all continuations. The circuit can see all challenges at once. Live timing constrains its output functions. The comparison charges shared gates once. A lower bound here also applies to a circuit that actually produces those outputs in order.

**An exact example.** [PairedSeed.frontier](Proofs/Examples/Transfer/PairedSeed.lean) uses a single uniform public seed $(u,v)$ of $r+n$ bits and independent uniform challenge bits. Fix a map $p:[n]\to[r]$ and a schedule of $m$ reads covering all $n$ slots, including repeats. For a fixed snapshot $B$,

$$
f_j(i)=s_j\oplus B_i\oplus u_{p(i)}\oplus v_i.
$$

Require **every receipt** to be correct together on strictly more than half the draws. With repeated reads this is stronger than earning credit for all $n$ slots. With binary AND and XOR gates and free wiring, the least online work over all pre-seed choices of $B$ is

$$
w_{\min}(b)=m+\max(0,n-b).
$$

The lower bound holds for every $B$ and every gate basis of fan-in two, including NAND. The [same counting argument](Proofs/Examples/Transfer/Reads.lean) also applies to stacked reads. It uses two properties of the encoding. Complementing $u$ flips every encoded bit, and the encodings together with $u$ determine $v$. Thus we can reuse one bit of $u$ across *all* slots or use a separate bit per slot. The seed still needs one independent bit of $v$ per slot.

At $B=0$, save up to $b$ pair parities, compute each missing parity once and use one XOR per read. This succeeds on every draw. The matching upper bound counts XOR as one gate.

Why distinguish receipts from slots? [Read one slot twice](Proofs/Examples/Transfer/SampledReads.lean) and answer zero both times. For either encoded bit, three of the four challenge pairs earn credit for the slot. Only one makes both receipts correct. This takes zero gates and zero saved bits.

**Sampling.** [Reads.sampledSlots](Proofs/Transfer/ReadSampling.lean) samples $t\ge 1$ times uniformly with replacement from $q$ distinct slots fixed before sampling. If $D(M^c)<k\le q$, at most $k-1$ pool positions can pass exact checks. Allowing an exceptional event of probability $\varepsilon_v$ for binding or verification, [Reads.WorkBound.acceptance](Proofs/Transfer/ReadSampling.lean) gives

$$
w<L \quad\Longrightarrow\quad
\Pr[\mathrm{accept}]\le\delta+\left(\frac{k-1}{q}\right)^t+\varepsilon_v.
$$

[PairedSeed.sampled](Proofs/Examples/Transfer/SampledReads.lean) proves this for one read per slot in order, $q=k=n$, $\delta=1/2$ and exact local checks. With two slots, one saved bit and two checks, a two-gate circuit passes with probability at most $3/4$. Three gates suffice for perfect answers at zero data. The general sampler allows the pool to depend on the transcript. A concrete complexity bound for adaptive addresses, a short seed or a different receipt function needs its own proof or explicit assumption. The connection to a physical memory link remains separate.

#### Stacked reads

How many gates are needed to compute all the receipts together if we can save $b$ arbitrary bits before the read challenges arrive?

[Stacking](Proofs/Examples/Transfer/Stacking.lean) models one encoding cycle with $n$ one-bit blocks. The first $r$ plaintexts are independent bits $B$, called roots. Each later plaintext is the encoding of an earlier block $p(i)$. This allows chains and branches. A plaintext that depends on a current encoding can be chosen after the seed arrives, so this family differs from a snapshot frozen before that seed. Fix $m$ addresses $a_j$ that cover every block, with repeats allowed. Each block has a public seed $\sigma_i$ and each read has its own challenge $s_j$.

$$
e_i =
\begin{cases}
 B_i\oplus\sigma_i & i\le r,\\
 e_{p(i)}\oplus\sigma_i & i>r,
\end{cases}
\qquad
f(B,\sigma,s)_j = s_j \oplus e_{a_j}.
$$

Count one gate per binary AND or XOR, with free fan-out. The circuit sees the seeds and all challenges together. Its only other input is an arbitrary string $z$ chosen at no gate cost. [Stacking.strings](Proofs/Examples/Transfer/Stacking.lean) specializes [Prepared](Definitions/README.md#recovery-across-a-family-of-runs) to this question.

$$
\exists f'\ \text{of circuit size at most }w,\quad
\forall B,\sigma\;\exists z\in\{0,1\}^b\;\forall s,\quad
f'(z,\sigma,s)=f(B,\sigma,s).
$$

[Stacking.frontier](Proofs/Examples/Transfer/Stacking.lean) gives the exact conditions on the two budgets.

$$
b\ge r,\qquad w\ge m,\qquad b+w\ge n+m.
$$

| Two reads | Minimal pairs $(b,w)$ |
|---|---|
| Two independent blocks | $(2,2)$ |
| One block read twice | $(1,2)$ |
| Two blocks with the first encoding as the second plaintext | $(1,3)$ or $(2,2)$ |

To attain the bound, save the first $\min(b,n)$ encodings, including all roots. Reconstruct each missing encoding once from its parent and seed. Spend one more XOR per receipt.

For a fixed budget $b\ge r$, the minimum gate count is $m+\max(0,n-b)$. Repeating a read costs one more gate. At fixed $m$, each additional block beyond $b$ adds one gate to the minimum. The depth of the stack makes no difference here.

[Stacking.necessary](Proofs/Examples/Transfer/Stacking.lean) gives the same lower bounds for any circuit correct on **more than half** of uniform draws of $(B,\sigma,s)$. Success means getting the entire vector right. The threshold matters. For a single root and one read, returning $s_1$ directly succeeds exactly half the time with no saved bits or gates.

1. On successful draws, $z,\sigma,s$ determine the receipts and hence every root. Distinguishing more than half the draws requires $b\ge r$.
2. Flipping all roots changes every receipt. Some such pair of draws must both succeed. Thus each output can vary at fixed public inputs. For binary gates, [publicInputs](Proofs/Complexity/Cone.lean) gives a fixed list of at most $w$ public bits that suffice alongside $z$. Flipping any one challenge also gives a successful pair, so all $m$ challenges must be on the list.
3. The roots, $z$ and the list determine every successful draw. The challenges and receipts recover every encoding by coverage. Each encoding and its plaintext recover its seed. Counting gives $r+b+w\ge r+n+m$.

If $z$ is chosen before the seeds, the roots already determine it. The last count gives $w\ge n+m$ regardless of $b$. Saving the roots and computing every encoding attains this bound ([beforeSeeds](Proofs/Examples/Transfer/Stacking.lean)). If $z$ is chosen after the challenges, $m$ bits can supply all receipts with zero gates ([afterChallenges](Proofs/Examples/Transfer/Stacking.lean)).

The complexity bound assumes fixed addresses and the stated timing. The [interactive protocol](../constructions/ForcedReads/Protocol.lean) lets the prover choose addresses. Connecting its transcript to the receipts the actual prover produced and when remains open. Interleaved deadlines and traffic on a physical memory link require separate arguments.

#### Four quantities for joint computation

Fix the gate basis, available input wires and domain of draws. Write $\mathrm{Cost}(f)$ for the fewest computed gates needed to produce $f$ exactly. A single circuit for $(f,g)$ may share arbitrary intermediate results. Assume finite costs and positive denominators. When comparing agreement sets $E$, use the same $E$ for every cost and write $\mathrm{Cost}_E$.

**Two functions.** The first two quantities depend only on this circuit problem.

| Quantity | Definition | Question |
|---|---|---|
| Shareability $\gamma$ | $1-\dfrac{\mathrm{Cost}(f,g)-\mathrm{Cost}(f)}{\mathrm{Cost}(g)}$ | What fraction of the standalone cost of $g$ can a joint circuit save? |
| Cost multiplier $\rho$ | $\dfrac{\mathrm{Cost}(f,g)}{\mathrm{Cost}(g)}$ | By what factor does requiring $f$ raise the minimum cost of obtaining $g$? |

**A declaration.** Choose a circuit $\hat C$ computing $f$ in that model. Its size counts computed gates. The **relative circuit complexity** $\beta=\mathrm{Cost}(f)/|\hat C|$ measures how much of that implementation is necessary. Changing $\hat C$ can change $\beta$ while leaving $\gamma$ and $\rho$ fixed.

**A budget.** Given an available budget $B$ measured in the same gates, the **declared fraction** is $\alpha=|\hat C|/B$. This is the only ratio that needs a budget. Substitution gives

$$
\rho\,\mathrm{Cost}(g)=\mathrm{Cost}(f,g)
=\underbrace{\alpha\beta B}_{\mathrm{Cost}(f)}
 +\underbrace{(1-\gamma)\,\mathrm{Cost}(g)}_{\text{extra gates for }g}.
$$

If a single circuit computes both functions within $B$ gates and $\alpha\beta<1$, then $B/\mathrm{Cost}(g)\ge (1-\gamma)/(1-\alpha\beta)$. Here $\rho$ compares minimum gate counts. Turning a device limit into $B$ or a gate count into elapsed time requires a separate hardware argument.

**Which results help?** A lower bound for $f$ gives a lower bound on $\beta$ once the declaration is fixed. Bounding $\gamma$ requires information about $g$ and shared work. See the [matrix](Proofs/Transfer/README.md#cost-bounds-for-exact-matrix-computation) and [read](Proofs/Transfer/README.md#two-targets-for-the-same-read) applications. A protocol still needs evidence identifying the declared values on the actual circuit.

#### What transfers to the actual computation?

The Lean statements use gate budgets directly. For a fixed agreement set $E$, the following three questions differ only in which values are inputs and which are outputs.

| Question | Lean statement for a budget of $c$ NANDs |
|---|---|
| Compute $f$ alone | `Size inputs f c E` |
| Compute $(f,g)$ jointly | `Size inputs (Complexity.joint f g) c E` |
| Compute $g$ given the inputs and the values of $f$ | `Size (Complexity.joint inputs f) g c E` |

A circuit given $f$ gets its output bits for free. A joint circuit can also use the gates that produced those bits. The [gap between these costs](Proofs/Transfer/README.md#how-much-does-sharing-help-a-second-task) matters when bounding $\gamma$.

For the following argument the protocol must establish that **one circuit of at most $G$ gates supplies both $f$ and $g$ on $E$**. [`joint_size`](Proofs/Transfer/Splice.lean) derives this from agreement at fixed positions in the same circuit. Measure every cost on that same $E$.

1. If $\Pr[E]>p_0$, the [circuit lower bound](Proofs/Transfer/LimitedReuse.lean) gives $\mathrm{Cost}_E(f)\ge L$. This alone leaves open what other outputs the same gates can produce.
2. [`LimitedReuse inputs f Δ`](Definitions/Transfer.lean) bounds the saving from shared intermediate work by $\Delta$ gates. For every $g$ and $E$,
   $$\mathrm{Cost}_E(f)+\mathrm{Cost}_E(g\text{ given } f)\le\mathrm{Cost}_E(f,g)+\Delta.$$
   The second circuit receives **both** the original inputs and $f$. Hence $G_{\mathrm{rem}}=G+\Delta-L$ gates suffice to compute $g$ given those values. [The same bound for full traces](Proofs/Transfer/Splice.lean) is equivalent.
3. Suppose $(\mathrm{inputs},f)$ can be reproduced with totals $(c_0,k_0)$. [`LimitedReuse.transfer`](Proofs/Transfer/LimitedReuse.lean) gives a circuit reproducing $g$ on $E$ with totals $(c_0+G_{\mathrm{rem}},k_0+2G_{\mathrm{rem}})$, provided a block can fit one NAND and two incoming bits. This is an upper bound on the communication complexity of $g$. The prover may have used more communication.

**How large is $\Delta$?** For computable $f$ with a nonempty input interface, [the smallest possible loss](Proofs/Transfer/README.md#what-limited-reuse-measures) is the minimum gate count for $f$ minus the number of distinct output functions absent from the available inputs, both measured on the full domain. Even [one private bit](Proofs/Examples/Transfer/OneBit.lean) can attain the entire saving. [Which answers we check](Proofs/Transfer/README.md#which-second-answers-fit) also affects how useful $f$ itself is.

**Other transfer theorems.** With a source bound of $L$ distinct computed gates, the same joint size premise gives a direct [`SourceBound.residual`](Proofs/Transfer/Sources.lean) bound of $G-L$ gates given $(\mathrm{inputs},f)$. For [two declarations](Proofs/Transfer/README.md#how-do-two-declarations-compose), first make the earlier answers available to the second. The source bounds then add, as do the upper bounds on losses. This counts shared work once.

Some proofs use the structure of a particular NAND circuit. [`Parents.Tests` and `Parents.Probes`](Proofs/Transfer/Structural.lean) use patterns of declared values to constrain which gates can feed each other. [`checkpoints`](Proofs/Transfer/Checkpoints.lean) removes distinct sources before applying these tests. [Further bounds](Proofs/Transfer/README.md#what-kind-of-transfer-is-available) can extend recovery to draws with an incorrect report.

**A different measure.** [`Learning.from_credit`](Proofs/Training/Recovery.lean) uses the same `Matches` predicate. Under its input and placement hypotheses, $t$ correct declared blocks of size $c$ with $k$ incoming bits each and at most $u$ remaining actual gates give a decoder for the actual trace using $tc$ gates and $tk+u$ extra bits. Those extra bits may vary with each draw. Using this as a communication bound would require showing how to produce them.

#### From the actual computation to security

A task may admit several correct answers. Let $Q(x,g(w))$ mean that the target function’s output solves the task on $x$. For an exact task, $Q$ requires equality with the prescribed answer. The output can remain private. [`Task.Hard`](Definitions/Task.lean) assumes every circuit within the comparison budget solves it with probability at most $\delta$.

1. **Fixed circuit.** Hold any additional visible randomness fixed. Its law must be the same at every $w$. Let $E$ contain the draws on which the required agreement holds. If $\Pr[E]\le p_0$, this already bounds joint success on $E$. Otherwise the transfer gives a strategy within budget agreeing with $g$ on $E$, so joint success there is at most $\delta$. Average over the visible randomness. If acceptance outside agreement has probability at most $\varepsilon$, [`Correspondence.by_size`](Proofs/Transfer/Joint.lean) gives
   $$\Pr[\langle P,V\rangle=1\land Q(x,g(w))]\le\varepsilon+\max(p_0,\delta).$$
2. **Dynamic program.** Group the draws in $E$ by realized circuit. The input layout is fixed and the output positions can depend on the circuit. Apply **the same transfer proof** to each group under the original draw distribution. For at most $N$ circuits, [`Dataflow.across`](Proofs/Transfer/Dataflow.lean) bounds joint success on $E$ by $N\max(p_0,\delta)$. [`Dataflow.by_unrolling`](Proofs/Transfer/Dataflow.lean) uses $N\le 2^s$ for at most $s$ binary decisions and adds $\varepsilon$ once. [One branch can double success](Proofs/Examples/Transfer/Choice.lean).

The [fixed](Proofs/Examples/Transfer/OuterExample.lean) and [dynamic](Proofs/Examples/Transfer/DynamicHash.lean) outer-product examples both use `outer_transfer`. Lean counts finite draws with multiplicity and cross-multiplies. Probabilities require nonempty experiments and positive denominators. Refusals stay in the denominator. To bound success even on refused runs, [add the refusal rate](Proofs/Training/Joint.lean).

**Conditional task hardness.** [`Correspondence.conditional`](Proofs/Transfer/Bound.lean) can use a bound on task success for circuits given $(\mathrm{inputs},f)$ directly. [`DistributionalComm.conditional`](Proofs/Transfer/Bound.lean) derives it from a communication bound. When $f$ depends only on independent randomness, [`Size.standalone`](Proofs/Transfer/LimitedReuse.lean) can instead eliminate those extra inputs by choosing one draw and supplying its values as constants.

**Sampling.** Suppose the prover fixes its claimed values before inspection. They may disagree with $f(w)$ at different positions on different draws. If at least $\ell$ of $N$ positions are correct outside an accepted error of probability $\varepsilon$, and the transfer works for every fixed set of $k\le\ell$ positions, [double counting](Proofs/Transfer/Sampling.lean) gives

$$
\Pr[\langle P,V\rangle=1 \land Q(x,g(w))] \le \varepsilon +
\frac{\binom{N}{k}}{\binom{\ell}{k}}\max(p_0,\delta).
$$

**Sampling with dynamic wiring.** If at most $2^d$ wirings occur per subset and inspection, multiply the second term by $2^d$. The prover must fix the same claimed values before inspection. The verifier error $\varepsilon$ still enters once. [The sampled XOR theorem](Proofs/Examples/Transfer/SampledXor.lean) uses [the same argument](Proofs/Transfer/Choices.lean) as the dynamic program above. A fixed circuit takes $d=0$. [Local tests](Proofs/Transfer/README.md#when-the-incorrect-positions-change) can avoid the multiplier by locating enough reliable wires in one fixed circuit.

**Comparison with calibration.** [`hard_iff_profile`](Proofs/Transfer/Profile.lean) identifies the calibration bound with `Task.Hard` for a [fixed program](#from-forced-work-to-an-input-bound). To use the bound on arbitrary static circuits one must also justify their representation and cost in that evaluator. [`Task.of_comparison` and `Task.of_enforcement`](Proofs/Task.lean) can avoid reconstructing private outputs.

#### Examples and limits

The [property graph](Proofs/Transfer/README.md#which-proofs-compose) separates transfer theorems from the task bounds they feed. Three examples show why this matters.

1. **Checking every intermediate value.** [Ideal checks](Proofs/Transfer/README.md#what-does-hashing-every-value-buy) can give agreement with the declared trace and zero loss in the split. A known constant trace can still be supplied by literals. The randomness protecting the check and the variation making the computation hard play separate roles.
2. **Checking only final values.** [Implication and AND](Proofs/Transfer/README.md#same-inputs-and-budget-different-functions) at the same two NANDs per bit give different answers. One prover solving $m$ implications also solves a private task with joint probability $1/4$. For AND the joint probability is at most $243/m$ for any fixed circuit. [NAND chains](Proofs/Transfer/README.md#same-circuit-different-input-distributions) show the dependence on the challenge distribution.
3. **Checking a sample.** For [masked binary matrices](Proofs/Transfer/README.md#including-the-cost-of-recovering-the-useful-product), agreement often enough on sufficiently many cells forces over 95% of the reference budget, including recovery of the unmasked product. With 15% more gates, [obtaining every unmasked scalar NAND](Proofs/Transfer/README.md#when-both-tasks-use-exactly-the-same-input) while passing still has probability at most $2^{-63}$. At 20% more both fit perfectly. [Choosing the wiring after inspection](Proofs/Transfer/README.md#what-if-the-inspection-is-known-when-wiring-the-circuit) and answering only the queries changes the conclusion.

The examples use finite Boolean circuits. Applying them to a deployed construction requires evidence for the claimed wires, a budget for the implementation and a bound on the specific private task.

### What else can a prover do while answering the verifier?

Forcing an expensive answer helps when that answer is **computationally expensive but informationally simple**. A price alone cannot distinguish a check that occupies a learner from one that gives it the weights it wanted.

**A fixed receiver.** Use the [same declared function $f$ and target function $g$](#functions-of-one-draw). Allow $c$ one-bit gates and $k$ incoming bits. The sender can know the entire run. Suppose $s$ coordinates of $f$ are pairwise distinct as functions on $E$ and none equals an available input wire on $E$.

[Subtraction](Proofs/Complexity/Subtract.lean) then gives

$$
\mathrm{inputs}\xrightarrow{c,k} (f,g)
\quad\Longrightarrow\quad
(\mathrm{inputs},f)\xrightarrow{u,b} (f,g),\qquad
u\le c,\quad b\le k,\quad u+b+s\le c+k.
$$

Each selected bit of $f$ occupies a different gate or incoming wire. Supply the report directly, redirect every use and keep the other results. This works even when the prover shares all intermediate work. If $(\mathrm{inputs},f)$ takes at most $M$ joint values, then $(f,g)$ takes at most $M\,2^{\min(k,c+k-s)}$ values. **The quantity $M$ matters.** A required bit can occupy a wire and still tell the receiver exactly what it wants to learn.

**An equal-cost comparison.** [Lean checks](Proofs/Examples/Forced.lean) a [prediction task](Proofs/Training/Prediction.lean) with two independent uniform $n$-bit label vectors $a,b$. The receiver starts with $a$ and the constants. Test the learned predictor on all binary queries $q$ against the parity of $(a\oplus b)\land q$. Error strictly below one quarter identifies $a\oplus b$. Allow arbitrary postprocessing of the receiver's results and $a$.

Both demands below have exact minimum $c+k=n$ for perfect correctness. At that budget the receiver can learn perfectly on its own by importing $n$ bits.

| Required answer | Probability of both answering correctly and learning |
|---|---|
| $a\oplus b$ | One is achievable. Import the answer and use it for prediction. |
| Bitwise complement of $a$ | At most $2^{-n}$ when the receiver answers correctly on more than half the draws. At most $2^{-\lceil n/2\rceil}$ with arbitrary refusals. |

Why the difference? Over a majority of draws, all $n$ complements are distinct and new, yet the answer adds no information given $a$. Over fewer draws, some complements could already be input wires. With two bits the receiver can swap them, passing exactly when they differ, and use both imports for learning. This attains the second bound. More generally, if $p$ is the probability of answering correctly and $p_{\mathrm{both}}$ the probability of doing both, [`learning`](Proofs/Examples/Forced.lean) proves $p\,p_{\mathrm{both}}\le 2^{c+k-2n}$.

**When the wiring changes.** Suppose at most $L$ choices of circuit, output positions and prediction rule can occur on accepted runs with correct answers. Let $\delta$ bound the fraction of draws accepted with incorrect answers or outside the receiver model. [`Forced.sound`](Proofs/Examples/Forced.lean) counts each choice over the original draws, even if selected using the data. With $c+k=n$,

$$
\Pr[\text{accept and learn}]\le\delta + L\,2^{-\lceil n/2\rceil}.
$$

Each choice must fix the whole receiver and readout for its subset. If $L$ is too large, the bound is vacuous. The choice can depend arbitrarily on the training labels.

**Scope.** The theorem charges one unit per new distinct bit. It gives no credit for the full cost of producing a short digest or a matrix product. Applying it to an accelerator requires a model relating gate and import budgets to physical limits.

### From forced work to an input bound

Suppose a prover must solve $R$ and also wants to solve $Q$. Each task can inspect a different part of the same answer $y$. The answer can include a private result. Fix the tasks, input rule and program $F$ before sampling. Count successes on the original draws, including refusals in the denominator.

**The direct argument.** Fix a prover whose actual computations belong to $\mathcal H$ on every draw.

1. **Accounting.** At most $\delta$ draws accept outside $\mathcal E$. This is the form of [period_sound](Proofs/Period.lean).
2. **Representation.** Find one choice of advice for [communicating copies of $F$](Definitions/README.md#input-complexity-of-a-task). On every draw where the verifier accepts, the computation belongs to $\mathcal E$ and the prover solves $Q$, the copies must solve **both** $R$ and $Q$ within the same four limits. They may use different intermediate values and wiring.
3. **Joint hardness.** Those limits are outside the profile of $R \land Q$ for $\eta+1$ successes.

Then at most $\delta+\eta$ draws accept and solve $Q$. Otherwise the representation in step 2 would witness the very profile membership that step 3 rules out. [Lean proves this implication](Proofs/InputComplexity.lean) in `profile.excludes`.

**The open step is representation.** A feasible computation need not come with a cheap way to simulate it using copies of a particular $F$. Charge the simulation, including any additional code, input placement and deliveries. A cheap implementation of $R$ alone cannot discharge this obligation. This result bounds joint success across draws. It does not establish pointwise exclusion of a prohibited computation from $\mathcal E$.

**When costs vary.** $\mathcal H$ is a set of computations. If it implies a tradeoff instead of one common budget, test the tradeoff on each draw before counting successes. In [varying_costs](Proofs/Examples/InputComplexity.lean), one strategy spends $(6,2,6,2)$ on one draw and $(5,3,5,3)$ on the other. It succeeds twice under the union of the two budgets. Neither budget alone allows two successes. Use `joint_of_sound` with the per-draw constraint in this case.

**One way to establish joint hardness.** [`input_bound_of_joint` and `excludes`](Proofs/InputComplexity.lean) use three additional hypotheses.

1. The copies reproduce the selected results on accepted draws inside $\mathcal E$. There $R$ holds, local work is at most $c_{\mathrm{loc}}$, and total work plus the initial input bits is at most $T$.
2. With this local work limit, every fixed choice of advice solves $R$ using fewer than $L$ NANDs and tests on at most $\epsilon$ draws.
3. With the same local limit and $k_{\mathrm{tot}}\le T-L$, every fixed choice of advice solves $Q$ on at most $\eta$ draws.

Every internal input bit has a distinct emitted bit at its sender. Thus

$$
\text{NANDs and tests} + k_{\mathrm{tot}} + |y| \le T.
$$

After discarding at most $\delta+\epsilon$ draws, each remaining joint success costs at most $T-L$ input bits. Hypothesis 3 gives the bound **$\delta+\epsilon+\eta$**. Subtracting emissions as well would charge deliveries twice. A bound on NANDs and tests alone supplies no delivery budget.

[Examples](Proofs/Examples/InputComplexity.lean) show the difference. Two copies negate one visible bit and guess a hidden bit. With $T=17$ and $L=3$, the theorem allows 14 input bits. The exact minimum for two successes on four draws is four bits. Separately, two strategies return the same answer at the minimum total cost of nine. One reads one bit and the other reads four.

### How do copies communicate?

Each copy runs $F$ on its inputs. It emits an answer fragment and a sequence of addressed messages. A sender at position $i$ reaches $j>i$ by emitting the offset $j-i-1$ and a payload. The [address costs](Proofs/InputComplexity/Delivery.lean) $2\lfloor\log_2(j-i)\rfloor+1$ emitted bits. The payload counts as input at the destination. Copies can [compute destinations](Proofs/Examples/InputComplexity.lean) or receive them through paid inputs. The delivery rule fixes the order, including repeated sends to one destination.

**Can the data come before the query?** In the [lookup example](Proofs/Examples/Lookup.lean), a query selects one table bit with a one-hot mask, or selects no bit and asks for the supplied default. Each bit has its own port. The two layouts differ by a fixed permutation.

* **Default first, then alternating data and mask bits.** Pass the current answer to the next copy, replacing it whenever the mask selects a bit. One program works for every table size $n$ within $(10,7,20n+13,13n+8)$.
* **All data first, then mask and default.** For a 512-bit table, each data copy receives the same 19-bit encoding of offset 511 in its advice. It reads 29 bits including the nine-bit advice length and the data bit. It sends its bit 512 positions ahead to the corresponding mask copy. The mask copies pass along whether a bit was selected and its value. The default copy emits the answer. Every copy uses at most 27 work units and reads at most 29 bits.

Both bounds hold on every draw. The [proofs](Proofs/Examples/Lookup.lean) give one fixed advice vector per size and layout. They establish upper bounds for these programs. Using these bounds for the actual prover still requires justifying the input layout, the order in which challenges become available and the cost of expressing both tasks through $F$.

## Protocol guarantees

Registration, policy and SPOT constrain the declaration. Resource accounting connects selected facts about that declaration to the actual computation.

### 1. Registration

**Which values were fixed at setup?** The [registration relation](Definitions/Protocols/Registration.lean) fixes entry identifiers and values $\theta$ across all continuations of the same setup. A declaration may change which gates refer to them. For every reference,

$$
\mathrm{ref}(\hat g)=i\quad\Longrightarrow\quad\hat\tau(\hat g)=\theta(i).
$$

[Two references to one entry agree](Proofs/Protocols/Registration.lean), even when their gate numbers differ. A reference may name a computed output. Correctness of its producing equation still requires a proof. A construction must bind the references to the setup record and account for any [choices encoded by advice](Proofs/Accounting/Declared.lean).

### 2. Policy

**What fits in an inference block?** The [inference policy](Definitions/Protocols/Policy.lean) assigns the computed gates of $\hat C$ to $n$ inference blocks. Each contains at most $c$ operations and reads at most $k$ distinct external sources after exempting registered primary inputs. A computed source from another block still counts, even if registered.

[Lean proves these limits](Proofs/Protocols/Policy.lean) for the declaration given registration consistency. Transferring them to $C$ or a circuit reproducing its results requires another argument.

### 3. SPOT

**Does each sampled block compute its claimed outputs from its claimed inputs?** Fix a partition of the declared circuit $\hat C$. For block $S$, let $x_S$ and $y_S$ be the values of its [inputs and outputs](../verity/circuits/Description.lean) in $\hat\tau$. Write $\hat C_S$ for the subcircuit on $S$. An input is a primary input in $S$ or a value read from outside $S$. An output is a value in $S$ used outside it or returned by the circuit. A shared wire has one value.

A block is [locally correct](../verity/circuits/Subcircuit.lean) when both tuples are fully specified and

$$
\hat C_S(x_S) = y_S.
$$

Only these two tuples enter the test. The [block theorem](../verity/circuits/Subcircuit.lean) shows that this equation is equivalent to satisfying the block's gate equations with those inputs and outputs. One assignment works for all locally correct blocks of a partition. [Overlapping blocks](Proofs/Examples/SPOT.lean) can disagree on a value internal to one of them.

**The proof for one block.** With commitments $c_x,c_y$ to those tuples, the public outputs of the [composed circuit](../verity/circuits/Composition.lean) must satisfy

$$
(c_x,c_y) = (\mathrm{Commit}(x_S,r_x),\mathrm{Commit}(\hat C_S(x_S),r_y)).
$$

[The base relation](Properties/SPOT.lean) asks whether such values exist. A construction can implement it by compiling commitment checks into the circuit or by verifying openings separately. The SPOT soundness proof needs existence and binding. Extracting the values would require a separate knowledge argument.

**Two stages.** The prover commits to the inputs and outputs of the stage-one blocks. The first challenge selects some of those blocks. The prover commits to the additional inputs and outputs needed by their stage-two blocks, reusing the earlier commitments on shared wires. The second challenge selects stage-two blocks for proof.

The [partition](../verity/circuits/Partition.lean) assigns each gate in scope to one parent and one child within it. The children are disjoint and their union is the parent. [Lean proves](Proofs/Protocols/SPOT.lean) that the parent is locally correct exactly when the additional values can be chosen to make every child locally correct. An incorrect parent forces at least one incorrect child even if the prover chooses the new values after the first challenge. A missing parent value must stay missing or cause rejection.

**What does the verifier need from sampling?** Fix the declaration, partition, sampling design and stage-one inputs and outputs before issuing the first challenge. Let $M$ be the set of incorrect stage-one blocks. The application supplies a predicate $P(M)$ on such sets. For instance, compute accounting asks whether too few candidate bits still have locally correct prerequisites.

A [sampling design](../verity/protocols/proof/Sampling.lean) first selects a list of parents $s_1(a)$, then a single ordered list $s_2(a,r)$ of pairs $(b,j)$ with $b\in s_1(a)$ and $j$ a child of $b$. It may also refuse. The second choice can allocate a fixed number of checks across all the chosen parents.

The [coverage condition](Definitions/Protocols/SPOT.lean) uses the **same** $s_2$ as the protocol. In the finite experiment $a$ and $r$ are independent uniform entries of two lists. Repeated entries give weight. These lists specify the probabilities in the theorem. A sampler can compute its selections directly from bits.

For each selected parent $b$, let $M_b(a)$ be the set of its incorrect children. These sets can depend on $a$ and must be fixed before $r$. Each selected $b\in M$ must have $M_b(a)\ne\varnothing$. Coverage at error $\epsilon$ requires that for every $M$ satisfying $P(M)$ and every such choice of the incorrect children,

$$
\Pr_{a,r}\!\left[s_2(a,r)\text{ succeeds and }\forall (b,j)\in s_2(a,r),\ j\notin M_b(a)\right]\le\epsilon.
$$

A successful empty sample contributes its entire probability to this event. A refusal contributes zero and still counts in the denominator. Repeating a child gives two statements and one opportunity to detect its error.

**What can incorrect blocks change?** Fix $\hat C$, its partition and a family $\mathcal A$ of allowed sets of incorrect blocks. Let $O_M=\bigcup_{S\in M}\mathrm{out}(S)$, counting a gate once even if several blocks read it. [Two bounds](Proofs/Accounting/Declared.lean) use the same $O_M$.

1. **Infiltration.** For a fixed $M$, treat $O_M$ as inputs. The inputs of $S\setminus O_M$ lie in $\mathrm{in}(S)\cup(S\cap O_M)$, giving at most $|S\cap O_M|$ extra bits. Maximize this width over the allowed sets $M$ to bound infiltration. The bound alone says nothing about the cost of specifying the positions to $F$.
2. **Exfiltration.** Fix the primary inputs. If $M$ ranges over $\mathcal A$, at most $\sum_{M\in\mathcal A}2^{|O_M|}$ declared output tuples are possible. Take the base-two logarithm for a bound in bits. The choice of $M$ can convey information. [Two one-bit blocks](Proofs/Examples/SPOT.lean) can give three outputs, 00, 10 and 01, even when only one block may be incorrect.

For either bound, use $M\notin\mathcal A$ as the condition on masks and justify coverage for the chosen design. The output bound assumes a full partition and specified outputs. It does not limit what the honest outputs reveal about varying inputs. Applying it to an observer requires linking the entire observation to these outputs. For network traffic this includes any visible routes, lengths and timing.

**Why use the joint sample?** Suppose both parents are incorrect, each with two children. Choose a parent uniformly and check both its children. One must be incorrect. Now choose a child index uniformly and check that index in both parents. If only child zero is incorrect in both, choosing index one overlooks both errors. [Lean proves](Proofs/Examples/SPOT.lean) that every child has probability $1/2$ under both rules, yet only the first gives zero error for this condition.

#### What follows from acceptance?

Fix a declaration with $P(M)$ true and fix the prover's tape. Suppose the design has coverage error $\epsilon$. For each sample, assume [`BaseSound`](Proofs/Protocols/SPOTSoundness.lean). For every fixed false request, the probability of reaching and accepting it is at most $\epsilon_{\mathrm{base}}$ over the base verifier's fresh coins. This includes any effects of earlier requests. Then [`Coverage.sound`](Proofs/Protocols/SPOTSoundness.lean) proves, in finite counts,

$$
\Pr[\text{SPOT accepts}] \le \epsilon + (1-\epsilon)\epsilon_{\mathrm{base}}.
$$

**Why only one base error?** After the second challenge, all requests are fixed. On any sample containing a false request, pick one before the base verifier draws its coins. Acceptance requires that request to pass. A failed selection or encoding cannot pass. Coverage bounds the probability of a successful sample containing only true requests by $\epsilon$. We allow the prover to pass every such sample. This argument needs no independence between the individual proofs.

Three facts connect the formula to the verifier.

1. [`spot_calls`](Proofs/Protocols/SPOTExecution.lean) follows the verifier through the transcript. Each active request consumes its own consecutive messages and must return one. Unused slots consume nothing. The prover can send arbitrary replies.
2. [`claims_iff`](Proofs/Protocols/SPOTSoundness.lean) gives one meaning to both modes. Separate proofs must establish every statement. A single batched proof must establish their conjunction. Fixed-width packing preserves the complete ordered list, including repeated entries.
3. [`Names.correct`](Proofs/Protocols/SPOTSoundness.lean) ties each statement to the selected child and the commitments to its inputs and outputs. Binding gives at most one value per commitment. The commitments on the parent's inputs and outputs must be reused. [An example](Proofs/Examples/SPOT.lean) shows why gate membership alone is insufficient. A query can name the right XOR gate yet omit the result consumed by the next gate.

[The tight example](Proofs/Examples/SPOT.lean) puts two XORs in one parent. One result is incorrect. Of the four possible second challenges, one checks that result and three check the other. The compute builder certifies $\epsilon=3/4$. The test argument has $\epsilon_{\mathrm{base}}=0$. Lean proves that at most three of the four runs can accept, then checks that the normalized verifier accepts exactly three.

**From one declaration to a period.** Fix everything available before the first challenge, including the declaration and prover tape. The intermediate reply may depend on the first challenge. The base proofs may depend on both. Count all fresh choices, including aborts and refusals.

Now let the prefix vary. [`Normalize.period_bound`](Proofs/Protocols/Normalize.lean) lifts a uniform bound for every policy-approved prefix satisfying $P(M)$ to the probability that the period accepts such a declaration. If at most $L$ of $N$ fresh choices accept for each such prefix, at most $HL$ of the $HN$ runs accept such a declaration across $H$ prefixes. No independence between sibling checks is required.

The construction must identify the declaration and active messages in the real run with those of the experiment, including the timing of the prover's choices. [`Tight.period_upper`](Proofs/Examples/SPOT.lean) applies the result at $L=3$ and $N=4$ under that explicit premise. Connecting local correctness to work in $C$ requires a separate resource argument.

#### Sampling without replacement

Suppose the selected parents have $N$ children between them. If $m$ of these parents are incorrect, at least $m$ children are incorrect. For a uniform sample of $k$ children without replacement, the probability of checking only correct children is at most

$$
\frac{\binom{N-m}{k}}{\binom{N}{k}}.
$$

[`Coverage.withoutReplacement`](Proofs/Protocols/Subset.lean) averages this bound over the first challenge. For each first challenge, every $k$-subset must have the same number of second challenges that select it. Refusals remain in the denominator. The prover may choose different incorrect children after each first challenge.
For the [Flock example](../evidence/README.md), omit one of 16 parents uniformly, then check 16 of the remaining 30 children. With four incorrect parents, the omitted parent is incorrect with probability $4/16$. This leaves at least three incorrect children. Otherwise at least four remain. [Lean proves](Proofs/Examples/SPOT.lean) the same upper bound for every larger number of incorrect parents.

$$
\epsilon =
\frac{4\binom{27}{16}+12\binom{26}{16}}{16\binom{30}{16}}
= \frac{13}{261}.
$$

The [byte sampler](../evidence/Constructions/Subset.lean) still needs a proof of equal weight.

#### From challenges to statements

For [finite tables](../verity/protocols/proof/Sampling.lean) of lengths $2^m$ and $2^n$, [`decode_pairs`](Proofs/Protocols/SPOT.lean) proves that decoding the $m+n$ raw bits over all possible choices gives exactly the pairs counted by coverage, including multiplicities.

[`Coverage.sound`](Proofs/Protocols/SPOTSoundness.lean) counts those raw pairs directly. Two bit strings can select the same child while producing different prover messages. The theorem allows different base transcripts and counts both strings. If different first challenges can fix different child commitments, keep those challenges distinct in the design. Each decoded first choice must fix the commitments used for all its second choices.

[`computeWithSpot`](../verity/protocols/accounting/compute/Compute.lean) builds both checks from one table. [`coverage_with_spot`](Proofs/Accounting/Compute/Sampling.lean) gives coverage, the two challenge widths and the capacity guarantee. [`Table.fits_statements`](Proofs/Protocols/SPOT.lean) proves that every successfully encoded sample fits, including repeated children. The verifier and the base soundness premise use the same [`spotRequests`](../verity/protocols/proof/SPOT.lean). The construction still owes a valid statement decoder, binding and the base error bound.

The [weighted example](../evidence/Examples/Rounds/Batch.lean) fixes one incorrect child. Selecting it on one of four second challenges leaves six of eight positive pairs. Selecting it on three leaves two. Both counts equal the bound derived from the same table.

#### Private sampling designs

The verifier can sample two public random strings without knowing how many blocks there are. The prover must show that **the same design** meets the public coverage target and selects the blocks actually proved. The [grouped family](#compute-accounting-with-spot) gives one way to prove coverage once for every valid private choice.

1. **Before $a$**, the first message $d$ must bind the private data $x$ used here. These include the circuit, partition, stage-one inputs and outputs, and rule for interpreting both challenges. In compute accounting they also include the nominated positions and their prerequisites. Together they fix $M(x)$ and the predicate on these sets.
2. **After $a$ and before $r$**, a second message binds the additional inputs and outputs for the selected parents. They may depend on $a$.
3. **After $r$**, the proof must establish eligibility of $x$ and local correctness for the [children selected](Definitions/Protocols/SPOT.lean) by $(a,r)$ under that rule. An opening can be learned at this point if its value was already fixed at the required time.

Eligibility requires coverage under the verifier's distribution of **raw challenges**, including their multiplicities. Let $G(d)$ mean that $d$ has an eligible opening $x$ for which $M(x)$ is harmless. For each fixed first message, [`private_sampling`](Proofs/Protocols/SPOT.lean) gives

$$
\Pr[b=1\ \land\ \neg G(d)]\le\epsilon+\Pr[\text{exception}].
$$

The proof assumes unique [openings](Definitions/Protocols/Commitment.lean) for the evidence used outside the exceptional event. A concrete protocol must justify that assumption across challenges and bound the probability of failures of binding, extraction or the checks. This theorem concerns soundness. [Simulating the verifier's observations](../evidence/README.md#private-declarations) is a separate obligation.

**What can still change?** After seeing $a$, the prover can choose a permutation of the second challenges that preserves their probabilities. [`Coverage.permute_second`](Proofs/Protocols/Sampling.lean) proves this for a single permutation applied to the entire selection. Choosing the permutation after seeing $r$ can defeat coverage.

### 4. Compute accounting and transfer

**Which declared values occur in the actual computation?** Let $Z$ be an ordered tuple of bits in the prover's computation and $\hat Z$ the corresponding declared bits. For example, a Pearl+ argument might identify particular inputs of an actual hash query. The construction must specify the positions, the query and its deadline. A matching digest alone leaves that identification open.

* **Materialization.** On this run, the [designated sources](Definitions/Correspondence.lean) carry the required bits.
* **Functional correspondence.** On a family $\Omega$ of inputs, a [fixed source](Proofs/Correspondence.lean) for position $i$ means $\exists g_i,\ \forall x\in\Omega,\ \tau_x(g_i)=Z_i(x)$. A source selected separately on each run gives a weaker claim.
* **Joint complexity.** How much of the actual computation can we reconstruct if we are given $Z$? Reused values and raw inputs can make the answer very different from a count of positions. The [work argument](Proofs/WORK.md) separates this question from the cost of producing $Z$ itself.

#### Compute accounting with SPOT

**What the verifier requires.** The parent fixes one declaration, commitments to shared values and $n$ candidate bits. For each position $i$, let $D(i)$ list the stage-one blocks whose local correctness the argument requires. The verifier must establish this correspondence directly or via a proof. If $M$ is the set of incorrect stage-one blocks, the surviving positions are

$$
J(M)=\{i\mid D(i)\cap M=\varnothing\}.
$$

The [batch filter](../verity/protocols/accounting/compute/Batch.lean) implements this rule on a list, preserving order and multiplicity. The verifier need not learn $M$. A shared prerequisite can affect many positions. Several incorrect prerequisites of one position remove it only once.

**Which masks does coverage address?** The [public threshold](../verity/protocols/accounting/compute/Compute.lean) specifies a minimum $m$ and a sampling error limit $\epsilon$. Here $P(M)$ holds exactly when $|J(M)|<m$.

**A restricted family for private declarations.** Fix $n$ distinct position labels, $g\ge 1$ groups, $1\le m\le n$ and $\epsilon$ publicly. The prover can choose a different partition for each declaration. In each stage-one block, assign **every** stage-two block to one of the $g$ groups. Group sizes may vary, and a group may be empty. The [constructor](../verity/protocols/accounting/compute/Compute.lean) takes a total function from children to group indices.

1. The verifier samples a uniform position $i$. Select all the stage-one blocks in $D(i)$.
2. Once their additional inputs and outputs are fixed, the verifier samples an independent uniform group $r$. In every selected block, check **all** children assigned to $r$.

A lost position has an incorrect prerequisite. Whatever the intermediate reply, at least one of its children must be incorrect. Its group rules out at least one pair $(i,r)$. Different lost positions rule out distinct pairs even when they share the same prerequisite. A declaration below the threshold loses at least $n-m+1$ positions, so [`Batch.grouped_coverage`](Proofs/Accounting/Compute/Sampling.lean) reduces the sampling test for the entire family to

$$
ng-(n-m+1)\le\lfloor\epsilon ng\rfloor.
$$

The verifier can [check this inequality](../verity/protocols/accounting/compute/Compute.lean) once, before any private input. It needs only $n,m,g$ and $\epsilon$. With $n=4$, $m=3$ and $g=4$, at most 14 of 16 pairs can give a positive verdict on a declaration below the threshold if the selected checks are exact. Doubling $g$ gives the weaker bound $30/32$. More groups can shrink each proof while increasing the probability that an incorrect child goes unchecked.

**What must still be verified for each declaration?** The private proof must connect the public labels to the intended distinct positions, establish their required blocks, and justify the partition and the consistency of shared inputs and outputs. It must use the same fixed group assignment to prove the entire selection for the verifier's actual challenges. If the schedule reserves a fixed number of proof slots, the selected blocks must fit. Truncating a group invalidates the bound. The [ideal checker](../evidence/README.md#private-declarations) illustrates these obligations for four chains.

**Other sampling designs.** Keep the first position uniform and allow each child to appear under multiple second challenges. Let $q_i$ be the smallest number of second challenges that select any one child of any prerequisite of position $i$, out of $g$ equally likely challenges. Selecting a child twice on one challenge counts once. If position $i$ is lost, [at least $q_i$ pairs detect an incorrect child](Proofs/Protocols/Sampling.lean). Sort the counts $q_{(1)}\le\cdots\le q_{(n)}$. A [sufficient test](Proofs/Accounting/Compute/Sampling.lean) is

$$
ng-\sum_{j=1}^{n-m+1} q_{(j)} \le \lfloor \epsilon ng\rfloor.
$$

The sum counts detections for the positions hardest to check. The grouped family guarantees one detection per lost position without sorting or revealing the private layout.

**How tight is this test?** Suppose four positions all require the same block, with one child, and three positions must survive. The formula allows two of four samples to go undetected. In fact either all four positions survive or all four are lost. Every sample checks the same child, so the sampling error is zero. [Other designs](../evidence/README.md#one-schedule-for-different-declarations) can establish coverage directly when the sufficient test is too conservative.

**Transfer to the actual circuit.** Fix one unrolled Boolean circuit $C$ across $\Omega$. Let $X$ supply its raw inputs and $\tau$ its entire evaluated trace. In Lean, [`Replay.available`](Proofs/Accounting/Compute/Conditional.lean) pads unused input slots with zero. The tuple $Z$ is part of the security analysis. No extra message is sent. Two premises remain.

1. **Agreement.** For every $i\in J(M)$, $\hat Z_i(x)=Z_i(x)$ for every $x\in\Omega$.
2. **Cost with all values supplied.** One circuit recovers the trace throughout $\Omega$ with $(X,Z)\xrightarrow{c,0}\tau$.

Then the [accounting theorem](Proofs/Accounting/Compute/Sampling.lean) gives

$$
(X,\hat Z_{J(M)})\xrightarrow{c+n-m,\,0}\tau
$$

except with bounded error. Specifically, the probability of $b=1$ together with failure of this arrow is at most $\epsilon$ plus the sampling and agreement errors. No independence between these errors is needed. For a target of $u$ gates it suffices to choose $m$ so that $c+(n-m)\le u$.

**Where to follow the proof.** [`Compute.coverage_of_build`](Proofs/Accounting/Compute/Sampling.lean) derives coverage from a successful construction of the compute check. [`Coverage.two_stage`](Proofs/Protocols/SPOT.lean) applies it to the partition and the local correctness guarantee of the sampled proofs. [`Compute.trace_recovery`](Proofs/Accounting/Compute/Recovery.lean) takes the resulting sampling inequality and the two premises above. [`trace_recovery_of_matches`](Proofs/Accounting/Compute/Recovery.lean) instead uses fixed computed sources and distinctness on the same input family. Neither transfer requires a particular sampler.

[Pearl+](../constructions/PearlPlus/Accounting.lean) supplies the sampling inequality directly for a fixed first challenge. A tile survives if the same prover can open it within the bound on some listed second challenge. The counted event requires acceptance **and** zero over-bound draws. Identifying actual wires still needs a separate argument.

**One public budget for private declarations.** The grouped family fixes $n$ publicly. The general theorem also permits the number of positions $n$ and the cost $c$ to depend on the private opening, provided coverage holds for the same public challenge distribution. [`Compute.trace_recovery_of_opening`](Proofs/Accounting/Compute/Recovery.lean) requires $c(x)+\max(0,n(x)-m)\le u$ for every eligible opening of $d$. With the SPOT bound above and the agreement and recovery premises for that same opening, the conclusion uses the public budget $u$. Binding lets us charge the sampling error once, regardless of how many declarations the prover could have chosen. The surviving values supplied to the reconstruction circuit still depend on $x$.

**Why one gate per lost bit?** Each distinct function in the full trace must appear on an available wire or at a computed gate. Conversely, evaluating the earliest producer of each missing function suffices. Removing one bit can leave at most one more function to compute. [Lean proves](Proofs/Complexity/Trace.lean) this for the full trace with all raw inputs available. A single output bit alone may take many gates to compute.

**What can we count directly?** In a [four-salt example](Proofs/WORK.md#one-tile-across-four-salts), five bits of one checked product require five distinct computed gates under explicit restrictions on inputs and wiring. This lower bound counts gates in the actual circuit. The second premise above still needs an upper bound on the cost of recovering the whole trace.

**Where the argument can fail.** A different unrolling is allowed for each sample pair. Within each comparison, the circuit and surviving positions have to work across the same $\Omega$. [A counterexample](Proofs/Examples/Moving.lean) has one matching position for each private input, yet no position matches across both. The bound also needs an independent justification of $c$, including all work that lies outside the tuple. The [Pearl+ proof](Proofs/WORK.md#from-the-run-commitment-to-actual-inputs) traces requested words back to earlier hash inputs or identifies a later hash that matched a fixed target. Timing, the probability of that event, attribution to $C$ and joint cost remain open.

### 5. PoUS

**How much data did the prover have to keep locally before the challenge?** In [proof of useful space](Definitions/Protocols/PoUS.lean), the [memory attester](../verity/protocols/accounting/memory/PoUS.lean) sends the prover an unpredictable address. The prover responds with the word at that address. The attester checks each response against the registered data and its deadline, then reports one bit to the verifier indicating whether every read passed.

**Why time the response?** If the prover can [fetch the requested word from elsewhere](Proofs/Examples/Pebbling.lean) after seeing the address, it could start with an empty local store. The [storage bound](Proofs/Accounting/Memory.lean) therefore depends on how much help can reach the prover between the challenge and the deadline.

Consider stores of $n$ words over an alphabet of size $q$. Fix the machine and prediction rule. For each store, vary the fresh address $i$ while holding the earlier history fixed. Suppose a common observation $Y$ and $i$ suffice to predict the word whenever the read succeeds by the deadline. Include in $Y$ all the help needed across the possible addresses.

If $Y$ takes at most $r$ values on stores with at most $e$ incorrect or absent responses, [the number of such stores](Proofs/Accounting/Space.lean) is at most

$$
r(nq+1)^e.
$$

The proof records [up to $e$ corrections](Proofs/Accounting/Storage.lean) to the predicted words. If $Y$ consists solely of prior state and no address can fail, covering all $q^n$ stores requires at least $n\log_2 q$ bits of that state. For one fresh uniform address, the separate [fresh probe bound](Proofs/Accounting/Space.lean) counts successes across all stores and addresses.

**What remains open.** The [reference check](../evidence/Examples/Matrix/Memory.lean) uses supplied timings and fixed addresses. Applying the bound to a deployment requires fresh challenges, a check against the same data named by the declaration, and a [hardware argument](Proofs/HARDWARE.md#storage-and-memory-bandwidth) bounding what can arrive before the measured deadline. The [probe argument](Proofs/Accounting/Probes.lean) accounts for help that can depend on the address.

### 6. PoUB

**How much information must reach the receiver?** In proof of useful bandwidth, the [memory attester](../verity/protocols/accounting/memory/PoUB.lean) releases a seed and times the arrival of the pass receipt. Only then does it send an opening challenge selecting a position. The prover returns the opening. The attester checks the pass and reports one bit to the verifier. The bandwidth argument concerns transfers from seed release through the receipt deadline. Fix the receiving devices and directed link.

* $A$ contains the starting cache and all other inputs to the receiver apart from the measured stream.
* $R$ is the fixed-width sequence of incoming bits on the link.
* $Z$ is the required function of the declared data and seed, due by the receipt deadline.

The [information requirement](Definitions/Protocols/PoUB.lean) first asks for $(A,R)\xrightarrow{\infty,0}Z$. It then requires that for every $k$-bit summary $f$,

$$
(A,f(A,R))\xrightarrow{\infty,0}Z\quad\Longrightarrow\quad k\ge b.
$$

Taking the entire stream as the summary gives $|R|\ge b$. For a fixed circuit, placement and schedule, suppose $Z$ takes at least $2^m$ values and is recoverable from the block's computed values. With $s$ cache bits and $d$ other input bits, [counting observations](Proofs/Accounting/Memory.lean) gives $b=\max(0,m-s-d)$ as a lower bound.

**What changes with a deadline?** The [information bound](Proofs/Protocols/PoUB.lean) holds at every gate budget. It is zero when the cache suffices and cannot exceed the width of $Z$. A deadline can force additional traffic when decompression takes too much work. For a single receiving device with at most $u$ operations per tick and one incoming link carrying at most $v$ bits per tick, [Lean proves](Proofs/Accounting/Tradeoff.lean) that a window of $T$ ticks requires

$$
A\xrightarrow{Tu,Tv}Z.
$$

Ruling out that pair rules out producing $Z$ by the deadline under those limits. Charging for a whole pass requires evidence that the relevant values occurred in the receiving block. Even a [receipt that fixes all those values given the local inputs](Proofs/Examples/Tradeoff.lean) may be much cheaper to produce.

**What remains open.** The [receipt proof](../evidence/Proofs/Accounting/Bandwidth.lean) requires the same receipt to support both possible openings for each store. A single successful opening supplies less evidence. To infer a rate from high-bandwidth memory (HBM) into fast local memory, isolate that link, account for other routes, charge timing and address choices, and establish the elapsed time. Repeating the argument requires a fresh accounting of the cache at each boundary.

### 7. Network

**What crossed a monitored link?** The network attester reports observed traffic. The verifier checks that report against declared traffic. At each tick on one directed link, let $L$ list the source gates of the delivered bits and $\hat L=[\hat g_1,\ldots,\hat g_m]$ the declared references in order. The [network relation](Definitions/Protocols/Network.lean) requires

$$
\tau[L]=\mathrm{encode}(\hat g_1)\Vert\cdots\Vert\mathrm{encode}(\hat g_m).
$$

Read $\tau[L]$ in order, including repeated bits. The encoding uses the common declaration. An empty list requires silence. [The port argument](../evidence/Proofs/Accounting/Network.lean) assumes accurate observation of that direction. Inferring all arrivals at the selected devices requires covering every incoming route. The report also needs a justified clock and a rule relating queued traffic to delivery ticks.

## What counts as training?

Fix the improvement of interest independently of the accounting rule. For instance, require a predictor that reaches a specified loss on held-out text. To show a slowdown, exhibit an unrestricted learner within budget and exclude **every** feasible learner at that budget under the policy. The following arguments have different subjects.

### A task across datasets

Fix what one learner sees, its scoring rule and the required number of successes. [Task input complexity](Definitions/README.md#input-complexity-of-a-task) asks how much input communicating copies of one program $F$ need to succeed that often. The [CPU experiment](../../calibration/learning/README.md#vary-all-four-limits) minimizes total input for fixed limits on local input, local work and total work. With the [joint representation and work bounds](#from-forced-work-to-an-input-bound), a larger required budget excludes frequent joint success.

The [fixed receiver example](#what-else-can-a-prover-do-while-answering-the-verifier) proves a bound directly for arbitrary receiver circuits in its model. It does not require a translation into copies of $F$.

### Local complexity of one trace

Classify a computation by what it achieves on that run. For the same $F,c$ and [actual trace](Definitions/README.md#local-complexity-of-one-trace), two independent premises would suffice.

1. Every feasible enforced computation admits a cover of at most $n$ blocks with at most $k$ input bits apiece. Hence $\Sigma K_F^c(\tau)\le nk$.
2. Every feasible computation reaching the prohibited target has $\Sigma K_F^c(\tau)>nk$.

[Lean derives exclusion](Proofs/LocalComplexity.lean) and [derives the soundness bound](Proofs/Composition.lean). Both premises remain open. The [trace experiment](../../calibration/learning/README.md#local-complexity-of-one-trace) shows why a bound on solving a task alone cannot fix the trace cost. Reordering independent gates preserves the learned predictor and changes the cheapest cover.

### The all-operand conjecture

The [enwik8 study](Definitions/Models/Enwik8.lean) asks one learner to match the held-out perplexity attainable with 10% more equivalent pretraining compute. The [conjecture](Proofs/Training/Conjecture.md#the-all-operand-conjecture) concerns joint recovery of weights, activations and running sums across starts. It requires enough hard operands to account for $G$ gates at a recovery rate of $p/q$ extra bits per source bit. The [packing assumption](Proofs/Training/Conjecture.md#how-much-work-fits-in-one-inference-block) limits reuse to $r$ gates per visible bit, allowing $L$ exceptions.

At most $Q$ imported bits then exclude success if $p(G-L)>qrQ$. [`Study.sound`](Proofs/Training/Enwik8.lean) also assumes a [comparison learner](Proofs/Training/Conjecture.md#which-efficient-learners-does-this-exclude) and soundness for the enforced set. These premises remain open. The [matrix experiments](../../calibration/learning/PROTOCOL.md) test the conjecture. The [calculator](../evidence/enwik8.html) evaluates the conditional inequality.

## Status of the argument

| Question | What Lean checks | What remains open |
|---|---|---|
| What did $P$ compute? | [Unrolling and replay](Proofs/Computation.lean) for a realized program | Faithful initial information, input releases and replay coverage |
| How do claims combine? | [Joint error bound](Proofs/Composition.lean) and [period theorem](Proofs/Period.lean) | Concrete component errors and exclusion for the chosen sets |
| What does padding preserve? | [Online replay on the same declaration](Proofs/Protocols/Normalize.lean) and [soundness with independent coins](Proofs/Protocols/Padding.lean) | [Simulation cost](#the-cost-of-padding) in the chosen prover model, honest input availability and observable aborts |
| Can the sampling design stay private? | [Coverage for every group assignment](Proofs/Accounting/Compute/Sampling.lean) and [an ideal checker for four chains](../evidence/README.md#private-declarations) | Binding, proving the private selection and simulating the resulting verifier view for the real construction |
| What do memory checks imply? | [Space and traffic bounds](Proofs/Accounting/Memory.lean) and a [timed receipt example](../evidence/Proofs/Accounting/Consequences.lean) under explicit observation and hardware assumptions | Evidence that the attester establishes [timely reads](Definitions/Protocols/PoUS.lean), receipt timing and the limits on outside help |
| What does the required answer reveal? | [Subtraction and the learning example](#what-else-can-a-prover-do-while-answering-the-verifier) for a fixed receiver | Joint credit beyond distinct bits and a physical cost model |
| Can an accepted prover solve a private task? | [Several proofs of a joint bound](#properties-and-transfer-theorems), including ideal checks for a parity task | Instantiating the hypotheses for a concrete check and task such as training |
| How do results for a fixed program apply? | [Input bound and exclusion](#from-forced-work-to-an-input-bound) for communicating copies of $F$ | A costed representation of the prover, the lower bound for the forced task and the input hardness of the other task |
| Does a local complexity bound exclude a successful run? | [Conditional exclusion](Proofs/LocalComplexity.lean) for the same $F,c$ and trace | A lower bound for successful runs and a cover guarantee from the checks |
| Does the enwik8 example exclude efficient learners? | [Conditional exclusion and soundness](Proofs/Training/Enwik8.lean) | Operand hardness, faithful task model, packing and the existence of a comparison learner. Extending a tensor-only gate bound also requires universality |
| Can the same prover satisfy usefulness and privacy? | [Usefulness and privacy obligations](Definitions/Goals.lean) in the [period argument](Proofs/Period.lean) | A feasible implementation, its usefulness bound and a simulator that works across all supported workloads and inputs |

Review [Definitions](Definitions/README.md) for the mathematical claims and [Properties](Properties) for statements about the implementation. [Proofs](Proofs) derives the general guarantees. [Proofs for concrete examples](../evidence/Proofs) use a specific store, matrix or link. With Lean 4.34.0, run these checks from [experimental](../README.md).

```sh
bash check.sh --definitions  # Mathematical statements
bash check.sh --security     # All general proofs, using only verity/ and security/
bash check.sh --accounting   # Resource accounting with concrete examples
bash check.sh --proofs       # General and concrete proofs, including training
```
