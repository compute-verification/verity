# Recursion

Write $\Pi_{\rm in}=(P_{\rm in},V_{\rm in})$ and $\Pi_{\rm out}=(P_{\rm out},V_{\rm out})$. Given a commitment function $C$, Core builds

$$
\Pi=(P,V)=\operatorname{Recurse}_C(\Pi_{\rm in},\Pi_{\rm out}).
$$

The [outer relation](Proofs/Protocols/Conceal.lean) takes the public input $x$, the issued challenges and commitments to all padded replies. Its witness opens the commitments to a canonical transcript whose active messages pass the inner verifier.

**What does recursion promise?** Preserve perfect completeness. Preserve the inner soundness bound. Add zero knowledge against adaptive verifiers. A claim about the prover's physical execution needs a [separate argument](README.md#when-does-recursion-preserve-a-claim-about-the-actual-prover).

Fix the public data, prover, private input and auxiliary state before sampling. Use nonempty finite experiments, including refusals and failures. Repeated entries encode weights. Each exact condition concerns the composition. The bullets give one sufficient set of component assumptions.

## 1. Perfect completeness

**Exact.** For every supported $(x,w)$, $\Pr[\langle P(x,w),V(x)\rangle=1]=1$ iff every honest draw delivers a complete statement and the outer continuation returns one at every such reached state.

**Sufficient component conditions**

- **$\Pi_{\rm in}$** supplies every required honest reply and passes replay on the issued challenges.
- **$C$** supplies each requested mask and verifies its own openings, including padding.
- **$\Pi_{\rm out}$** succeeds on the valid statement and witness pairs actually produced, with the state and randomness that reach them.

## 2. Soundness

Fix a false instance $x$ and a nonempty class of admissible provers for each protocol. Write $\omega(\Pi,x)$ for the largest $\Pr[\langle P^*,V(x)\rangle=1]$ over those provers.

**Exact.** Every numerical inner soundness bound transfers with loss $\varepsilon$ iff

$$
\omega(\Pi,x)\leq\omega(\Pi_{\rm in},x)+\varepsilon .
$$

**Sufficient component conditions**

- **$\Pi_{\rm in}$** is sound against the resulting online prover, including its cost and private padding tape.
- **$C$** allows a consistent choice of reply when each commitment is sent. The choice may depend on public history. Only one accepting opening per surviving run is needed.
- **$\Pi_{\rm out}$** establishes existence of an accepting opening of the actual statement, except for its soundness error.

The sender must be causal and the honest challenge law must match the inner experiment. Charge the joint probability of a positive verdict without a consistent opening. [Details below](#how-to-get-an-online-prover).

## 3. Zero knowledge

Split the verifier’s view into the observable prefix $H$ and the rest $L$. Include refusals, malformed challenges, skips and visible choices. Core models the verifier’s channel, excluding timing, private routing state and other side channels.

**Exact for perfect ZK.** Fix a nonempty set of supported secrets. For every fixed script of verifier answers, the prefix law and the continuation law given each positive-probability prefix must be identical across secrets. For each adaptive verifier one efficient simulator must also sample the common joint law. [The bounded-error criterion](#what-changes-with-an-error-budget) uses the permitted tests instead of equality of laws.

**Sufficient component conditions**

- **$\Pi_{\rm in}$** has the same distribution of [observable stopping points](README.md#how-to-run-the-test) across secrets for each script.
- **$C$** hides the alternatives that can reach the verifier at each reply position, using independent fresh masks.
- **$\Pi_{\rm out}$** admits a common continuation law given the public prefix and verifier state on reachable histories, including failures.

The combined simulator must be efficient. Auxiliary-input outer ZK covers the valid statements. The inner verifier may see the entire secret.

---

## Why the component conditions are sufficient

The exact tests apply to the composition. There is **no weakest independent checklist** whose three predicates characterize all secure triples. The [one-bit examples](Proofs/Examples/Preservation.lean) formalize the obstruction for each property. If two pairs pass independent tests, exchanging their partners must also pass. In each example a crossed pair fails.

| Property | Choices that interact | Exact condition in the example |
|---|---|---|
| Completeness | The honest statement is bit $i$. The outer verifier succeeds only on bit $j$. | $i=j$ |
| Soundness | The inner verifier checks a guess of the next bit or checks the challenge alone. The commitment reveals the guess or erases it. | The guess is irrelevant or the commitment reveals it. |
| Privacy | The inner reply is public or secret. The commitment reveals the reply or erases it. | The reply is public or the commitment erases it. |

### Which honest histories matter?

A missing statement field blocks the final verifier action by [scope](Proofs/Protocols/Scope.lean). Otherwise running the composed graph is exactly running the outer proof from the actual boundary. This proves [`perfect_iff`](Proofs/Protocols/Completeness.lean). The test makes no assumption about what the outer verifier does on an invalid witness. Even a verifier that always says yes on complete inputs could be perfectly complete.

For the component proof, fix an honest draw. [`Slots.ready_generated`](Proofs/Protocols/Completeness.lean) follows the issued tape through normalization, routes the masks and reconstructs the exact opening. Source replay makes the relation true. [`perfect_of_ready`](Proofs/Protocols/Completeness.lean) finishes at those reached states. No secrecy, binding or correctness on malformed challenges is needed for this proof.

### How to get an online prover

[`Preserves.iff_values`](Proofs/Protocols/Preservation.lean) compares finite experiments, allowing different sample spaces. The optimal scores exist because the counts are bounded integers, even for infinite strategy classes. For one specified inner bound $s$, the required inequality is simply $\omega(\Pi,x)\leq s+\varepsilon$. Preserving *every* bound lets us use the optimal one.

The numerical test forgets which challenges were won. Two provers can have equal scores and win on disjoint tapes. Choosing the best strategy separately for each instance also gives no uniform efficient algorithm. For a constructive argument, work backwards through [`Online`](Proofs/Protocols/Online.lean).

1. **Compare with the source.** Given the padded strategy, [`Normalized.simulate_padded`](Proofs/Protocols/Padding.lean) supplies one private padding tape across the full challenge experiment. The source prover uses actual challenges on active slots and private samples on inactive ones. Fix other tapes before drawing challenges. The local reduction uses independent samples at reserved positions, with the same distributions used in the inner bound.
2. **Reconstruct replies online.** Fix the commitment sender. Run it again from the public input through the challenges already issued. When it produces the next commitment, decode a reply from the public history, index and commitment. [`reduce_iff`](Proofs/Protocols/Online.lean) proves this replays a selected opening exactly iff the decoder agrees at every reply. No future challenge or proof message enters the decoder. The commitment sender itself must reproduce the actual public statement on the issued tape. Arbitrary reply tables can violate this causality requirement.
3. **Choose openings jointly.** For each winning run retained, choose one accepting opening. The choices must agree whenever the decoder sees the same history, index and commitment. [`factors_iff`](Proofs/Protocols/Transfer.lean) gives a mathematical decoder exactly under this agreement. [`preserves`](Proofs/Protocols/Online.lean) charges once for all positive verdicts discarded. It permits multiple openings of a commitment when a consistent selection exists.

**How to separate $C$ and $\Pi_{\rm out}$.** A decoder correct on every opening makes every choice consistent. [`binding_iff`](Proofs/Protocols/Online.lean) shows that existence of such a history-independent decoder is equivalent to perfect message binding. [`preserves_of_binding`](Proofs/Protocols/Online.lean) then needs only ordinary outer soundness on the actual statement and a causal sender matching it. For resource-bounded provers, [`preserves_of_decoder`](Proofs/Protocols/Online.lean) requires the resulting strategy to be admissible. Perfect binding alone gives no time bound. Computational binding alone does not supply a decoder.

**Where knowledge enters.** Suppose the prover sends a bit before a uniform challenge and wins iff the two bits agree. Its best score is $1/2$. A constant commitment can be opened to either bit, so every challenge admits a winning opening. Even an extractor that supplies that opening after the challenge leaves the recursive score at one. Knowledge of an opening at the end does not establish online choice. Knowledge of a witness for $x$ is a separate goal requiring a compatible inner extractor and reduction.

### How little needs to be hidden?

[`private_cut_iff`](Proofs/Protocols/Preservation.lean) first reduces adaptive perfect privacy to fixed scripts using [`private_views_iff`](Proofs/Protocols/Scripts.lean). Then it splits the full view at any prefix readable from that view. Pool all hidden states that lead to the same observation. Equality of joint laws is equivalent to equality of prefix laws and conditional laws. For example, with a hidden fair bit $r$, revealing $w\oplus r$ is perfectly private even though fixing $r$ separates the two secrets. One efficient sampler for the common joint law suffices even if sampling each conditional law is expensive.

Core’s internal statement can contain more information than the verifier sees. Only use it in a necessity argument when it is recoverable. A simulator may use a richer boundary for sufficiency.

[`private_stopping_on_iff`](Proofs/Protocols/Stopping.lean) gives a sharper source test under a public continuation law and a readable stopping point. For each script, choose one public reference message per reply index and width. [`Covered`](Properties/Slots.lean) asks for equality of commitment laws with that reference only for alternatives that survive delivery. A fixed public reply can serve as its own reference. A [discarded pending batch](Proofs/Examples/Preservation.lean) needs no hiding at all. A verifier who receives a batch and refuses to answer still sees it. Under these assumptions only the stopping law and efficient sampling remain.

### What changes with an error budget?

For one adaptive verifier and one allowed test $D$, let $l_D$ and $u_D$ be the smallest and largest real probabilities that $D$ returns one across supported secrets. [`private_iff_extremes`](Proofs/Protocols/Preservation.lean) proves the exact finite criterion. There must be **one** efficient sampler $S$ per verifier whose distribution simultaneously satisfies

$$
u_D-\delta \leq \Pr[D(S(x))=1] \leq l_D+\delta
\qquad\text{for every allowed }D.
$$

Here $x$ is public. Lean uses integer counts on equal-size distributions and explicit predicates for efficiency and allowed tests. A different sampler for each test would miss the quantifier. Fixed-script error bounds alone need not control an adaptive verifier.

For a constructive bound, [`private_recurse`](Proofs/Protocols/Privacy.lean) adds prefix and continuation errors under stability of first-phase randomness and closure of tests under the simulated continuation. [`private_normalize`](Proofs/Protocols/Slots.lean) discharges the prefix from total replies and single-message hiding. Auxiliary-input outer ZK covers valid histories. Simulate malformed and incomplete histories separately.

**Combining the properties.** A single commitment cannot be both perfectly binding and perfectly hiding on two distinct messages with nonempty mask support. [Lean checks this directly](Proofs/Examples/Preservation.lean). These sufficient conditions allow different tradeoffs. For example, one can aim for perfect binding and computational hiding, then justify the cost of the online prover independently. No concrete commitment, proof system or asymptotic security claim is supplied here.
