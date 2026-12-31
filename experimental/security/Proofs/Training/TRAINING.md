# A finite learning task with a provable lower bound

For the definition of training and the enwik8 conjecture, see
[Security](../../README.md#what-counts-as-training). This example uses
a finite prediction problem where the target itself implies an information
requirement. The argument allows the predictor to use every intermediate
value in the measured block.

[Calculator](Training.html) · [Joint proof](../../../evidence/Proofs/Training/Joint.lean) · [Export deadlines](PREDICTION.md) · [Matrix verifier](../ENFORCEMENT.md)

## 1. Specify the task before choosing a circuit

Choose two independent, uniform d-bit strings a and b. The unknown Boolean linear rule on a pair of feature vectors is

    label(x, y) = dot(a, x) XOR dot(b, y)       over the two-element field

Train on the 2d basis examples, each of which turns on just one feature. Their labels are exactly a and b. Score on a uniform unseen combination (q, q). Score the predictor on the entire distribution. None of these combinations is a training example. For example, turning on the third feature on both sides asks for the XOR of the two third labels.

The answer on (q, q) equals dot(a XOR b, q). Different answer vectors disagree on exactly half the questions. Flip one question bit where they differ to pair every agreement with a disagreement. If the same predictor were better than 75% accurate for both, its two error sets together would cover less than half the questions. That is impossible.

It follows that **any successful predictor identifies a XOR b**, even if its representation is nonlinear. A fixed predictor can serve at most 2^d of the 2^(2d) labelings. A model can store a XOR b, or store both strings and do the work later. The proof allows either. At exactly 75% the uniqueness conclusion fails. Lean checks a two-bit example.

[Prediction.lean](Prediction.lean) proves the training labels, prediction rule, distance, uniqueness and attainability. [Task.lean](Task.lean) gives the general counting rule. If any fixed model succeeds on at most L datasets and the decoder can see at most N distinct records, at most N × L datasets can succeed. A different task can substitute its own L.

## 2. Make training a class of circuits

Choose the experiment, prior information, allowed error, required frequency, choice of devices and ticks and operation budget before varying the labels. A candidate consists of an actual circuit C, its placement, a mapping from trial inputs to circuit inputs and a fixed way to obtain the predictor. The trace τ is evaluated on each trial. The declaration Ĉ is separate.

In the joint experiment, also vary an independent eight-byte store uniformly. There are 2^(64+2d) equally weighted trials. The same learner faces all of them. In [Learning.forbidden](../../../evidence/Proofs/Training/Joint.lean), C belongs to 𝒞₋ when both conditions hold.

1. Within the chosen devices and time window, the number of one-bit operations is at most the budget.
2. On at least the required number of trials the predictor makes at most the allowed number of mistakes out of 2^d test questions.

This is a family-level capability. A lucky fit on one dataset contributes one success. The verifier verdict has no role in specifying what learning means. For the theorem below require four times the allowed mistakes to be strictly less than 2^d. Stricter targets work unchanged.

The predictor may use **every computed value in the block**, the independent store and f more bits. It may decode without cost. Include direct reads, later access to labels, a changing decoder, unmeasured devices or other information in f unless they are already fixed by this record. Allowing the whole dataset for free enables perfect prediction by postponing computation. This is one reason an output boundary and deadline matter.

## 3. Price one common record

[Matrix.receiver_limit](../../../evidence/Proofs/Accounting/Receiver.lean) proves two facts about the physical block. It has at most 2^B possible assignments, and its readout determines the same five bytes of the store. The [task proof](../../../evidence/Proofs/Training/Joint.lean) uses only these two conclusions, the error budget and the task assumptions.

Use one placement of C and one legal pebbling per trial. Let B be the base-two logarithm of an upper bound on how many different records of computed values can occur. All terms below count bits, with a one-bit output per operation.

| Resource | What follows on the covered trials | Obligation |
|---|---|---|
| Operations | At most G bits for G operations in the block | The event and block include the actual operations being priced. |
| Compute accounting and policy | At most G − u + r + kn bits | The u credited results have fixed, distinct sources in C. Ĉ has n blocks with at most c operations and k charged sources each. Registered inputs vary in at most 2^r ways across the population. |
| Network and initial state | At most s + 32 + 192t + h bits | s retained bits, t consecutive 32-tick periods with one generated registration, a fully observed ingress and h bits for other inputs and layout variation. |
| Fixed PoUS and PoUB checks together | The record must determine 40 bits of the independent store | Authentic memory report and a fixed extraction of the checked answers from this receiver's computed values by the deadline. |

The bound is B = min(G, G − u + r + kn, s + 32 + 192t + h). The middle term uses a policy witness Ĉ linked to actual gates by [matched_bound](../Accounting/Declared.lean). The theorem takes this correspondence as a premise. It does not decode that witness from the attested frames. The [single-period result](../ENFORCEMENT.md) uses the declaration in those frames directly.

**Useful work.** Count one bit per remaining operation and describe all credited bits jointly. Registered values and the external inputs of each block determine its computed values. Thus a credited operation can help learning. The saving is at most u − (r + kn) when this is positive. The limit c constrains how many operations can be nominated. After u is known, c supplies no further information saving in this argument. [Declared.lean](../Accounting/Declared.lean) and [Compute.lean](../Accounting/Compute/Block.lean) prove both steps. [Work.lean](Export.lean) gives a separate bound for an exported linear model when free inputs can be read directly but each depends on just one half of the labels.

**Network.** The reference link transmits sixteen 16-bit frames each period. Four are fixed by the shared registration, whose generator varies across at most 32 bits for the entire history. Twelve frames per period contribute at most 192 bits. The network attester observes a named port. Extending that observation to a device requires that every ingress crosses it and that addresses, time, routing and local inputs are fixed or charged. [Network.lean](../../../evidence/Proofs/Accounting/Network.lean) proves the transfer. [The concrete port](../../../evidence/Proofs/Examples/Separation.lean) admits perfect learning without the sampled equations. Under the joint constraints, the fraction satisfying those constraints and the 184-bit learning target is at most 2^−22.

**Memory.** In the runnable period the two reads are at addresses 1 and 6. The opening contains addresses 4 through 7. Address 6 appears twice. Together they determine five distinct bytes, even if the checks repeat across periods. The other three bytes require a 24-bit correction to reconstruct the store. The register term in the network bound and the 40-bit requirement describe the same record. [Fixed.lean](../../../evidence/Proofs/Accounting/Fixed.lean) proves what the messages contain. [Shared.lean](../../../evidence/Proofs/Training/Shared.lean) counts joint success.

**Fresh probes are a separate experiment.** [Fresh.lean](../../../evidence/Proofs/Training/Fresh.lean) shows the price of one unpredictable challenge. Let B count the available information at the respective deadline.

| Challenge | Joint success fraction at most, capped at one | Why |
|---|---|---|
| One uniform address among eight | 7/8 + 2^(B−64−d)/8 | Passing all addresses with good models recovers the store. Other histories may still pass seven. Count deliveries computed after the challenge separately for the seven alternate continuations. |
| One uniform opening position among two, fixed seed | 1/2 + 2^(B−16−d)/2 | Both openings require a common early receipt. The sketch and six remaining bytes determine the store. The predictor must be available at the receipt deadline. |

The two formulas concern different challenges and deadlines. Their probabilities cannot simply be multiplied. A receipt constrains available information. Inferring a physical bandwidth cost also needs a bound on cached state and a time window. A warm copy can remove the need for new transfers.

## 4. Combine the constraints

The same record satisfies both upper bounds. Take their minimum. Give the decoder its extra f bits. For accepting runs that meet all the physical and attribution conditions, record the following.

* The computed values together with the extra bits use at most B + f bits.
* Another 24 bits recover the rest of the store.
* Once the store is known, the predictor and the d bits of a determine b on every successful trial.

This encoding recovers the whole trial. Comparing it to the original 64 + 2d bits gives the joint bound.

    B = min(G, G − u + r + kn, s + 32 + 192t + h)
    Pr[acceptance and learning succeeds] ≤ δ + min(1, 2^(B + f − d − 40))

Here δ is the fraction of all trials with verdict one outside the common covered event. The Lean theorems use integer counts throughout. They retain refusals in the denominator. No independence between the checks is assumed.

To rule out membership in 𝒞₋, add an upper bound on the refusal fraction. If the resulting upper bound is **strictly below the required learning frequency**, [Learning.rule_out](../../../evidence/Proofs/Training/Joint.lean) excludes this circuit. Without a reliability requirement, one can bound the joint event and a learner may still succeed whenever it refuses. [Learning.service](../../../evidence/Proofs/Training/Joint.lean) also checks whether the 40-bit memory requirement already conflicts with the requested verdict rate, independent of any training.

## 5. Change one assumption at a time

With d = 256, G = 3,200, u = 3,040, r = 32, n = 2, c = 1,520, k = 8, one period, no starting state, no other inputs and no bypass, the work bound is 208 bits and the link bound is 224. The record must support 256 bits of learning and 40 bits of memory evidence. The gap is **88 bits**.

| Change from that example | Covered joint fraction, relative to all trials |
|---|---|
| Base case | ≤ 2^−88 |
| Raise k to 16 | ≤ 2^−72 |
| Supply 88 extra bits to the decoder | ≤ 1 |
| Allow two periods and remove all credit | ≤ 1 |

These are implications of inputs to the theorem. The arithmetic does not construct a machine that attains the numbers. [Controls.lean](../../../evidence/Proofs/Examples/Controls.lean) verifies both the arithmetic and the fully credited two-XOR learner. That learner demonstrates the limit of the work argument alone. It does not instantiate the full network protocol.

## What remains to establish for the fixed attribution argument

* The attribution and coverage premises must be justified. In particular SPOT checks equations in Ĉ. Moving from correct sampled blocks and evidence about the nominated values to fixed sources in C with a small exception count is a separate construction-specific obligation.
* The bound uses fixed circuit structure, nomination and attribution across the covered family. If a developer selects among several after seeing inputs, account for that choice. The current theorem supplies no free adaptive selection. It also does not infer a worst-case per-dataset guarantee from an average over labelings.
* The reference checks use small, fixed schedules and transparent examples. Their numerical constants are specific to this model. There is no estimate of δ for deployment here.
* The task has a provable information requirement. Language-model loss, pretrained checkpoints and fine-tuning need a separate task argument. An information bound by itself can say little when an implementation can retain the whole dataset and cheaply defer prediction. A stronger claim in that regime would require a limit on evaluation cost or an independent computational lower bound.

## Reproduce

Use Lean 4.34.0 from the package root. Run `bash check.sh --proofs` for the proof audit or `bash check.sh` for the compiled examples as well. With Node installed, `TRAINING_PAGE=1 bash check.sh --proofs` also compares the calculator to Lean on 64 cases. The page is self-contained and runs offline.
