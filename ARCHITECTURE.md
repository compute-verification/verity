# Verity target architecture

## 1. Setting

An AI **developer** operates a datacenter and wants to keep its algorithms and data private.
An **auditor** wants to verify that the developer has not used the datacenter for prohibited
computations.

The developer and auditor are the **principals**. Each **party** in the protocol is an algorithm.
Verity has one prover, one verifier and zero or more attesters.

- The **prover** performs the developer's computation and supplies evidence about it.
- The **verifier** evaluates that evidence and returns a verdict.
- An **attester** operates inside the developer's privacy boundary. The auditor relies on it
  for soundness.

```mermaid
flowchart LR
    D([Developer])
    A([Auditor])
    subgraph System["Verity"]
        subgraph B["Developer's privacy boundary"]
            P[Prover] <--> T["Attesters (if any)"]
        end
        V[Verifier] <--> P
    end
    D -. trusts .-> P
    A -. trusts .-> T
    A -. trusts .-> V
    style System fill:transparent,stroke:#64748b
```

Solid lines show communication. Dotted arrows show trust. **Only the prover communicates with the
verifier.** Attesters can see private data and communicate with the prover. They have no direct
channel to the verifier or auditor.

Each protocol specifies how its attesters use their [local inputs](verity/protocols/Spec.lean)
and what the auditor must assume about those inputs. For example, a network attester signs a
record of the traffic it sees. Whether that record covers all traffic depends on which links
the attester can observe.

## 2. Security goals

The [security argument](security/Definitions/DESIGN.md) concerns the developer's computation $C$.
This includes the workload, the work of proving and anything else the developer computes on the same devices.

| Set | Which computations belong to it? |
| --- | --- |
| Feasible $H$ | Those possible under the hardware and physical assumptions. |
| Allowed $L_W$ | Those that deliver workload $W$ within its budget, including verification costs. |
| Enforced $E$ | Those satisfying the properties the protocol enforces, such as a lower bound on work spent on inference. |
| Prohibited $B$ | Those the auditor wants to rule out, such as training a particular model above a given efficiency threshold. |

**Soundness.** When the verifier and attesters follow the protocol and the assumptions about
their inputs hold, every prover and initial input must satisfy
$\Pr[\mathrm{accept} \land C \notin E] \le \delta$. To rule out prohibited computation, we must also
show that $H \cap E \cap B = \varnothing$. Together these bound the probability of accepting a feasible
prohibited computation by $\delta$.

**Usefulness.** For each required workload $W$, the developer must have a feasible implementation
that delivers $W$ within budget and obtains acceptance in the same run. With the verifier and attesters
following the protocol, $\Pr[\mathrm{accept} \land C \in L_W] \ge 1-\eta$ must hold for every permitted
input. Each workload has its own $L_W$ so that serving an easier workload cannot count as success.

**Privacy.** The auditor should learn only the authorized result and any explicitly permitted leakage.
For each auditor strategy in scope, a simulator given those values and the auditor's own inputs must
reproduce the auditor's view within the stated error. This applies across the same implementations and
inputs as usefulness. The view includes message sizes and timing, even if the protocol stops early.

## 3. System overview

Consider a developer serving inference requests. To rule out efficient training, the auditor
must account for training hidden in the computation that answers requests as well as training
the developer could run separately on spare capacity.

The prover uses the [serving integration](#8-integrations) to describe each batch as a circuit
divided into blocks. It commits to the values passed between blocks. The **inner protocol** ties
three checks to the same batch.

- [Sampled proofs](#5-sampled-proof-system) check that selected parts of the circuit compute the
  committed outputs from the committed inputs.
- The [inference-only policy](#7-policies) limits how much computation each block can perform and
  how much new information it can use.
- [Resource accounting](#6-resource-accounting) bounds how much capacity the batch consumed and
  how much remains for other work.

```mermaid
flowchart LR
    B["Batch circuit<br/>and commitments"]
    A["On-site measurements"]
    subgraph Inner["Inner protocol"]
        S["Sampled proofs"]
        P["Inference-only policy"]
        R["Resource accounting"]
        S --> I["Inner verifier"]
        P --> I
        R --> I
    end
    B --> S
    B --> P
    B --> R
    A --> R
    subgraph Outer["Outer protocol"]
        Z["Zero-knowledge<br/>proof of acceptance"] --> V["Verdict"]
    end
    I --> Z
```

The inner verifier accepts only if all required checks pass. The **outer protocol** lets the verifier
outside the privacy boundary confirm that acceptance without seeing the private evidence.

The [remote variant](verity/protocols/remote/README.md) combines sampled proofs, the inference-only
policy and compute accounting without attesters.
The [on-site variant](verity/protocols/onsite/README.md) adds memory and network attesters. Their
measurements extend resource accounting to storage, memory bandwidth and network traffic.

## 4. Inner and outer protocols

Verity composes two protocols to decouple the auditor's security guarantee from the developer's.

The **inner protocol** aims to establish that the prover did not perform a prohibited computation.
The prover runs the inner verifier locally so it can inspect private evidence. For example, the
inner verifier can check a memory attester's signature and compare the recorded response time
with a deadline. The auditor relies on the attester to time the response accurately.

The **outer protocol** serves only to protect the developer's privacy. The
[outer prover](verity/protocols/proof/recursion/verifier/zk_server/README.md) proves in zero knowledge
that the inner verifier accepted. In the memory example, the verifier can confirm acceptance
without learning the response time.

**Human attestation (future extension).** Internal reviewers could assess whether a description
covers all computation on specified devices during a given period. Each reviewer's attester
would sign the description on approval. The inner verifier could check that a quorum signed
the same description, but the auditor must still trust that no quorum approves an incomplete one.

### How Verity composes protocols

A [**protocol specification** (“Spec”)](verity/protocols/Spec.lean) defines the parties, their inputs,
the public parameter types and the order of rounds and child calls. Each round sends one message.
The **final verifier round** returns 1 for acceptance or 0 for rejection. An abort counts as 0.

- A **configuration** $\kappa$ selects and composes Specs into a single Spec $S_\kappa$. The parent
  specifies each child's inputs and which results it requires for acceptance. Each explicit call runs once.
- **Public parameters** $pp$ supply values such as sample counts, deadlines and policy thresholds.
  The [protocol compiler](verity/runtime/lean/Runtime/Build.lean) produces one algorithm per party,
  $\Pi = \operatorname{compile}(S_\kappa, pp)$.
- The [runtime](verity/runtime/README.md) runs those algorithms on the selected devices, delivers messages
  and gives each party access to its own clock, randomness and state.

## 5. Sampled proof system

Proving every operation in a large workload can exceed the workload's budget. A sampled proof system
reduces that cost by checking a random subset of the computation. Its guarantee depends on which
errors the sample is likely to detect.

The prover represents the workload as a [circuit](verity/circuits/README.md) and partitions it into
**proof blocks**. Checking blocks separately requires a way to ensure that the output of one block
and the corresponding input to the next agree.

1. **Commit.** Before learning the sample, the prover fixes the circuit and partition and
   [commits](verity/commitments/README.md) to the boundary values. Every block that uses the same
   wire refers to the same position in the commitment.
2. **Sample.** The verifier draws blocks at random according to the sampling design.
3. **Prove.** For each selected block, the proof establishes that applying the block's operations
   to its committed inputs yields its committed outputs.

For a set $J$ of incorrect blocks and a random sample $T$, the miss probability is
$\Pr[T \cap J = \varnothing]$. Sampling 100 of 1,000 blocks uniformly without replacement misses a
single incorrect block with probability 0.9. A policy using this evidence must tolerate the errors
that sampling can miss.

In one construction, `SPOT(Flock)`, [SPOT](verity/protocols/proof/spot/verifier/README.md) samples
blocks and specifies which commitments each proof must open. The configuration selects
[Flock](verity/protocols/proof/flock/verifier/README.md) to prove those blocks. A public parameter
sets the sample count.

## 6. Resource accounting

Even a proof that every inference answer is correct leaves open whether the developer also trained
a model between requests. [Resource accounting](verity/protocols/accounting/README.md) bounds how
much capacity the developer could have used for other work.

The [hardware model](security/Definitions/Model/DESIGN.md) bounds the resources available to the
developer. If the devices can perform at most $Y$ operations and the prover establishes that inference
required at least $X$ of them, at most $Y-X$ remain for other work. The two bounds must cover the
same devices and time interval, and each operation can count only once.

### Compute

A correct matrix product alone does not say how much computation produced it.
[Proof of useful work (PoUW)](verity/protocols/accounting/compute/pouw/README.md) establishes a lower
bound on that work under a cost model. In Pearl+, the prover commits to matrix operands before the
verifier challenges it on selected parts of the product. The resulting bound contributes to $X$.

### Memory

Storing model weights occupies capacity. Reading them consumes bandwidth. The two require different evidence.

- [Proof of useful space (PoUS)](verity/protocols/accounting/memory/pous/README.md) uses timed challenges
  to establish a lower bound on the amount of registered data the devices held at particular times.
- [PoUB](verity/protocols/accounting/memory/poub/README.md) checks samples from timed passes over a
  registered store to establish a lower bound on the number of bits read across a memory boundary.
- A [memory wipe](security/Definitions/Pous/Accounting/Wipe.lean) fills memory with fresh data and
  challenges the prover to return selected values on time. This bounds how much unregistered state
  could survive from one interval to the next.

If a policy requires both storage and reads of the same data, the verifier must check that PoUS and
PoUB refer to the same registered store, locations and relevant times.

### Network

A developer could move work to other devices or save state elsewhere during a wipe.
A [network attester](verity/protocols/accounting/network/README.md) signs a record of the traffic
it observes on a link. To bound total communication, the auditor must establish that the monitored
links cover every route the developer could use. A separate proof ties the traffic to the
workload's committed inputs and outputs.

## 7. Policies

A policy translates a restriction on the developer's use of compute into properties the verifier
can check. For instance, a limit on training has to cover both training hidden within the workload
and training done with resources left over.

For example, the [inference-only policy](verity/protocols/policy/training_detection/inference_only/README.md)
checks whether the workload circuit splits into at most $n$ blocks, each with at most $c$ gates and
at most $k$ incoming bits from outside the registered information. A block can read registered model
weights without spending its $k$ bits. Updated weights passed in from a previous block count toward
the limit. Policy blocks can differ from the proof blocks sampled for verification.

The policy checks the circuit the prover supplied. To show $H \cap E \cap B = \varnothing$, the
security argument must bound training efficiency across all of $C$. Deriving a bound that covers
errors missed by sampling, work between requests and retained state remains an open problem.

## 8. Integrations

A developer should be able to change serving software without changing the verifier. An **integration**
supplies the local operations the prover needs. The developer can wrap a library call, replace a kernel
or implement a prover operation directly. An **adapter** translates between two interfaces.

For example, the [vLLM integration](adapters/vllm/README.md#entry-points) needs to describe each
inference batch and later supply the values for sampled blocks.

- **Before serving**, the [registration protocol](verity/protocols/registration/README.md) records a
  circuit compiler's digest and commitments to model weights. The verifier checks each batch against
  the registration in effect for that batch.
- **When scheduling a batch**, the integration records scheduling choices as advice $a$. The circuit
  compiler $F$ decodes them into a `CircuitDescription` $D=F(a)$. Request tokens enter through input ports.
- **After sampling**, the integration retrieves or recomputes block inputs and outputs in port order.
  If replay cannot reproduce them, it reports failure.

The auditor cannot assume the prover used this integration. For example, $b$ bits of advice select
at most $2^b$ descriptions when all other compiler inputs are fixed. To rely on this bound, the
verifier must establish $D=F(a)$ under the registered compiler.

## 9. Repository structure

[**Core**](verity/README.md) (`verity/`) defines the circuit language, cryptographic primitives,
protocols and runtime. Each protocol owns its Spec and party algorithms. Configurations compose
protocols, so protocols never import configurations. An auditor can install the verifier without
the developer's serving software.

The diagram shows selected dependencies. An arrow from A to B means A imports B.

```mermaid
flowchart TD
    I["Workload integrations"] --> D
    I --> API
    subgraph Core["Core"]
        API["Prover interfaces"] --> C["Circuit language"]
        S["Sampled proof system"] --> C
        S --> K["Commitments"]
        S --> P["Spec"]
        R["Runtime"] --> P
    end
    subgraph L["Library"]
        D["Circuit definitions"]
        DS["Datasets"]
    end
    D --> C
    B["Benchmarks"] --> DS
    B --> I
```

- **Library** (`library/`) collects workload definitions, [datasets](library/datasets/README.md),
  hardware records and scenarios. Library circuit definitions use Core's circuit language.
  Integrations and benchmarks choose what to use from Library. Core never imports it.
- **Integrations** (`integrations/`) connect frameworks such as [PyTorch](adapters/torch/verity_torch/frontend/README.md)
  and [vLLM](adapters/vllm/README.md) to Core's prover interfaces.
- **[Security](security/README.md)** (`security/`) connects the [mathematical definitions](security/Definitions/README.md)
  to [statements about verifier code](security/Properties/README.md) and their [proofs](security/Proofs/README.md).
- **[Benchmarks](benchmarks/README.md)** (`benchmarks/`) measure workload and protocol costs. **Calibration** (`calibration/`)
  uses measurements and [hardware data](calibration/hardware/README.md) to derive protocol parameters.
- **Tools** (`tools/`) implement the CLI and repository checks. **[Infrastructure](infra/README.md)**
  (`infra/`) provisions devices and deploys the software. **[Tests](tests/README.md)** (`tests/`)
  mirror the components they exercise.

[Glossary and notation](GLOSSARY.md) · [Evaluate a circuit](verity/README.md#evaluate-a-circuit) ·
[Trace the remote variant's verdict](verity/README.md#trace-a-remote-verdict) · [Contributor guide](AGENTS.md)
