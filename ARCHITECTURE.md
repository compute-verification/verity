# Verity: the system and its repository at the end state

This file is Verity's architecture: the system and its repository at the end state, in sections 1 to 7.
[GLOSSARY.md](GLOSSARY.md) is the Glossary. [AGENTS.md](AGENTS.md) says what is true on `main` now, and section 7 lists where `main` differs.

## 1. The system in one picture

Verity lets a developer prove to an auditor that the workloads it runs have certain properties, and that its hardware did little else. The auditor never runs the workload, and learns the verdicts and nothing more.

```mermaid
flowchart LR
    subgraph dev["The developer's datacenter"]
        W["Workload<br/>for example vLLM serving a model"]
        A["Adapter<br/>makes the workload speak Verity"]
        P["Prover<br/>commits every value,<br/>proves what is asked"]
        D["The auditor's devices at the site<br/>network attester, memory attester"]
    end
    subgraph aud["The auditor"]
        C["Challenger<br/>samples the challenges"]
        V["Verifier<br/>checks proofs and decides"]
        L["Account<br/>adds up each monitoring period<br/>and its failure chance"]
    end
    W <-->|"workload transcript, private"| A
    A <--> P
    D -->|"signed records of what they saw"| P
    C -->|"challenges, after the commitments"| P
    P -->|"commitments, then zero-knowledge proofs"| V
    C -->|"the same challenges"| V
    V -->|"accept or reject,<br/>and what was established"| L
```

- **Only messages cross between boxes.** The workload transcript never leaves the developer. The protocol transcript is what the prover and the verifier exchange.
- **The auditor's devices hand what they see to the prover, signed.** The auditor sees only proofs about it. This is today's rule, and it is still to be confirmed.
- **Challenges come only from the auditor's side**, and only after the commitments they sample are recorded: from the challenger, and at the site from the memory attester, which samples the challenges of its own timed rounds.
- **Whatever the auditor decides, the verifier decides, and the verifier is Lean.**

## 2. The ideas that organize everything

1. **Three parties, messages only.** The prover is the developer's. The verifier is the auditor's, and so is the attester, its device at the site. The workload is outside Verity.
2. **A protocol is the unit.** One protocol establishes one property of the workload. A protocol is written once, as a spec: its parties and its rounds in order, the last the verifier's, whose message is the run's bit. `build` gives each party its algorithm, the one loop over the spec's order. A spec that imports others holds runs of them, and is those and nothing more. Every protocol's directory has the same three parts: `verifier/` (its verifier), `prover/` (the developer's side, with the GPU code it runs) and `attester/` (the auditor's own devices, never the developer's GPUs).
3. **Three layers, and no protocol on top.** The proof layer is the proof system (Flock), with sampling (SPOT) and recursion on it, which any protocol calls to prove a statement about committed values; it takes the circuit, its pieces and the sampling rule as given, and reads no registration. The accounting layer measures resources: compilation first, then compute (PoUW), memory (PoUS and PoUB) and network (network attestation), each attester part of its accounting protocol. It gives the policy layer verified properties of blocks, and nothing else. The policy layer holds one protocol, inference-only. Nothing orchestrates them: `build` gives each party of a spec its algorithm, the one loop over the spec's order, and one runtime runs it over a monitoring period, epoch by epoch. A layer above the spec splits a party into subparties; the prover's two in a proof are the inner prover and the outer prover, which is written in Lean. Runs of imported specs go in parallel, and subprotocols on different devices. The placement, which machine runs each party, is the runtime's input, apart from the spec and from the hardware description, and changes no message. The transcript is one ordered log, and the run's bit is the verifier's function of it. Hardware is a public parameter, not registration. Registration is a protocol, run once before any period, because its verifier can reject (the simplest rule: one registration, on day one). Remote and onsite are two values of the public parameters, each a list of subprotocols.
4. **Verity knows circuits and values, never models.** Only an adapter names PyTorch, vLLM or a model, and Verity's values are bit strings, not typed tensors. A new serving system is a new adapter and changes nothing in `verity/`. The workload is the developer's private input: a compiler (a function from advice to a circuit and its partitions), the advice (requests among it; its length is the number, in log space, of choices the prover made after registration about its registered circuit) and the trace (the compiled circuit's values). The adapter holds the compiler, written in the circuit language, finds the engine's values and calls Verity's commitment functions; everything soundness or zero knowledge rests on is in `verity/`. A workload reads its circuit's inputs from an input dataset, and Verity quantifies over all of them.
5. **What decides is Lean. What must be fast is Python and CUDA. Public facts are TOML.** Python never returns accept or reject and never re-implements a verifier.
6. **Parameters flow one way.** A protocol is pure logic: it takes every parameter as a public input and holds none. `security/` states and proves what holds as a function of the parameters. Calibration chooses the parameters, and each value carries its source: a data sheet, a measurement of ours, or a named premise. Nothing imports calibration code. A configuration is one file that sets every parameter of a run, with which subprotocols run and the placement; `verity run PATH` runs it.
7. **Benchmarks measure performance and cost, and nothing else.** A benchmark never decides a verdict and never chooses a parameter: a run that chooses one, or tests an assumption a parameter rests on, is calibration. What a guarantee gives at a configuration's parameters is a security figure, not a benchmark. Every benchmark's numbers show on one dashboard.
8. **Trust follows the directory.** What the auditor runs and must trust is each protocol's `verifier/` and `attester/`. What a reader checks to believe a guarantee is its statement and its named assumptions in `security/`, and that Lean's kernel accepted its proof, which the check does again on every change. Nothing else in the repository is trusted.
9. **What a guarantee may rest on.** That SHA-512 resists collisions, that Lean's kernel is right, that the auditor's verifier and devices are honest and sample uniformly random challenges, and the few assumptions approved by name. Anything else a guarantee needs is an open premise with an owner and a date, printed beside the figure.
10. **GPU code implements and never defines.** A kernel computes what its owner states: a commitment, a protocol's circuit, an operation the adapter serves. It lives beside the prover or adapter that runs it, a run names it by the hash of its binary, and a benchmark measures the same binary the served run loads.

## 3. One period, step by step

```mermaid
sequenceDiagram
    participant W as Workload and adapter
    participant P as Prover
    participant D as Auditor's devices at the site
    participant C as Challenger
    participant V as Verifier
    Note over W,V: Once, before any period: registration of the circuit compiler and other information (e.g. the model's weights). The hardware is a public parameter
    W->>P: every value the workload computes
    D->>P: signed records of traffic and of memory answers
    P->>V: hiding commitments to all of it
    W->>P: the period's advice, a short string
    C->>P: challenges that pick which pieces to prove
    P->>V: zero-knowledge proofs of the picked pieces
    V->>V: the verifier, in Lean
    Note over V: Accept adds the period's share to the account. Reject is a visible failure and is never retried.
```

The compiler is the adapter's, written in the circuit language and registered up front. Given the period's advice (which requests ran together, how long each was) it outputs the circuit the workload ran, cut into pieces small enough to prove one at a time. In the first version compilation is a protocol that accepts everything, every result says "compilation not verified" beside it, and there is no outer proof, so the auditor sees the circuit's description.

## 4. The parts and their interfaces

| Part | What it does | Takes in | Hands out | Never knows |
| --- | --- | --- | --- | --- |
| **Workload** (not Verity) | The developer's computation. | What the prover sends it. | Every value it computes. | Anything about the auditor. |
| **Adapter** `adapters/` | Makes one serving system a workload Verity can audit. `vllm/` sits on `torch/`. It holds the compiler and the circuits of the kernels the system serves, and its completeness tests hold them to what the engine computes. It holds only what completeness rests on. | The serving system and its settings. From the prover: what a protocol asks of the workload (run this multiply under PoUW, store these weights). | To the prover only. Up front: the compiler and the weights. Each period: the values and the advice. | The verifier, the auditor's devices, the runtime; how a protocol samples or decides. It may import any part of `verity/`, and holds no commitment, salt, sample, record or verdict code of its own. |
| **Circuits** `verity/circuits/` | The language circuits are written in, and the circuits a protocol itself names: each GPU operation bit for bit, SHA-512, the universal circuit. | Nothing. | Circuits, each named by its hash. | Models, hardware schedules, proof systems. |
| **Commitments** `verity/commitments/` | Hiding commitments to values, the one hash, signatures. Where the values sit on a GPU, GPU code computes the same bytes there. | Values. | Roots, and openings on request. | What a value means. |
| **Flock** `verity/protocols/proof/flock` | The proof system: proves in zero knowledge that one statement about one circuit holds of committed values. | A circuit, commitments, challenges. | A proof. Its verifier says accept or reject. | Where the circuit came from. |
| **SPOT** `verity/protocols/proof/spot` | Sampling: the challenger picks pieces at random after the commitments; from proofs of those it bounds how many of all pieces can be wrong. In its two-stage form it first picks whole requests, the prover then commits the inside of each picked request, and it picks pieces of those. | Commitments, challenges, proofs. | "At most this share is wrong, except with this probability." | What the pieces compute. |
| **Recursion** `verity/protocols/proof/recursion` | One outer proof says the verifier accepted the developer's proofs. Holds the outer prover, written in Lean, the only exit from the datacenter to the auditor. | Flock's proofs. | One outer proof per statement. | Which protocol asked. |
| **SPOT[Flock]** `verity/protocols/proof/spot_flock` | SPOT applied to Flock: the sampled audit as one verifier an auditor runs, in its one-stage and two-stage forms, with the check of what a caller hands in. It is what stands on remote's and onsite's lists for the proofs. | What the calling protocol passes in (the circuit, its pieces, the sampling rule), commitments, challenges, Flock's proofs. | Accept or reject, with SPOT's bound. | Recursion; which protocol called. |
| **SPOT[Flock] with recursion** `verity/protocols/proof/spot_flock_recursion` | The recursive audit: the same sampled audit, with recursion's outer proofs standing for the developer's proofs. It sits on `spot_flock` and `recursion`, and nothing below uses it. | What SPOT[Flock] takes, and recursion's outer proofs. | Accept or reject, with SPOT's bound. | Which protocol called. |
| **PoUW** `verity/protocols/accounting/compute/pouw` | Compute: how many of the served matrix multiplies' multiply-adds the GPU really computed, credited against its data sheet's capacity. A workload makes one call, "run this matrix multiply under PoUW", over GPU buffers. Its GPU code is one subsystem of schemes, builds and one driver (`prover/README.md`). | The registered devices and their data sheets, the prover's commitments to each multiply, the challenger's challenges, proofs of the sampled tiles. | Credited work for the period, with its error, to the account. | Memory, network; the served values in the clear; the GPU's own word on what it is. |
| **PoUS** and **PoUB** `verity/protocols/accounting/memory/pous`, `poub` | Memory. PoUS: how much of the registered store each device held, with the memory wipe inside it (between two stretches of serving, a server's whole memory is overwritten, so nothing it held before survives). PoUB: how many reads of the store a node made, and so how much of its memory's read rate is left uncertified. | The registered memory and its data sheets, the prover's commitments, the memory attester's signed records, the challenger's challenges. From network attestation, the network attester's counts of what entered and left the node. | Bits held and bits read for the period, each with its error, to the account. | Compute; the weights; another protocol's code. |
| **Network attestation** `verity/protocols/accounting/network` | Network: what left on a link is what the registered circuit produces from what entered. The auditor's device sits on every registered link out of a host, releases traffic on a fixed schedule and signs a record of what crossed. | The registered links, the network attester's signed records, the prover's commitments to requests and responses, the challenger's challenges. | To the account: the period's exfiltration capacity (how many bits could have left unseen), with its error. To memory: what entered and left each node. | Compute, memory, the weights. |
| **Inference-only** `verity/protocols/policy/training_detection/inference_only` | The policy: the registered circuit divides into inference blocks that each read few unregistered inputs. | The circuit's description, and from the accounting layer, verified properties of its blocks. From training, as data: how much such a circuit slows training. | Accept or reject. | Values, traffic. |
| **Registration** `verity/protocols/registration` | The protocol that runs once, before any challenge, a protocol because its verifier can reject (the simplest rule: one registration, on day one). The developer sends the registration: the circuit compiler, and commitments to other information such as the model's weights. The hardware is a public parameter, not registration; today's registration still carries it, and its verifier accepts only if each device's figures are its data sheet's and every registered device is accounted for by an enabled subprotocol. It measures nothing itself: it fixes what the other accounting protocols account for. | The registration, the auditor's data sheets, the enabled subprotocols. | Accepted or refused. An accepted registration is what the other accounting protocols, the policy and the whole run's verifier then read. A protocol that calls the proofs passes them the registered circuit, and the proofs read no registration. | How any other protocol works inside. |
| **The whole run's verifier** `verity/protocols/run` | What an auditor runs to decide: the Lean verifier of the whole transcript. No protocol is on top and nothing orchestrates: this is the verifier's algorithm, and it has no logic of its own beyond joining. Remote and onsite are each a list of subprotocols on one registration; it accepts only if every subprotocol accepts and they agree on the commitments, and it keeps the period's account. Its Lean composition theorem (`Verity.SoundnessOf`) covers any composite of the older format (`Core.Protocol`): a prover who adapts across all the subprotocols at once is still held to each one's claim, except with the summed error. A list's soundness from its entries' is stated, not yet proved (section 7). | The public parameters, the hardware among them; the transcript, with registration's outcome and each subprotocol's. | One verdict, and the period's account. | How any one protocol works inside. |
| **The spec format and `build`** `verity/protocols/interface/` | A spec's type (parties, messages, the order), and `build`: the one loop every party of every spec runs, in Lean. | A spec and its public parameters. | Each party's algorithm, and the run's bit as the verifier's function of what it holds. | Any one protocol. |
| **Party, channel, device, protocol, build** `party.py`, `channel.py`, `device.py`, `protocol.py`, `build.py` in `verity/` | The shared interface in Python: an algorithm, what two parties exchange, the hardware description, what a protocol is (its parties and messages, what a placement must meet), and `build`, from the public parameters to the protocol. Beside them: the shared exceptions (`errors.py`), served events (`hooks.py`), a Lean verifier's launch (`lean_process.py`), a free port (`ports.py`) and a network attester's release formats (`release.py`). | Nothing. | Types every protocol uses, and the protocol `build` gives a configuration. | Any one protocol. |
| **Runtime** `verity/runtime/` | Runs any spec's parties, whole or one subprotocol alone, in one process in a test and one process a machine in a deployment: it carries the messages, reads each party's clock, flips its coins, stores what its device keeps, calls its device's functions and writes the transcript. | A spec and a placement. | The transcript. | Any protocol's rules. |
| **Hardware** `calibration/hardware/`, to move to library/hardware/ | One data sheet per GPU, host or server model: what one device can do in a second and what it holds. Each figure names its source and says whether it is a ceiling or a measurement. Data, no code. The auditor brings it. | The vendor's published figures and our own measurements, written in by hand. | Figures a configuration gives as public parameters. Today the protocols take a device's capacity from the registration. | Everything. It never holds a figure the audited device reports about itself. |
| **Library** `library/` | What adapters and benchmarks share and Verity never looks at: `datasets/`, the input datasets a workload reads its circuit's inputs from through one read API, timing a view over one; to come, `circuits/` (every workload circuit Definition) and `hardware/` (the data sheets). | Definitions of datasets and circuits; it may import `verity`. | Records, circuits and figures, to adapters and benchmarks. | Nothing under `verity/` uses it. |
| **Security** `security/` | Lean, in three parts: what each protocol guarantees, written to be read; what ties each guarantee to the verifier's own Lean code; and the proofs. A statement never reads a proof. | The verifiers' Lean. | Guarantees, each with its named assumptions and its open premises; one composition theorem for any list of protocols; and the error budget, each failure chance summed over a week, a month and a year (above 1 it prints "no bound at this period"). | Nothing in the system uses it. |
| **The Lean check and the guarantee record** `tools/`, and one record file beside each Lean package | Has Lean's kernel check every proof again. Refuses a missing proof, an added axiom or a way around the kernel. Records each guarantee's statement and every premise it rests on. | Every Lean file: each protocol's `verifier/`, and `security/`. | Pass or fail, to the check. For each guarantee the deployed system rests on, the open premises still under it, to the dashboard. | What a proof is about. It decides no verdict. |
| **Benchmarks** `benchmarks/` | Each benchmark is one command that records named numbers, each marked measured or modeled. Each benchmark's directory declares its numbers: name, owner, unit, command, and how often it should run. `runs/` holds remote's and onsite's configurations (their subprotocols, adapter and placement, no code) and runs remote or onsite at them. | The system, as a user. | Numbers, in the evidence store. | It never decides a verdict, and nothing uses a benchmark. |
| **The training slowdown** its bound in `security/`, its calculator in `benchmarks/slowdown/` | What an accepted period buys: the least factor by which a training run hidden inside declared inference is slowed. | From the verdict: the policy that held and the compute left uncredited. From `calibration/hardware/`: the data sheets. As stated parameters: the share of hardware that is unregistered, and the reference training run. | The slowdown for a week, a month and a year, with the premises it rests on, to the dashboard. | A model, a value, any protocol's insides. Nothing in the system uses it. |
| **Dashboard** (the team's website, not this repository) | Shows every maintained benchmark's numbers under its owner: value, unit, measured or modeled, the run and commit, and age. The proofs' status sits beside them. | From `main`, read-only: each benchmark's declared numbers and who owns each. From the evidence store: every run's record, the Lean run's included. | The page to its reader, and the same report to every agent. | Verity's code. It never runs a benchmark or Lean, never computes or edits a number, and nothing in the repository reads it. |
| **Tools** `tools/` | The `verity` command and the check. The check runs everything that can fail on one commit: every test suite, the Lean build and its proof audit, and the circuit checker. | A commit. | A verdict for each step: pass or fail, and which test failed. | What a change means. It never trusts a developer's word that something passed, and nothing in the system uses it. |

Who runs what, and who must trust it:

| Runs it | What | Who must trust it |
| --- | --- | --- |
| The developer | The workload, the adapter, every protocol's `prover/` | Nobody. A wrong prover can only get honest work rejected. |
| The developer | The outer prover | The developer, for zero knowledge. |
| The auditor | Every protocol's `verifier/`, in Lean | The auditor. |
| The auditor, on machines the developer does not control | Every protocol's `attester/`, and the challenger in SPOT's `verifier/` and in `run/verifier/`: the challenger, the network attester, the memory attester | The auditor. |

## 5. How the parts depend on each other

An arrow reads "uses". Nothing points upward.

```mermaid
flowchart TD
    bench["benchmarks/<br/>measure and record"]
    hw["calibration/hardware/<br/>data sheets, read by a run"]
    subgraph adapters["adapters/"]
        vllm["vllm/"]
        torch["torch/"]
    end
    subgraph verity["verity/"]
        runtime["runtime/"]
        build["build.py"]
        protocol["protocol.py"]
        party["party.py"]
        channel["channel.py"]
        device["device.py"]
        protocols["protocols/"]
        commitments["commitments/"]
        circuits["circuits/"]
    end
    security["security/<br/>guarantees and proofs"]
    bench --> runtime
    bench --> protocols
    bench -- "public interface only" --> vllm
    bench -. "reads" .-> hw
    bench --> lib["library/<br/>input datasets"]
    vllm --> torch
    vllm -- "workload side only" --> protocols
    torch --> commitments
    build --> runtime
    build --> protocol
    runtime --> protocol
    runtime --> party
    protocol --> party
    protocol --> channel
    party --> channel
    device --> channel
    protocols --> protocol
    protocols --> commitments
    protocols --> circuits
    commitments --> circuits
    security -. "states and proves properties of" .-> protocols
```

Inside `verity/protocols/`:

```mermaid
flowchart LR
    run["run<br/>the whole run's verifier:<br/>remote and onsite"]
    registration["registration<br/>once, before any period"]
    subgraph accounting["accounting layer"]
        pouw["pouw<br/>compute"]
        pous["pous<br/>memory held"]
        poub["poub<br/>memory read"]
        attester["attester<br/>network"]
    end
    subgraph policy["policy layer"]
        io["inference_only<br/>the inference-only policy"]
    end
    subgraph proofs["proof layer"]
        spot["spot<br/>prove a random sample,<br/>bound the rest"]
        recursion["recursion<br/>one outer proof,<br/>and the outer prover"]
        spot_flock["spot_flock<br/>SPOT over Flock:<br/>the audit as one verifier"]
        spot_flock_recursion["spot_flock_recursion<br/>that audit, with recursion"]
        flock["flock<br/>the proof system"]
    end
    run --> registration
    run --> accounting
    run --> policy
    policy --> accounting
    accounting --> proofs
    policy --> proofs
    poub --> pous
    pouw --> registration
    pous --> registration
    attester --> registration
    spot --> flock
    recursion --> flock
    spot_flock --> spot
    spot_flock_recursion --> spot_flock
    spot_flock_recursion --> recursion
```

How a number reaches its reader:

```mermaid
flowchart LR
    R["each benchmark's declared numbers<br/>name, owner, unit, command, how often"] -->|"read from main"| X
    B["a benchmark run<br/>one command"] -->|"records its numbers"| S["the evidence store<br/>every run's record"]
    G["a Lean run<br/>each guarantee and the open premises under it"] -->|"records them"| S
    S --> X["the dashboard<br/>every benchmark's numbers,<br/>the proofs' status beside them"]
    X --> Y["the dashboard agent<br/>the one place to ask"]
```

## 6. The repository at the end state

```text
verity/
  party.py         an algorithm: what a party runs
  channel.py       what two parties exchange: a message and its types
  device.py        the registered hardware: hosts, devices, memory, links
  protocol.py      what a protocol is: its parties and messages, what it needs of the workload,
                   which part of the hardware it accounts for, what a placement must meet
  build.py         reads the one public file a run starts from, and builds its protocol from it
  runtime/         runs any spec's parties: their messages, clocks, coins and what a device keeps; the transcript
  protocols/       each protocol with verifier/ (its Lean verifier), prover/ (with the GPU code it runs) and attester/
    proof/         flock, spot, recursion, spot_flock, spot_flock_recursion: what the other protocols call to prove
    accounting/    compilation first, then compute/pouw, memory/pous, memory/poub, network
    registration/  runs once, before any challenge: the circuit compiler, the commitments to other information
    policy/        training_detection/inference_only, on accounting/
    run/           the whole run's verifier: every enabled subprotocol's verdict as one; remote and onsite
    experimental/  a protocol being tried, which no configuration lists: dither, pearl_c4
    interface/     the spec format and build in Lean, with the shape of every protocol's check, the registered
                   hardware's type and the account, which every protocol's package reads
  circuits/        the circuit language; ops/ holds the circuits a protocol names
  commitments/     hiding commitments, the one hash, signatures, and their GPU code
adapters/
  torch/
  vllm/            on torch/: its compiler, its value acquisition and its completeness tests
library/           what adapters and benchmarks share, which Verity never looks at
  datasets/        the input datasets, one read API
  circuits/        every workload circuit Definition
  hardware/        data only: one data sheet per GPU or host model
security/          Lean: what each protocol guarantees, and the proofs
benchmarks/        every measurement, each one command, each on the dashboard
  runs/            remote's and onsite's configurations, which `verity run` reads, and a run of remote or onsite at one
    README.md      one table: the file, what it shows, its command, how far it runs and is proved
    remote.toml    SPOT, PoUW and the inference-only policy
    onsite_full.toml  SPOT, PoUW, the inference-only policy, the network attester, the memory wipe, PoUS and PoUB
tools/             the verity command, the check, the test harnesses
tests/             the rules of the whole tree, as tests
```

Not in it: `fixtures/` (each file goes beside its reader), an archive directory (deleted), and the team's own platform (`infra/`: our machines, the check's runner, the run recorder, the merge queue that moves `main`, and the agents' messages with their lead registry and message router), which is not part of the system. The team's website with the dashboard is already in the platform repository.

The rules that keep the parts apart. A test enforces each one:

1. Nothing in `verity/` uses `adapters/`, `benchmarks/` or `library/`, or names PyTorch, vLLM or a model. `library/` may use `verity/`.
2. No code uses `security/` or library/hardware/. A run reads the data sheets and passes them in.
3. `runtime/` uses no protocol, and no protocol or adapter uses `runtime/`. Only what starts a run does.
4. `channel.py` uses nothing, and `party.py` and `device.py` use only it. `protocol.py`, `build.py` and `runtime/` use only `channel.py`, `party.py` and each other: the runtime uses `protocol.py`, and `build.py` uses `protocol.py` and the runtime's loop. Any may use a standard-library-only file beside them (`errors.py`, `lean_process.py`).
5. `circuits/` uses nothing. `commitments/` uses only `circuits/`.
6. An adapter may use any part of `verity/` (for PoUW, one call over GPU buffers: "run this matrix multiply"), and holds no commitment, salt, sample, record or verdict code of its own. A protocol never uses an adapter.
7. Inside `verity/protocols/`: three layers, the proof layer, the accounting layer (compute/pouw, memory/pous, memory/poub, network) and the policy layer (training_detection/inference_only), with registration and the whole run's verifier (`run`) beside them, policy on accounting and no protocol on top. The accounting and policy layers use the proofs (flock, with spot and recursion on it, spot_flock on those and spot_flock_recursion on top), and the proofs use neither layer, so they read no registration: a protocol that calls them passes in the circuit, its pieces and the sampling rule. Registration is the base of resource accounting: it uses the shared files and `commitments/` and no other protocol, and the other accounting protocols, the policy and the whole run's verifier read the registration it accepted. Each group is a directory of its own: `proof/`, `accounting/` and `policy/`.
8. A verifier uses no prover code.
9. Nothing uses a benchmark, and nothing in the repository reads the dashboard. A measurement reaches a guarantee one way only: a person writes it into a data sheet with its source, marked as a measurement, and the guarantee takes the sheet as a parameter.
10. The tree above is one file in the repository, and a test fails on anything that is not in it. Both are on `main`. The file also lists the places `main` still holds that the tree does not (one, `infra/`), each with its owner and its day, and that list only shrinks.
11. Outside code uses an adapter through its public interface only. The test is on `main` today, with its exceptions listed (`tests/test_vllm_public_api.py`).

| Written in | What goes there |
| --- | --- |
| Lean | Everything that decides: each protocol's verifier, registration's, whether a configuration is acceptable, the whole run's verdict. And every guarantee with its proof. |
| TOML | Public facts with no logic: a run's configuration, the hardware data sheets. |
| Python and CUDA | What must be fast or touch the world: provers, adapters, sockets and processes. Python restates Lean only where the prover needs speed, and a test holds each such copy to the Lean. A Python copy of a verifier is deleted with its generator and its difftest once the Lean's cases are frozen as a committed fixture or `#guard`s. |

## 7. Where `main` differs today

Each difference's owner and day are in `tests/tree.toml` (its `[[not_yet]]` lines and its dated `[[tree]]` entries) and on the Goals page. A landing that closes a row deletes the row here.

**Files that only change place**

| What | Today | At the end |
| --- | --- | --- |
| The circuits of served kernels | `adapters/vllm/verity_vllm/definitions/`, the circuits a protocol names among them | what a protocol names to `verity/circuits/ops/`, the rest to library/circuits/ |
| The data sheets | `calibration/hardware/` | library/hardware/ |
| GPU code | 64 directories, 30 of them under `benchmarks/` | each protocol's `prover/`, `verity/commitments/`, the adapter |
| The compute audit's cost model, and the commands that run an audit on a served run | in SPOT (`prover/audit/`, `verifier/one_stage/`, `verifier/challenger/`) and `calibration/sampling_plan/`, but the audit commands still load scripts under `benchmarks/` (the proof subprotocol, the network attester's pieces, the one-stage replay, the tampered stagings, the bundle's format), and the demo's orchestration script runs them | SPOT's `prover/` and `verifier/`, started from a demo's configuration. The measured proving costs stay recorded under `benchmarks/` and are handed in as data |
| Registration | The log's Lean and Python, the site entry's check and both difftests are in `verity/protocols/registration/`. The site log's own types (its entries, refusals and digests, and `Site.ofLog`) are still in the interface's `CoreProtocol/Site.lean`; their Python (the log and the site entry's check) is `verity/protocols/registration/verifier/site_log.py` | `verity/protocols/registration/`, a protocol that runs once, over `device.py`'s types. Its Lean is cut out of the interface's package, so it is a code change and not in the two chains of moves |
| The policy's two calculators | `benchmarks/inference_only/` and `benchmarks/slowdown/` | training renames the slowdown one |
| The network attester's developer side | Its serving loop and keys are in `attester/`, which the auditor's device starts. Its developer side hangs off one edge, its scheme's `ATTESTER_PIECE` (`network/scheme.py`'s `launch_attester`, its `Launch.entry`): about 6,800 lines of `benchmarks/network_traces/`, which start the proof drivers in `prover/` on about 4,900 lines of `benchmarks/one_stage/` (`proof_drivers.install`), which rule 9 forbids | network attestation's `prover/` |
| vLLM's scheduler and the advice format, which rule 1 keeps out of `verity/` | The modules that restate the scheduler (the replay step and chain, the compile slices, the cache step, the served rows, tie and statics, the advice check) are in `adapters/vllm/verity_vllm/compiler/`. The advice's format is the adapter's (`pipeline/advice_code/`). Its hiding commitment is `verity/commitments/advice.py`, and the three files of its charge are in `verity/protocols/interface/charge/` (`arith_encode.py`, `charge_chain.py`, `window_charge.py`) | The charge's three stay until network attestation takes the advice through an interface: the trusted tie service reads the format, and the charge is mirrored in network attestation's Lean (`AdviceV1`, `WindowCharge`), so moving it changes a Lean statement |
| The areas of `security/` | named before the carve | each carries its protocol's name, and the accounting area holds one protocol's files |
| Hardware figures | `verity/device.py` holds the data sheets' readers (`load_card`, `load_node`), which read the directory their caller names; `verity` names none | a configuration gives them as public parameters, and nothing under `verity/` reads a data sheet |
| Security figures | computed by directories under `benchmarks/` | not under `benchmarks/`; where they go is not decided |

**Code that has to be written**

| What | Today |
| --- | --- |
| Every protocol has parties | SPOT, PoUW, PoUS, PoUB, network attestation and the inference-only policy declare theirs; the proofs below SPOT and registration don't |
| The messages between workload and prover as one stated list | Function calls and files; 15 files with no settled name or place |
| PoUW's serving code and GPU kernels in one package under `verity/protocols/accounting/compute/pouw/`, reached by one call | The serving code is in `verity/protocols/accounting/compute/pouw/prover/serving/` (12,000 lines), reached by `run_matmul`. The adapter keeps the option with its H1 hooks, the serve loops (`serve_h1`, `serve_tie`), Pearl's row GEMM (`gemm_rows`), H1's commit at acquire, the ncp-v2 replay check and the GPU row-table commit (3,500 lines); the last two still import modules below `serving`. Kernel checks are under `benchmarks/` |
| Benchmarks reach the adapter through its public interface only | Outside code still imports the modules `tests/test_vllm_public_api.py` lists past it |
| Each configuration is one file under `benchmarks/runs/` that `verity run` starts: `remote.toml` and `onsite_full.toml` | The two files are there beside the runs' benchmark (`run.py`, `metrics.toml`, `README.md`). `verity run` resolves both, as dry runs with no party live. Its table writes each file and reads back only the pins, where the file should be the source the code reads |
| Dither and the FP4 variant (Pearl-C4) are protocols being tried, under `verity/protocols/experimental/` | Dither's kernels and circuit are there, and Pearl-C4's scheme, circuit and vectors, research only with no kernel; PoUW's own circuits share its row schemas and word primitives |
| The team's platform is in its own repository, today's `compute-verification/infra` | `infra/`, the run recorder and the agents' guard are in this one until their day in `tests/tree.toml`. The move tool stays, since its maps are this tree's records |
| Python never returns accept or reject, and no Python copy of a Lean verifier stays | Several protocols still decide in Python, and the copies stand with their generators and difftests |
| Each accounting protocol takes the hardware from the public parameters and says which part it accounts for | None does; the Lean folds the hardware from the registration log (`Site.ofLog`) |
| Every protocol is written once, as a spec, and `build` gives each party the one loop over its order | The format and the loop are the interface's Lean (`Spec.lean` and `Build.lean` in `verity/protocols/interface/CoreProtocol/`), and the runtime runs any spec's parties (`verity/runtime/loop.py`). Every verifier's check but Pearl+'s is the last round of a spec whose earlier rounds hand it the commitment and the evidence. The rounds that make the evidence are written for PoUS's run, PoUB's, the memory wipe's, Pearl+'s, the network period's and one run of Flock (`PousVerifier.RunSpec`, `Poub.P2RunSpec`, `MemoryAttester.WipeSpec`, `PouwVerifier.PearlPlus.RunSpec`, the salt's run and the run on it, `NetworkVerifier.RunSpec`, `VStar.FlockRun`). Pearl+'s run on the salt has no evidence: after the sample's coin the prover claims which opened tiles are over their inert-work bound, one run of `over` of PoUW of one matrix multiplication (`PouwVerifier.PearlPlus.MatmulSpec`: the files its tiles open from, then each tile's check) covers the matrix multiplications the sample touches, and the last round publishes the credit at the claim, so its check is two last rounds made of the check's functions, each run once at a small point; the policy's, registration's and every served run are party algorithms written by hand in Python |
| SPOT, the recursion layer and the two lists are specs that import other specs, and Flock's plain run and its zero-knowledge run are specs they import | The two lists are (`Core.Remote.V1.list`, `Core.Onsite.list`: the prover says the statement, which holds each tied value once, as the run's first message, and then there is one run of each subprotocol's spec on it; Pearl+'s run is its own rounds in both, on the salt session of the salt's run, which opens the epoch before the list's run, and so is SPOT's, and in onsite's so are the network period, PoUS, PoUB and the wipe; the policy's entry is a check on a case made before the run), beside the two protocols that join the same cases, which the served period still calls. SPOT's rounds are a spec over any argument system's spec (`Spot.RunSpec`: at each level a commitment, then the coins that sample it; one run of the argument system on the samples). One run of Flock is a spec (`VStar.FlockRun`: the prover's requests, the verifier's coin tree opened round by round, `Flock.Zk.verify` last), on one table, and SPOT over it is `VStar.SpotFlockRun`: one level's coins sample the units that Flock's run proves. Its last round is Flock's check, not SPOT's check of the sampled proof blocks (`VStar.Recursive.Sampled`), which reads the challenger's signed record, so SPOT's entry in the lists is not these rounds: it is `VStar.Recursive.SampledRun`, whose rounds are the registration record, the challenger's signed record of the coins released after it (the auditor's device's answer), the evidence and the blobs, and whose last round is SPOT's check on the case they make. Recursion is a spec over any spec between a prover and a verifier, any commitment scheme and any outer argument system's spec (`Core.Rec.spec`): the verifier holds a commitment where it held a message of the prover's, and each run ends with one run of the outer argument system on the claim that the commitments open to messages the run's check accepts. It runs on toys, with the tree's hiding commitment as its scheme (`Core.Rec.hm96`), and over SPOT on a toy (SPOT's prover reads its own commitment from what it holds, `Spot.RunSpec.own`). Flock's run is not under it: its verifier keeps the coin tree to itself and checks each request, which recursion refuses (`Core.Rec.COINS`). Flock's plain run is a spec (`VStar.FlockPlainRun`: the prover's messages, the coins the verifier flips after each, `Flock.verify` last on the record built from them), and it and SPOT over it (`VStar.SpotFlockPlainRun`) run under recursion with the toys (`Core.Example.recOf`). The served SPOT, the ZK layer and the recursion layer are each their own Python and Lean |
| A party is split into subparties by a layer above the spec | The layer is written (`CoreProtocol/Subparties.lean` in the interface: a subparty is the party in the runs it names, and makes the party's moves there), and the runtime runs each subparty as a role (`verity/runtime/loop.py`). No protocol is deployed through it: a manifest still declares each part as a party of its own (`workers`, `challenger`) |
| `build` returns the protocol and the runtime runs it: nothing orders a period but the algorithms and their channels | `verity.build.build` returns the list a configuration's subprotocols make, as a spec on the one loop (`product spec` hosts it); `verity bench lists remote|onsite` calls it, and `verity run` does not. A served period still runs in the order `run_period` writes (`verity/protocols/run/period.py` and its two lists of steps), each step's body the runner's (`benchmarks/one_stage/served_verdicts.sh`); compilation accepts every circuit, and nothing verifies it |
| Every session's messages go over the runtime's channels | The served sessions of PoUS, PoUB and the memory wipe speak their own bytes over a stream the runtime only carries (`verity/runtime/stream.py`), and the live challenger its own framing (`verity/protocols/proof/spot/verifier/challenger/remote.py`) |
| One transcript: one ordered log, each entry labelled with its subparty, its run and its device's clock reading, which the Lean verifier reads | Four: the runtime's log for each party with its public record (`verity/runtime/transcript.py`), the command's own lines, the live challenger's ledger, and the served run's output directory, the only one the Lean verifiers read |
| No subparty joins verdicts: the one verdict is the Lean verifier's function of the transcript | SPOT's `verifier` joins the subprotocols' verdicts on the runtime (`verity/protocols/proof/spot/verifier/parties.py`) |
| The parties are the prover, the verifier and the attester, and the prover's two in a proof are named the inner prover and the outer prover everywhere | A manifest's and a configuration's party names are subparties' (`workers`, `firewall`, `challenger`, `memory-challenger`), and code, wire formats, Lean and locks keep the older names (`tests/lint/retired_terms.md`) |
| The security model reads the spec: a spec's game is the model's, and each guarantee is stated over it | The game of a spec's order is made of the loop's own functions (`Core.Spec.game`, `security/Properties/Spec/Game.lean`): the prover chooses its moves and when each arrives, and reads only what it holds. Against the honest prover the game's run is the loop's (`honestPlays`), and the model's bound holds at a spec (`secureAt`). Where a list's verdict accepts, each entry's does, and a stated spec's accepts only on the statement the prover said (`listAccepts`, `statedAccepts`): four proved theorems. A spec's soundness is stated (`SoundFor`), and two theorems are proved over it: a sound spec enforces its layer's set (`soundEnforces`), and an entry of a list whose parties are the verifier and the prover, each once, and that uses no id another entry uses, sound for `G` at `δ`, makes the list sound at `δ` for `G` of its run inside the list's (`ListSoundFor`, proved by `listSoundFor`). A tie between two parties' messages at one position goes to the verifier, then the attesters by name, then the prover (`Party.ahead`). No guarantee in a lock is stated over a spec: each is over its own model of its protocol |
| The security model has the auditor's devices as parties, each with a key the auditor pins and its whole signing history | The run's model has the network attester as a party, honest by its definition, with no key or history (`Verity.Interaction.Attester`); the memory attester is no party, and in the compiled verifier's game only the challenger is one |
| A device's figures have one source: the data sheet a configuration gives | Written in two places that disagree (the H200's tensor rate at two clocks) |
| "Registration" names one thing: SPOT's own record of a run takes another name | SPOT's prose, its Lean (`Spot.Docket`), its module (`one_stage/docket.py`) and the names it alone defines call it the docket. Its Python still calls the docket `registration` where the name is one other lanes' functions share (`rows.registration`, `network_attester_rows.registration`, the network attester service's). Its CLI flags and subcommands (`--registration`, `--window-registration`, `weights-registration`, `public-registration`), file names, formats and keys keep the word: they are wire words that scripts and records already carry |
| The circuit checker is handed the served circuits and names none | It names them |
| The compiler cuts a period's circuit into pieces wired to each other | For the configurations' model the pieces are wired only where the eight GPUs combine results, so the audit's second round runs over a stand-in |
| A wire that crosses a block boundary has one commitment, which every block reading or writing it shares | Each block commits its own rows, and a wiring check (`HmLinks`) ties them only where an audit's case names a wiring; an accept without one covers each sampled block on its own inputs |
| SPOT has one form, with levels the auditor fixes before any coin: one level the basic form, two the default | SPOT's Python runs one stage (`verifier/one_stage/`) and refuses a two-stage docket by name; the Lean's two-stage form is separate code, and no two-level audit is accepted in Lean |
| Each deployed guarantee is an instance of a layer theorem (session, sampling, recursion, the composition), for soundness and for zero knowledge | Most are proved on their own |
| The ZK, sampling and recursion layers are each a generic compiler, generic in the argument system and the circuit type | Flock over Boolean circuits is the one instance |
| Every kernel the serving settings run has a circuit held to the kernel on an H200 | Three of five on `main` (the cache's write and both its reads) |
| Every kind of piece in a request has a statement the Lean verifier accepts | 111 of the plan's 1,272 kinds (5 on Boolean versions only) by a stored record; the other 1,161 have none; `cover_count.py --card` checks its kinds |
| The proofs' status on the dashboard: guarantees fully proved, open premises per lead | Printed by the Lean check only |
| Every area of `security/` has a lead | 826 of its 4,816 files fall to lean because no lead claims them |
| A memory-read session is proved in zero knowledge | Each span's openings go to the verifier as they are |
| PoUS's setup is a proof about the store | Its verifier reads the whole store |
| PoUS's session is checked inside a proof | Its verifier reads the memory attester's signed record as it is: for each round, which block was asked, when it was sent and answered, and the block's SHA-512 digest. It also reads a table of every block's digest. A digest hides nothing from someone who holds a candidate block |

## Documentation

- Specifications: the [program format](verity/circuits/PROTOCOL.md), the commitment scheme ([frame-v3](verity/commitments/frame_v3/PROTOCOL.md)), the protocols, stated in Lean (`security/`) with each one's README as its architecture on one screen (`README.template.md`), and Flock's verifier, stated in Lean (`verity/protocols/proof/flock/verifier/`), with [its outline](verity/protocols/proof/flock/prover/agreement/README.md).
- Each subprotocol's README; [AGENTS.md](AGENTS.md) for contributors (the map, the rules, how a change lands).
