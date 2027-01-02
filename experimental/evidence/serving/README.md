# vLLM serving as one program

Can the new language describe vLLM's serving loop before the scheduler's decisions are known? [`scheduler.py`](../../../adapters/vllm/verity_vllm/mirror/scheduler.py) writes the scheduler and token loop as one program and saves it in [Core's format](../../verity/circuits/README.md#saving-a-program). Lean loads the file with `Program.deserialize`. Advice comes from a recorded run, and the unrolled circuit is compared with the rows vLLM ran.

Python only builds the program. [`frontend.py`](../../../integrations/program/verity_program/frontend.py) turns ordinary functions of wires into definitions, and never reads, checks or runs one. [`Gates.lean`](Serving/Gates.lean) says what each gate number means.

The five larger runs keep model kernels opaque, so they check which operations ran and what they read. A sixth, smaller run [computes the model too](#the-model-too). Asynchronous scheduling, priorities, speculation with a draft model and distributed execution are not expressed. [Random sampling](#random-sampling), [top-k and top-p](#top-k-and-top-p), [penalties](#penalties), [a least number of tokens and logit bias](#least-number-of-tokens-and-logit-bias), [log probabilities](#log-probabilities), [min-p](#min-p), [parallel sampling](#parallel-sampling), [bfloat16](#bfloat16), [prefix caching](#prefix-caching) and [n-gram speculative decoding](#speculative-decoding) are, with the tiny model.

## What is checked

- **One file, runs of different lengths:** the file depends on the engine's settings and a fixed capacity, 32 steps unless they say otherwise. The same bytes serve a run of 10 steps and a run of 7. Prompts, lengths, stop tokens and arrivals are inputs.
- **Schedule:** the program computes which requests run, how many tokens each gets and the row order. The trace supplies arrivals, lengths and stops, and the recorded rows it is compared with.
- **Row order:** compared in the model runner's own order, as recorded. The rule is vLLM's: a new request takes the lowest free row, and the last row fills any gap left. It costs no advice.
- **Gate order within a row:** token by token, then layer by layer. vLLM batches tokens and runs layer by layer, so this order is our convention.
- **Named calls:** the recorded steps, rows, tokens and layers are exactly the program's calls with those names. A layer is found in the unrolled circuit by step, row, token and layer. Core's static index refuses branches, so finding one without unrolling is not possible yet.
- [`Decode.lean`](Serving/Decode.lean) expands short advice to one decision per reached test. Core's `unroll` reconstructs the circuit. Replay compares the decisions with the trace. [`Program.execute_of_unroll`](../../security/Proofs/Unroll.lean) applies regardless of how the decoder chose them.
- **Stop positions:** [`Stops.lean`](Serving/Stops.lean) supplies one position per request in place of one bit per generated token. That the positions recover each run's word is checked on the recorded runs, not proved in general.
- [Core traversal](../../verity/circuits/Traversal.lean) caches bounded wire bundles. The [advice decoder](Serving/Speed.lean) uses the same traversal and proves agreement with decoding over the full graph.
- **Size:** about 4 kB for the recorded runs, and 13 kB for 256 requests, 131,072 positions, 80 layers and a million steps. The large file is loaded, not run.

These runs test that the program describes vLLM. What a verifier must check about a sampled computation is a separate question.

## The model too

[`model.py`](../../../adapters/vllm/verity_vllm/mirror/model.py) traces the model vLLM loaded with PyTorch's exporter: one token through `forward`, with each layer's cache as an input, and `compute_logits` separately. [`loops.py`](../../../adapters/vllm/verity_vllm/mirror/loops.py) finds layers whose operations, shapes and wiring are the same and keeps one copy of each. [`from_torch.py`](../../../adapters/vllm/verity_vllm/mirror/from_torch.py) turns the result into float32 gates, and [`scheduler.py`](../../../adapters/vllm/verity_vllm/mirror/scheduler.py) calls it for each token. None of them knows about particular models.

The recorded run `tiny` is a random Llama small enough to compute in full: two requests, three layers, 16 wide with two heads, 13 tokens over 5 steps, with a prompt split across steps. Lean computes all 165,912 gates. The 208 numbers of vLLM's last hidden states and its 448 scores match bit for bit, and so do its 7 sampled tokens and its rows. The program is under 9 kB, and its weights are inputs.

- **Loops:** a layer that differs in any operation or shape is written out. vLLM's first layer usually differs, because the others begin by adding what the layer before left over. Forty layers take about 1 kB more than four.
- **Advice:** the sampled tokens, and in models with experts the experts each layer chose. The program learns each number bit by bit after computing it, so a wrong one doesn't match. A token takes log2 of the vocabulary, rounded up. A processed token takes, for each expert layer, the experts per token times log2 of the number of experts, rounded up.
- **Kernels:** vLLM's C++ kernels round in their own order, so these runs replace them with [`fixed_order.py`](../../../adapters/vllm/verity_vllm/mirror/fixed_order.py). An operation without a stated order is refused. This says nothing exact about the C++ kernels, or about a GPU's.
- **What is shared:** attention and experts are one function each, run by vLLM and traced. Their arithmetic is then written twice, as Python for vLLM and as gates for the program. A mistake in the shared function would be in both, and only a comparison with vLLM's own kernels would show it.
- **One trace, any cache length:** the length is a wire, up to a fixed capacity, and the program loops over the entries in use. An operation the translator does not know is refused.
- **`exp`, `tanh` and `log`:** the C library's, so their last bits can depend on the machine. [`Arith.lean`](Serving/Arith.lean) treats each as one gate, like every float32 operation. `erf` is written as gates from a formula good to about 1e-7.

## Accounting inside vLLM

There are two ways in, and neither changes a file of vLLM's:

```python
model = VerityVLLM(engine_arguments, Room(requests=5), gate=TickGate(tick, hold_s=60))  # network: when a request starts
model = VerityVLLM(engine_arguments, Room(requests=2), linear=BOTH)                     # compute and memory: what a layer computes
model.program                            # fixed before anything is served
run = model.serve(requests, verifier)    # verifier(step, answers) gives a step's fresh words
run.inputs, run.outputs, run.advice      # of the program
run.materialize(run.kernels()[:3])       # the values at the edges of any kernel calls
```

The last four lines are all Verity relies on ([`execution.py`](../../../integrations/program/verity_program/execution.py)). JAX training has them too ([`training.py`](../../../integrations/jax/verity_jax/training.py)).

[`example.py`](example.py) serves a tiny bfloat16 Llama five ways, and Lean runs each program: vLLM's tokens, hidden numbers, scores and answers, and the values at the edges of 48 kernel calls of each run, agree bit for bit. `EVERY=1` compares all of a run's kernel calls.

- **Composition:** [`accounting.py`](../../../adapters/vllm/verity_vllm/mirror/accounting.py) writes a layer with both protocols as one function of three kernels. vLLM runs that function, installed once through its registry of quantization methods, and the program is traced from it.
- **Kernels:** only these have two descriptions, a fast one and a program. The programs of the read and the multiply are the constructions' own, saved from Lean by [`Supplied.lean`](Serving/Supplied.lean). Only their gates are exchanged: the read keeps its 16-bit words, and the multiply runs on float32 numbers.
- **Forced read:** vLLM keeps the layers' weights encoded. Each step decodes them once and answers a digest of each encoding. No layer holds its weights.
- **Forced multiply:** each step's challenge makes noise, which masks both operands of every multiply. The layer answers with the masked product and takes the masks off to go on.
- **Network:** [`network.py`](../../../adapters/vllm/verity_vllm/network.py) puts accounting's own gate in front of vLLM's scheduler, through the setting for the scheduler's class. A request starts once the registered clock passes its certified release. The program has the same clock and takes the releases as inputs, so when a request reached the server is in neither its inputs nor its advice. Three deliveries of the same releases give the same case.
- **Late challenges:** a challenge is an input that only its own step reads. Another challenge at step 3 changes both protocols' answers at step 3 and none before. This is tested on the run, not proved, and nothing here shows when a real challenge was sent.
- **Materializing:** vLLM computes a token again from the closest copy of its cache, here one every second step. The copies are of vLLM's own attention. A model with other layers is computed again from the request's first token.

[`stock.py`](stock.py) puts the same additions into vLLM as it comes: compiled by Inductor, with prefix caching. All 12 layers answer each challenge and no token changes, and four deliveries of the same releases give the same batches. vLLM's own kernels have no program yet, so Lean does not check these runs.

What this is not:

- **Not secure.** The noise comes from a 16-bit generator, the read's key from a fixed seed and its digest is linear. One left mask serves every row of a step.
- **The multiply's theorem does not carry over.** The constructions prove it for arithmetic without rounding. In float32 the masks do not cancel exactly. Here every number vLLM kept in bfloat16 came out as without accounting, but that is this run, not a guarantee.
- **The read's theorem does.** Its words are 16 bits, as there, which is why other number formats are refused.
- **Outside both protocols:** the cache of keys and values, the embedding, the layer norms and the scores' matrix.
- **Not expressed together with accounting:** prefix caching, speculative decoding, log probabilities, layers that keep a state between tokens, and DeepSeek's compressed attention, which multiplies its cached entries again for every later token. `VerityVLLM` refuses them.

## Any model

[`harness.py`](harness.py) tries every text generation model in vLLM's registry: 125 names, 113 implementations. Each gets a tiny random configuration and serves one short request on the CPU with the kernels above. It is then traced, translated and run in Lean with the scheduler, and its hidden states, scores and tokens are compared with vLLM's bit for bit. 119 names, which are 107 of the implementations, are exact. Where a model's published configuration is in [`configs/`](configs/), its settings are kept and its sizes shrunk. If that does not run, the survey tries the class's defaults and keeps the better result. A setting the published configuration leaves to the model's own code, such as `rope_theta`, gets a plain value when vLLM asks for it. Five have no configuration to be had: NemotronHPuzzle and MistralLarge3 take that of the model vLLM builds with the same code, and Plamo3 and two of Pangu's take a small value for each setting vLLM's code names. For those three the settings are therefore ours, not the published model's. Models that also read images run in vLLM's text-only mode. [`recorded/models.json`](recorded/models.json) has each result, with its size, its advice and what stopped it.

- **Compressed attention:** vLLM computes a row of several tokens and a row of one by two routes that round differently, as in DeepSeek-V3. Both are traced, and the program picks one by the row's length. vLLM runs this attention inside an operation of its own, which [`fixed_order.py`](../../../adapters/vllm/verity_vllm/mirror/fixed_order.py) has to enter separately.
- **Sparse attention:** GLM-5 and DeepSeek-V3.2 score every cached entry and read only the best. vLLM has kernels for this on GPUs only, so [`sparse.py`](../../../adapters/vllm/verity_vllm/mirror/sparse.py) supplies them on the CPU, and these runs compare the program with vLLM running those. The rounding to 8-bit floats is checked against PyTorch's. Every token takes the sparse route, as on Intel's GPUs. On NVIDIA's, vLLM reads a short prompt whole, by a route that rounds differently.
- **Choosing experts by sigmoid:** vLLM's CPU code only has softmax, so `fixed_order.py` follows its GPU kernel, for models such as MiniMax-M2.
- **Sliding windows:** each layer's cache holds at most its window. A layer whose window is shorter than the capacity gets its own count of entries in use, so Mistral and Gemma 2 run with windows of 4.
- **Size:** a few models take minutes in Lean, and need a larger `SURVEY_SECONDS`. The slowest, two of Granite's expert models and BailingMoeV3, took 13 to 16 minutes with four models at once.
- **Shared caches:** a layer that reads another's cache, as in Gemma 3n, keeps none of its own.
- **Layers with a state:** Mamba, linear attention and short convolutions keep numbers of one size in place of a growing cache. [`recurrent.py`](../../../adapters/vllm/verity_vllm/mirror/recurrent.py) states each kernel for one token, starting from zeros at a request's first, and both prompts and generated tokens use it. vLLM then puts rows that generate before rows that read a prompt, and so does the program. The recorded run `state` is a tiny Jamba with six overlapping requests, where a finished one's state must not leak into the next.
- **Attention by chunks of positions:** vLLM's Triton kernel lets a token read the chunk of positions it is in and some chunks before. The same mask is stated here, and tested on Rnj1 with chunks of 3, because its published configuration uses none.
- **Kernels vLLM has only for GPUs:** [`stand_ins.py`](../../../adapters/vllm/verity_vllm/mirror/stand_ins.py) has plain versions, one token at a time, of the kernels for gated norms, delta rules, linear attention and experts that do nothing. Keys and values of two widths, and attention sinks, are in `fixed_order.py`. For these models a match shows that the program is right about the model with those kernels. It says nothing exact about what a GPU gives.
- **Hyper-connections:** GLM-5.3-Flash carries several streams from layer to layer and mixes them with weights made doubly stochastic by a few rounds of scaling. `stand_ins.py` has vLLM's kernels for these too.
- **Sparse attention that reads everything:** MiniMax-M3 reads its 16 best blocks of 128 entries, and GLM-5.3-Flash its 2,048 best. Up to 2,048 tokens neither leaves anything out, so the program has ordinary attention there and no choice of blocks or entries. A longer capacity is refused, because the choice is not mirrored.
- **A limit inside experts:** vLLM's CPU experts ignore a model's `swiglu_limit`. `fixed_order.py` applies it as the GPU kernels do.
- **Overlapping requests:** the saved survey serves one request alone. `harness.py MODEL` then serves three through `VerityVLLM` that share two places, with a prompt split across steps. All 41 models tried match, among them Llama, Mixtral, Mamba 2, Jamba, GLM-5.3 and MiniMax-M3.
- **The six names not exact:** DeepSeek-V4, Qwen4 and Inkling (two names) are built from kernels vLLM has only for GPUs, their attention, caches and routing among them, so a version for the CPU would be a model of our own. In HrmText a prompt's tokens attend to later ones, and the program computes one token after another. LongCat-Flash-Lite needs vLLM's second model runner, which refuses to start without Triton's GPU compiler.
- **Tiny models hide things:** windows longer than the 16 tokens used here, other number formats and real kernels are not tested.

## On a GPU's kernels

The programs above use kernels with a plain, stated order. [`gpu.py`](../../../adapters/vllm/verity_vllm/mirror/gpu.py) puts a GPU's kernels in their place: the library's circuits, chosen by the card, vLLM's mode and the shapes of each call, never by the model. vLLM computes each call with the library's reference, which is written apart from the circuit, and the program holds the circuit itself as gates on bits. The rules cover vLLM's batch-invariant mode on an sm_120a card, because there no kernel's arithmetic depends on which requests share a pass.

[`on_gpu.py`](on_gpu.py) runs every model of the survey this way, in bfloat16. It names the calls that no rule covers, and with `--run` compares each model that has all its kernels with vLLM, bit for bit: the hidden state and scores of each token's pass, then the tokens of the whole serving program. A small C program runs the gates, and `--lean` runs them in Lean as well. [`recorded/kernels.json`](recorded/kernels.json) has the results. 39 names have every kernel, among them Llama, Mistral, Mixtral, Qwen 3 and GLM-4, and all 39 match. 77 more run with some kernels missing. The other nine do not run in this mode, and three of those are exact with the plain kernels: BailingMoeV2_5, KimiLinear and LongCat-Flash.

- **What this shows:** the program is the one these circuits make. It is not a run on a GPU. Many of the circuits were checked against recordings of a card. Some were not, such as FlashAttention on sm_120 and the NeoX rotation.
- **What is missing most:** a root-mean-square norm written in PyTorch, as in Gemma and Cohere, the 32-bit product of a router, and a layer norm. Each is all that five names lack, and the three together would complete 16. Batched products, which compressed attention uses, are missing from 39 names.
- **GLM-5.3** cannot run in this mode, because vLLM has no sparse attention in it. Its real kernels are those of an sm_103a card in the default mode. [`real_step.py`](real_step.py) takes one step of the published settings with seven layers, as the older adapter plans it, and translates each kernel and compares it with the library's original gate by gate. All 53 are the same. 51 were translated at full size. The other two, the embedding table and the scores over 154,880 tokens, ran out of memory. Products, attention, the indexer's scores, gathers, the embedding and the experts have too many inputs to compare whole, so they were compared at smaller sizes, which [`recorded/real-step.json`](recorded/real-step.json) gives. This checks each kernel, not a run of the model. In that mode some kernels depend on how many rows share a pass: the router, the splits of sparse attention and the linear layers. One program for every schedule therefore has to choose among them by the row count, which is not built yet.

## Random sampling

The recorded run `sampled` is the tiny Llama again, with three requests: one sampling at temperature 1.3 from vLLM's generator, one at 0.8 with its own seed, and one greedy. vLLM draws its noise from PyTorch's generator. Here the noise is an input, one row for each sample, and the program computes each token as vLLM's sampler does: the first largest softmax(scores / temperature) / noise, or the first largest score at a temperature under 1e-5. All 11 tokens match, and so do the hidden numbers and scores.

- **The generator is not described.** Deriving the noise from a seed means describing PyTorch's generator and its exponential transform, which is left for later.
- **vLLM on the CPU:** a request with its own seed fails when its prompt is split across steps ("CPU Generator does not use offset"), so the seeded request's prompt fits in one step.
- **Not yet:** top-k, top-p, min-p, penalties and logit bias.

## Top-k and top-p

The recorded run `cut` is the tiny Llama with four requests: one with a top-k of 5 and a top-p of 0.6, one with only a top-k of 3 and its own seed, one with only a top-p of 0.35, and a greedy one. vLLM's sampler on the CPU runs as it is, with its sort, softmax and running sums in a stated order. The program keeps a score unless k others are larger, then sorts the row from the least, takes its softmax and running sums in that order, and drops each place but the last whose sum is at most 1 - p, as vLLM does. The 11 tokens drawn with a cut match bit for bit. Of equal scores, the program sorts the first first; vLLM leaves their order open, which changes nothing unless the cut falls between them.

## Penalties

The recorded run `penalized` is the tiny Llama with three requests: a greedy one with a repetition penalty of 1.5 and a frequency penalty of 0.4, one drawing at random with a presence penalty of 0.9, and a greedy one with none, which repeats itself. Before it samples, the program finds for each token of the vocabulary whether it is in the request's prompt and how often the request has made it, from the request's tokens by position, and changes its score as vLLM's sampler does: multiplied by 1 / repetition if positive and by repetition if not, then less frequency times the count and less presence if made. The 17 tokens match bit for bit.

## A live server

`VerityVLLM.listen()` runs vLLM's own HTTP server on the engine in this process ([`live.py`](../../../adapters/vllm/verity_vllm/mirror/live.py)). [`live.py`](live.py) sends it six requests from six clients: chat and plain completions, random and greedy, sharing a prompt longer than a cache block, one with a stop token of its own, one with a stop string, and one whose client hangs up. They made two runs of one program, which was fixed before the server listened. Lean gives every token, hidden number and score of both.

- **Runs:** the program holds a number of requests and steps. When the next request might not fit, the engine finishes what it has and starts a new run with an empty cache. Clients wait and see nothing else.
- **Refusals:** a request the program does not express gets HTTP error 400 with the reason, and never reaches the engine.
- **One process:** vLLM's server usually keeps its engine in a process of its own. Here it is a thread. This changes when requests arrive, and nothing about what is computed.

## Requests that leave

A request may leave before it finishes, because its client hangs up or a stop string ends the reply. Only the server knows of either, so who leaves before which step is an input, like who arrives, and costs no advice. The request gives back its cache blocks, but for those another running request holds. A program has this unless `Room(leave=False)` leaves it out.

In the recorded run `leaves`, one request leaves while it runs, one part way through its prompt, one while it waits, and one before the step it arrives for. A fifth takes the room they leave. vLLM's usual server may also drop a request in the middle of a step, and lose that step's token. Here it always leaves between steps.

## Stop tokens

A request has as many stop tokens as the program has room for, its model's end-of-text tokens among them. Whether a sample is one of them is one test, so several cost no more advice than one. In the recorded run `ends`, one request stops on the third of its tokens, and another is kept from its own until it has made five.

## Least number of tokens and logit bias

The recorded run `processed` has three greedy requests. The first asks for at least six tokens, and would otherwise stop after four. The second has a bias of -5 for one token and 3 for another. Before penalties, the program adds each token's bias, where it has one, to its score, and while a request has made fewer tokens than its least, its stop tokens' scores are minus infinity, as vLLM's built-in logits processors do. The 17 tokens match bit for bit. The program has 395460 gates.

## bfloat16

A model served in bfloat16 holds each bfloat16 as the float32 it equals. Each operation that makes a bfloat16, but for those that only move numbers, rounds each entry to the nearest bfloat16, ties to even, as PyTorch's CPU kernels do; a conversion to float32 is free. The stated kernels in `fixed_order.py` compute on a bfloat16 as a float32 and round their result once. The recorded run `bf16` is `sampled` served in bfloat16: its 48 outputs and every layer's numbers match bit for bit, with 306871 gates. Its tokens happen to be those of the float32 run, but the float32 program's layer numbers disagree with vLLM's. `SURVEY_DTYPE=bfloat16` runs the survey in bfloat16: [`recorded/models-bf16.json`](recorded/models-bf16.json) has it for the 119 names exact in float32, and 117 are exact in bfloat16. In BailingMoeV2.5, vLLM keeps a linear attention's state in float32 within a step and rounds it to bfloat16 between steps, and the program rounds it after every token. LongCat Flash does not run: a multiply in its router meets one operand of each type, and why is not known.

## Parallel sampling

vLLM makes a request with n samples into n child requests, which arrive together and are scheduled as any other. So the program needs nothing new: the children are n requests with one prompt. The recorded run `parallel` gives vLLM its second request with n = 3, drawn at temperature 1.3, between two greedy ones. `record.py` names each child's slot after its parent's. All 80 outputs match bit for bit, the three children's different tokens among them. The program has 446125 gates.

## Min-p

The recorded run `min_p` draws three requests at random with a min-p of 0.3, none and 0.1, the last with a top-k and a top-p too, and one greedily. As in vLLM, the min-p comes after the temperature and before the top-k and top-p: a token is dropped where its softmax is less than the largest softmax times the min-p. vLLM's min-p is run with its softmax in the stated order. All 22 tokens match bit for bit. The program has 1025348 gates.

## Log probabilities

The recorded run `logprobs` asks vLLM for the log probabilities of three requests, greedy and drawn: for each sampled token, its own, its rank, and the three likeliest tokens with theirs. As vLLM does, the program takes them from the raw scores, before any processor or penalty: a log softmax, in the order `fixed_order.log_softmax` states, which vLLM's sampler is run with too. The rank counts the tokens at least as likely, and of equal ones the first is the likelier. Each sample's record goes in a ring that is an output of the program. All 432 outputs match bit for bit. The program has 286355 gates.

## Speculative decoding

The recorded run `spec` is the tiny Llama with vLLM's n-gram drafts: up to two, from a match of one or two tokens, and greedy sampling. After a request samples, the program finds its drafts from its tokens alone, as vLLM's `NgramProposer` does: the longest n-gram at the end that also starts earlier, the earliest such, and the tokens after that one. They need no advice. The scheduler grants a request its drafts as more tokens to compute, as far as the budget and the longest request allow, and drops the rest. The row computes them all, then samples after the last known token and after each draft in turn: while the sample is the next draft, the draft is accepted. The first sample that differs, or the one after the last draft, is the next token. What was computed for the drafts not accepted is forgotten, as vLLM rolls back its computed count. A stop token among the accepted ones ends the request there.

The 15 tokens, every hidden number and every score match bit for bit. Of the 5 drafts vLLM scheduled, 1 was accepted. The program has 408784 gates. Random sampling with drafts is not expressed: vLLM's rejection sampler then draws again.

## Prefix caching

The recorded run `prefix` is the tiny Llama with vLLM's prefix caching on, blocks of 32 and room for four. Its second request starts with the first's first 32 tokens and arrives while the first runs. Its third starts with the same 33 and arrives after both have finished. vLLM computes 49 tokens of the 112 known, and so does the program: at admission a request finds the longest run of full blocks that another request has hashed, up to one token short of its known ones, starts after them and reads their entries. A found block no running request holds comes back from the free queue, and a leaving request keeps the blocks another running request holds. The tokens, hidden numbers and scores match.

- **Blocks are compared, not hashed.** vLLM compares hashes of the blocks' tokens. The program compares the tokens, which is the same unless two blocks' hashes collide.
- **What the program covers:** it keeps counts of blocks, not vLLM's queue of free blocks. So it covers runs where no request is preempted and no block that was freed is taken again. Requests that arrive together may share a prefix: the later row reads what the earlier one computes in the same step, as in the second live run. An output says whether the run was one of those.
- **Not yet:** sliding windows with prefix caching, and runs that need the queue's order.

## Run it

There are two things to run, and they answer different questions.

**Does it still hold?** [`check.py`](check.py) checks the invariants, each once, on recorded runs. It needs Lean but not vLLM, and takes about half a minute on four cores. Run it before every push:

1. The program computes what vLLM did, bit for bit, with accounting in it, and its advice alone gives the circuit.
2. A step's challenge changes that step's answers, and nothing before it.
3. Under network accounting the batches follow from the certified releases.
4. A wrong bit is caught, and so is wrong advice.
5. The program is fixed before the run: one file serves runs of different lengths.
6. The accounted kernels in the program are the constructions' own programs.

```bash
lake build serving serving-model serving-supplied program-values
python3 evidence/serving/check.py
```

**How far does this model get?** [`harness.py`](harness.py) is for iterating. Name any model in vLLM's registry, and it serves a tiny one, traces it, runs the program in Lean, and says which step it reached and why it stopped. Nothing has to be written for a model first. Llama takes 70 seconds. It needs vLLM built for the CPU:

```bash
python3 evidence/serving/harness.py LlamaForCausalLM
```

A new model is not a reason for a new check. Its result goes in `recorded/models.json`. Add to `check.py` only what must hold for every model.

Each feature of vLLM described here has a recorded run. `check.py prefix` replays one, and `check.py all` replays them all, which takes minutes. Do so after changing the scheduler's program or the translator. `run.sh` builds the runners, audits the theorems' axioms and checks the invariants, and `run.sh all` replays the recorded runs too.

`serving-ops` measures single operations over Core’s Boolean basis, such as reading one row of a table or stopping early, and checks their results. `state.py` measures how much earlier state one step reads.

## The recorded runs

`recorded/*.json` come from [`record.py`](record.py): vLLM `d9105ea8001e0a6d77a96327d17515bb5791fb36` built for the CPU, and a random Llama. Those that compute the model are served through [`VerityVLLM`](../../../adapters/vllm/verity_vllm/integration.py), and the rest by the same code with vLLM's own kernels. `record.py again` writes their programs.

To run the models on a GPU's kernels, run `on_gpu.py OUT.json --run`, which takes about 40 minutes. `real_step.py OUT.json` takes six.

To survey every model, run `harness.py --save OUT.json` the same way as `record.py`, after building `serving-model`. It takes about eight minutes on four cores.
