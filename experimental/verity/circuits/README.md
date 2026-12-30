# Circuit descriptions

A [circuit description](Description.lean) lists gates in dependency order. A gate either receives an input or applies an operation to earlier gate outputs. The operation family fixes the available operations and their arities. Verity uses Boolean values. The trace assigns a bit to each gate. [Evaluation](Evaluation.lean) proves that the input bits fix the correct trace for a given gate evaluator.

[Programs](../README.md#writing-a-program) describe computation before the inputs are known. For a closed bit program `F`, `F.execute x` returns a circuit and its trace. The circuit records the tested wires and the output wires, preserving order and repetition. The trace assigns their values.

* [Unroll one path](ProgramCode.lean) with `F.unroll a`. Supply a bit for each reached test. Both execution and unrolling use `runWith` and retain the gates computing each condition. [The correspondence theorem](../../security/Proofs/Unroll.lean) specifies exactly when a candidate pair represents execution on a given input.
* [Compile a fixed circuit](Dataflow.lean) for all inputs of a graph without interactive ports. A conditional emits both arms. One inverted selector serves every output, each of which costs three additional NANDs.

[Program descriptions](ProgramCode.lean) encode NANDs, input and output ports, conditionals and scans. They name wires and reusable bodies. The [circuit codec](Codec.lean) below encodes the resulting gates explicitly.

## What a proof exposes

[Append](Growth.lean) grows a circuit and keeps all earlier outputs. [Compose](Composition.lean) uses the same wiring and exposes only the second circuit’s outputs. Either can use the same gate several times. The first inputs of the second circuit are wired directly to the chosen gates of the first. Its other inputs remain available, for example for private randomness.

For a circuit and a requested output vector, `Satisfiable` asks whether any input produces that vector. `compose_iff` proves that a composed circuit is satisfiable exactly when both circuits have evaluations agreeing on every shared wire and the second produces the requested vector. The construction must fix the wiring and requested outputs. Privacy of the proof transcript is a separate property.

## How a path gets its meaning

A circuit description gives each gate its operation and ordered sources. Its optional `parts` tree groups selected operations and outputs. A [query](Query.lean) chooses a child at each level and must end at a leaf. Core checks the selection and derives its external inputs from the wires, retaining every repeated read. The author supplies no input list or custom lookup procedure.

The compiler, map and scan use [one layout](Repeat.lean). With $u$ primary inputs, operation $j$ has path `[j]` and result gate $u+j$. A query returns its operands in port order and that result, even if the enclosing circuit never returns it. For example, in a [conditional with three inputs](../../evidence/Examples/Rounds/Dataflow.lean), the two arms produce gates 3 and 4. Path `[2]` reads gate 0 twice to compute its inverse at gate 5. Paths `[3]` and `[4]` produce gates 6 and 7. The final NAND at `[5]` combines them into gate 8.

[Appending](Growth.lean) puts the earlier circuit under `[0]` and the later one under `[1]`. For instance, in [Projection](../../evidence/Examples/Projection.lean), `[1,0]` and `[1,1]` are distinct products whose right inputs refer to the same gates. Changing a sampling partition leaves those references alone.

## How SPOT selects a block

A [partition](Partition.lean) assigns a gate to a stage-one block and a stage-two block within it. A gate outside the assessed portion has no assignment. The union of a parent's children gives the parent. Each gate has at most one assignment, so the children are disjoint. Coverage of the intended work is a separate claim.

For consecutive groups of $w$ operations, child $k$ of parent $b$ is exactly operation $bw+k$ by [`Repeat.grouped_child`](Repeat.lean). [`Names.operation`](../../security/Proofs/Protocols/SPOTSoundness.lean) proves that a statement naming this path and the intended commitments exposes every required input and output. The [test](../../evidence/Examples/Rounds/Batch.lean) queries the last operation of a two-million-operation scan directly. A general partition may need a separate index for efficient lookup.

## Moving a declaration between languages

[CircuitCodec](Codec.lean) writes a description directly as compact UTF-8 JSON with no whitespace. A circuit without branch tests uses `[1,gates,outputs,parts]`. A circuit with tests uses `[2,gates,outputs,parts,tests]`, where `tests` is a nonempty list of wire indices in test order. Positions start at zero. An input gate is `null`. An operation is `[code,sources]`, with each source strictly earlier than the gate. The construction fixes the numeric codes and valid arities. Renaming Lean declarations leaves the encoding unchanged.

The parts tree uses `null` for an empty position, `[operations,outputs]` for a leaf and `[children]` for a group. Each list contains gate IDs. The decoder checks addresses and canonical bytes. The protocol must still check which operations and wires those addresses name.

Both encodings expand every gate and leaf. A compiled graph now includes its operation paths, so its bytes and digest can differ from a previously compiled description with empty parts. Old descriptions keep the paths recorded in their bytes. Regenerate dependent commitments when changing a declaration.

The [simulated vLLM example](../../evidence/vllm/epoch.py) exports four steps of the toy attention computation. The operation codes are 1 for a rotation table read, 2 for a cache copy and 3 for the toy attention sum. The latter takes a query and one or two cache words and adds the query to the first cache word modulo 65536. Each root call retains its node position. Lean [derives the replay requests](../../evidence/vllm/Run.lean) from this declaration before reading values. The example covers the declared slice only. It supplies no evidence about unrelated kernels or the origin of the input table.

## A shared example with Training

From the directory containing `check.sh`, run this with Python 3.10+ and its standard library.

    python3 evidence/check-weights.py < evidence/weights.json

To regenerate this file and compare it with the checked-in example, run `TRAINING_PAGE=1 bash check.sh` with Lean 4.34.0, Node.js and Python.

## What the two sides must agree on

The [circuit](../../security/Proofs/Examples/WeightCircuit.lean) uses one bit per gate. Wires refer to earlier gates by zero-based index. A multiply-accumulate (MAC) here uses AND (code 1) for multiplication and XOR (code 2) for addition over GF(2). There are three input bits, five computed gates and four gates implementing MACs.

| Gate | Value | Role |
|---|---|---|
| 0, 1, 2 | θ, x, a | Starting weight and two raw inputs |
| 3 | θ XOR x | Updated weight |
| 4, 5 | θ AND x, then XOR a | First MAC uses weight 0 |
| 6, 7 | gate 3 AND a, then XOR gate 5 | Second MAC uses weight 3 |

Choose the cheapest whole MACs reaching the specified share of MAC gates. One decoder must recover their weight bits on all eight input triples. It can read θ, x, a and constants freely. Any extra bits may depend on the input. Reusing a recovered bit is free.

| Decoder gates | Half the MAC gates | All MAC gates |
|---|---|---|
| 0 | 0 extra bits | 1 extra bit |
| 1 | 0 extra bits | 0 extra bits |

At zero gates a decoder can only copy a wire. Choosing the first MAC alone hides the update. At full coverage the extra bit can supply the updated weight. One XOR removes the need for advice. The Python checker enumerates the attainable truth tables in this example. It also checks every gate value against Lean.

## Bring one real candidate across

1. Pin a task, initial information, data family, success criterion and Boolean gate costing convention. Record how the computation treats randomness. Give a circuit or expansion recipe for the smallest candidate with a frozen and an updated operand.
2. Identify the operations in each MAC, the bit positions of each operand and repeated uses. Include non-MAC work in the total. Record shared operations once. Keep left, right and accumulator positions available even if the first measurement uses only weights. Establish a consistent rule for assigning the weight role.
3. Compare outputs, gate counts, weight reuse and a proposed joint reconstruction with Core. A successful decoder gives an upper bound on required advice. Failure to find one gives no lower bound. Distinguish measured costs, estimates and exact checks.
4. Keep large runs compact. [Repeat](Repeat.lean) shows map and scan. [Growth](Growth.lean) handles wiring into earlier computation. Expand only small cases to check agreement. The JSON here is a single example of expanded gates. It does not prescribe a storage format for large circuits.
